"""Local single-image inference. Files never need to be saved."""

import hashlib
import io
import json
from pathlib import Path
from threading import Lock

from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps

from detector import DIR, ImageGuard


def verdict(p):
    if p > 0.75:
        return "Likely AI-generated"
    if p < 0.25:
        return "Likely real"
    return "Inconclusive"


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024**2 + 65536
    digest = hashlib.sha256((DIR / "imageguard.pth").read_bytes()).hexdigest()
    if (
        digest
        != json.loads((DIR.parent / "results/metrics.json").read_text())[
            "checkpoint_sha256"
        ]
    ):
        raise ValueError(
            "Checkpoint does not match the IG4 evaluation. Please extract the ZIP to a new folder."
        )
    app.extensions["detector"] = ImageGuard()

    @app.get("/api/release")
    def release():
        return jsonify(release="IG4", checkpoint_sha256=digest)

    lock = Lock()

    @app.after_request
    def headers(response):
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
            }
        )
        return response

    @app.errorhandler(413)
    def too_big(e):
        return jsonify(error="Select an image up to 10 MB."), 413

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.post("/api/predict")
    def predict():
        upload = request.files.get("image")
        if not upload or Path(upload.filename or "").suffix.lower() not in {
            ".jpg",
            ".jpeg",
            ".png",
            ".webp",
        }:
            return jsonify(error="Choose a JPG, PNG or WebP file."), 400
        data = upload.read()
        if len(data) > 10 * 1024**2:
            return too_big(None)
        with lock:
            try:
                with Image.open(
                    io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]
                ) as im:
                    if im.width * im.height > 32000000 or getattr(
                        im, "is_animated", False
                    ):
                        return jsonify(
                            error="Use a still photo up to 32 megapixels."
                        ), 400
                    im.verify()
                with Image.open(
                    io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]
                ) as im:
                    image = ImageOps.exif_transpose(im).convert("RGB")
            except (
                ValueError,
                OSError,
                SyntaxError,
                Image.DecompressionBombError,
                OverflowError,
            ):
                return jsonify(
                    error="This file could not be decoded as a still image."
                ), 400
            if min(image.size) < 96:
                return jsonify(
                    verdict="Inconclusive",
                    score=None,
                    reason="Too little detail. Use the original file with both sides at least 96 pixels.",
                )
            if all(hi - lo < 2 for lo, hi in image.getextrema()):
                return jsonify(
                    verdict="Inconclusive",
                    score=None,
                    reason="Almost no visible detail. Try a photo with a visible subject.",
                )
            p = app.extensions["detector"].score(image)
        reason = "This estimate cannot prove the image's origin."
        if verdict(p) == "Inconclusive":
            reason = (
                "The model found mixed evidence. Try an original, uncompressed image."
            )
        if max(image.size) / min(image.size) > 2:
            reason += " This is a wide or tall frame. The detector inspected the central region."
        elif min(image.size) < 256:
            reason += " The low resolution makes this result less reliable."
        return jsonify(
            release="IG4",
            checkpoint_sha256=digest,
            verdict=verdict(p),
            score=p,
            reason=reason,
            width=image.width,
            height=image.height,
        )

    return app
