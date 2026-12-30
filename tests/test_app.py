import csv
import io
import json

import pytest
import torch
from PIL import Image

from app import create_app, verdict
from detector import DIR


@pytest.fixture(scope="module")
def client():
    torch.set_num_threads(2)
    return create_app().test_client()


def post(client, raw, name):
    return client.post("/api/predict", data={"image": (io.BytesIO(raw), name)})


def test_interface(client):
    assert client.get("/").status_code == 200
    assert client.get("/api/models").status_code == 404
    assert client.get("/models/imageguard.pth").status_code == 404
    assert client.get("/static/app.js").status_code == 200


@pytest.mark.parametrize(
    "filename,data,expected",
    [
        ("img.png", b"no", 400),
        ("bad.py", b"no", 400),
        ("big.jpg", b"a" * (10 * 1024 * 1024 + 1), 413),
    ],
)
def test_bad_file(client, filename, data, expected):
    assert post(client, data, filename).status_code == expected


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_forward(client, fmt):
    b = io.BytesIO()
    image = Image.new("RGB", (320, 210), "blue")
    image.paste("green", (16, 16, 90, 110))
    image.save(b, format=fmt)
    response = post(client, b.getvalue(), "camera." + fmt.lower())
    assert response.status_code == 200
    result = response.json
    assert result["width"] == 320 and 0 <= result["score"] <= 1
    assert result["verdict"] == verdict(result["score"])
    assert post(client, b.getvalue(), "ai." + fmt.lower()).json == result


def test_small(client):
    b = io.BytesIO()
    Image.new("RGB", (32, 32)).save(b, "PNG")
    assert post(client, b.getvalue(), "small.png").json["score"] is None


def test_boundaries():
    assert [verdict(p) for p in (0.249, 0.25, 0.5, 0.75, 0.751)] == [
        "Likely real",
        "Inconclusive",
        "Inconclusive",
        "Inconclusive",
        "Likely AI-generated",
    ]


def test_evidence():
    import hashlib

    root = DIR.parent / "results"
    info = json.loads((root / "metrics.json").read_text())
    assert (
        info["checkpoint_sha256"]
        == hashlib.sha256((DIR / "imageguard.pth").read_bytes()).hexdigest()
    )
    used = [
        r for r in csv.DictReader((root / "manifest.csv").open()) if r["used"] == "1"
    ]
    assert len(set(r["digest"] for r in used)) == len(used)
    assert not any(r["audit"] for r in used if r["role"] == "external")
    assert sum(r["role"] == "training" for r in used) == info["train"]
    with (root / "predictions.csv").open() as f:
        all_rows = list(csv.DictReader(f))
    for name in ["external", "open", "reddit", "original", "web400"]:
        rows = [
            r
            for r in all_rows
            if {
                "external": r["role"] == "external" and r["used"] == "1",
                "open": r["source"] == "open" and r["used"] == "1",
                "reddit": r["source"] == "reddit" and r["used"] == "1",
                "original": r["role"] == "test",
                "web400": r["role"] == "test" and r["source"] == "cashbowman",
            }[name]
        ]
        m = info["metrics"][name]
        assert len(rows) == m["n"]
        assert (
            sum((float(r["score"]) >= 0.5) == int(r["label"]) for r in rows)
            == m["correct"]
        )
        assert (
            sum(verdict(float(r["score"])) != "Inconclusive" for r in rows)
            == m["decided"]
        )


def test_blank(client):
    b = io.BytesIO()
    Image.new("RGB", (320, 320)).save(b, "PNG")
    assert post(client, b.getvalue(), "flat.png").json["score"] is None


def test_version(client):
    assert b"ImageGuard 4" in client.get("/").data
    assert client.get("/api/release").json["release"] == "IG4"
    assert client.get("/api/release").json["checkpoint_sha256"]


def test_animated(client):
    b = io.BytesIO()
    Image.new("RGB", (128, 128), "blue").save(
        b, "PNG", save_all=True, append_images=[Image.new("RGB", (128, 128), "red")]
    )
    assert post(client, b.getvalue(), "animated.png").status_code == 400


def test_final_reserve():
    r = DIR.parent / "results"
    report = json.loads((r / "final_holdout.json").read_text())
    info = json.loads((r / "metrics.json").read_text())
    assert report["checkpoint_sha256"] == info["checkpoint_sha256"]
    past = {row["digest"] for row in csv.DictReader((r / "manifest.csv").open())}
    fresh = list(csv.DictReader((r / "final_holdout.csv").open()))
    assert len(fresh) == len({x["digest"] for x in fresh}) == 800
    assert not past.intersection(x["digest"] for x in fresh)
    for key in ("core", "reddit", "all"):
        sub = [row for row in fresh if row["source"] == key or key == "all"]
        assert len(sub) == report[key]["n"]
        assert sum(int(x["label"]) for x in sub) == len(sub) // 2
        assert (
            sum((float(x["score"]) >= 0.5) == int(x["label"]) for x in sub)
            == report[key]["correct"]
        )
        decided = [row for row in sub if verdict(float(row["score"])) != "Inconclusive"]
        assert len(decided) == report[key]["decided"]
        assert (
            sum((float(x["score"]) >= 0.5) == int(x["label"]) for x in decided)
            == report[key]["decided_correct"]
        )


def test_same_holdout():
    root = DIR.parent / "results"
    new = list(csv.DictReader((root / "final_holdout.csv").open()))
    old = list(csv.DictReader((root / "previous_holdout.csv").open()))
    assert [(r["digest"], r["label"]) for r in old] == [
        (r["digest"], r["label"]) for r in new
    ]
    prior = json.loads((root / "previous_holdout.json").read_text())
    assert (
        sum((float(r["score"]) >= 0.5) == int(r["label"]) for r in old)
        == prior["all"]["correct"]
    )
