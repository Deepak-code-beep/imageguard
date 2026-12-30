"""Compute one frozen 384-dimensional vector per image with source and split."""

import csv
import hashlib
import io
import random
import sys
import time
import zipfile

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageOps
from safetensors.torch import load_file

from detector import DIR, Backbone, pixels

ROOT = DIR.parent
DATA = ROOT.parent
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)


def items(src):
    if src == "cashbowman":
        with zipfile.ZipFile(DATA / "cashbowman.zip") as z:
            names = sorted(z.namelist())
            random.Random(70).shuffle(names)
            for name in names:
                if name.lower().endswith((".jpg", ".jpeg", ".webp", ".png")):
                    yield z.read(name), int(name.lower().startswith("ai")), src
    else:
        for batch in pq.ParquetFile(DATA / (src + ".parquet")).iter_batches(16):
            for r in batch.to_pylist():
                b = r["image"]
                yield (
                    b["bytes"] if isinstance(b, dict) else b,
                    int(r["label"]),
                    str(r["generator"]),
                )


def decoded(b):
    with Image.open(io.BytesIO(b)) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def legacy(src):
    roles = {
        r["digest"]: r["role"]
        for r in csv.DictReader((ROOT / "training/previous.csv").open())
        if r["source"] == src and r["role"] != "excluded"
    }
    n = [0, 0]
    for b, y, g in items(src):
        if src == "tiny" and n[y] >= 320:
            continue
        try:
            im = decoded(b)
        except (ValueError, OSError):
            continue
        h = hashlib.sha256(im.tobytes()).hexdigest()
        if h not in roles:
            continue
        n[y] += 1
        role = roles[h]
        yield im, [h, str(y), g, src, role, hashlib.sha256(b).hexdigest()]
        if sum(n) >= len(roles) or (src == "tiny" and min(n) >= 320):
            break


def run(stream, model, name):
    outfile = CACHE / (name + ".npz")
    if outfile.exists():
        return
    x = []
    m = []
    buf = []
    t = time.monotonic()

    @torch.inference_mode()
    def flush():
        if not buf:
            return
        x.extend(model(torch.from_numpy(np.stack(buf))).cpu().numpy())
        buf.clear()
        if len(x) % 128 == 0:
            print(name, len(x), round(time.monotonic() - t, 1), flush=True)

    for im, meta in stream:
        buf.append(pixels(im))
        m.append(meta)
        if len(buf) == 8:
            flush()
    flush()
    np.savez(outfile, X=np.stack(x), meta=np.array(m))
    print(name, len(x), "done", round(time.monotonic() - t, 1), flush=True)


def backbone():
    torch.set_num_threads(3)
    w = load_file(str(DATA / "low/model.safetensors"))
    return Backbone({k: v for k, v in w.items() if not k.startswith("head.")}).eval()


if __name__ == "__main__":
    model = backbone()
    for name in sys.argv[1:]:
        run(legacy(name), model, name)
