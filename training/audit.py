"""Collect image fingerprints for duplicate checks, screen for prior exposure."""

import csv
import gzip
import sys

import numpy as np
from PIL import Image
from scipy.fft import dctn

from training.features import CACHE, DATA, legacy
from training.openfake import stream


def phash(im):
    x = np.asarray(
        im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32
    )
    z = dctn(x, type=2)[:8, :8]
    return np.packbits(z > np.median(z)).tobytes().hex()


def fingerprint(src):
    source = stream if src in ("open", "opentrain", "opentrain2", "reddit") else legacy
    target = CACHE / (src + ".csv")
    if target.exists():
        return
    with target.with_suffix(".part").open("w", newline="") as f:
        writer = csv.writer(f)
        for im, meta in source(src):
            writer.writerow([*meta, phash(im), im.width, im.height])
    target.with_suffix(".part").replace(target)
    print("Fingerprinted", src, flush=True)


class Index:
    # Five buckets guarantee at least one unchanged bucket for <=4 differing bits.
    def __init__(self):
        self.tables = [{} for i in range(5)]
        self.files = set()

    def add(self, h, sha):
        self.files.add(sha)
        for i, table in enumerate(self.tables):
            table.setdefault((h >> (13 * i)) & 8191, []).append(h)

    def match(self, h, sha):
        if sha in self.files:
            return "file"
        for i, table in enumerate(self.tables):
            for candidate in table.get((h >> (13 * i)) & 8191, ()):
                if (candidate ^ h).bit_count() <= 4:
                    return "perceptual"
        return ""


def upstream():
    index = Index()
    with gzip.open(DATA / "low/manifest.gz", "rt") as f:
        for row in csv.DictReader(f):
            index.add(int(row["phash"], 16), row["content_sha256"])
    return index


if __name__ == "__main__":
    for name in sys.argv[1:]:
        fingerprint(name)
