"""Confirm a locked model on previously unused source files. No fitting or threshold search."""

import csv
import hashlib
import json

import numpy as np
import pyarrow.parquet as pq
import torch

from detector import DIR, ImageGuard, pixels
from training.audit import phash, upstream
from training.features import DATA, ROOT, decoded
from training.fit import metric

RESULTS = ROOT / "results"


def evaluate(files):
    torch.set_num_threads(3)
    model = ImageGuard()
    digest = hashlib.sha256((DIR / "imageguard.pth").read_bytes()).hexdigest()
    assert (
        digest
        == json.loads((RESULTS / "metrics.json").read_text())["checkpoint_sha256"]
    )
    index = upstream()
    seen = set()
    for row in csv.DictReader((RESULTS / "manifest.csv").open()):
        seen.add(row["digest"])
        index.add(int(row["phash"], 16), row["file_sha256"])
    results = {"checkpoint_sha256": digest}
    total = []
    buf = []
    batch = []

    @torch.inference_mode()
    def flush():
        if not batch:
            return
        feat = model(torch.from_numpy(np.stack(batch)))
        vals = (
            torch.nn.functional.linear(
                feat, model.v("head.weight"), model.v("head.bias")
            )
            .sigmoid()
            .flatten()
            .tolist()
        )
        total.extend([*r, p] for r, p in zip(buf, vals))
        batch.clear()
        buf.clear()
        if len(total) % 100 == 0:
            print("scored", len(total), flush=True)

    for name, path in files.items():
        counts = [0, 0]
        pf = pq.ParquetFile(path)
        for b in pf.iter_batches(
            8, columns=["image", "label", "model"], use_threads=False
        ):
            for row in b.to_pylist():
                assert row["label"] in ["fake", "real"]
                y = int(row["label"] == "fake")
                if counts[y] >= 200:
                    continue
                raw = row["image"]["bytes"]
                if len(raw) > 10 * 1024**2:
                    continue
                filehash = hashlib.sha256(raw).hexdigest()
                if filehash in index.files:
                    continue
                try:
                    im = decoded(raw)
                except (ValueError, OSError):
                    continue
                if (
                    min(im.size) < 96
                    or im.width * im.height > 32000000
                    or all(hi - lo < 2 for lo, hi in im.getextrema())
                ):
                    continue
                h = hashlib.sha256(im.tobytes()).hexdigest()
                ph = phash(im)
                if h in seen or index.match(int(ph, 16), filehash):
                    continue
                seen.add(h)
                index.add(int(ph, 16), filehash)
                counts[y] += 1
                buf.append([name, row["model"], h, filehash, ph, y])
                batch.append(pixels(im))
                if len(batch) == 8:
                    flush()
            if min(counts) == 200:
                break
        flush()
        assert counts == [200, 200], counts
    with (RESULTS / "final_holdout.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["source", "generator", "digest", "file_sha256", "phash", "label", "score"]
        )
        w.writerows(total)
    for name in [*files.keys(), "all"]:
        rows = [r for r in total if name == "all" or r[0] == name]
        results[name] = metric(
            np.array([r[-2] for r in rows]), np.array([r[-1] for r in rows])
        )
        print(name, results[name])
    (RESULTS / "final_holdout.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    evaluate(
        {s: DATA / "bench" / ("final_" + s + ".parquet") for s in ("core", "reddit")}
    )
