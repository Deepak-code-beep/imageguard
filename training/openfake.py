"""Prepare out-of-sample and adaptation data from OpenFakeTiny."""

import hashlib
import sys

import pyarrow.parquet as pq

from training.features import DATA, backbone, decoded, run


def stream(name):
    train = name.startswith("opentrain")
    for batch in pq.ParquetFile(DATA / "bench" / f"{name}.parquet").iter_batches(8):
        for r in batch.to_pylist():
            assert r["label"] in ("real", "fake")
            y = int(r["label"] == "fake")
            raw = r["image"]["bytes"]
            try:
                im = decoded(raw)
            except (ValueError, OSError):
                continue
            h = hashlib.sha256(im.tobytes()).hexdigest()
            role = (
                ("calibration" if int(h[:4], 16) % 5 == 0 else "training")
                if train
                else "external"
            )
            source = "opentrain" if train else name
            generator = r.get("model") or r.get("subreddit") or source
            yield (
                im,
                [
                    h,
                    str(y),
                    str(generator),
                    source,
                    role,
                    hashlib.sha256(raw).hexdigest(),
                ],
            )


if __name__ == "__main__":
    model = backbone()
    for name in sys.argv[1:]:
        run(stream(name), model, name)
