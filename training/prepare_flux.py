"""Download 12 small generator shards and pair with the specified real-image shard for class balance."""

import concurrent.futures
import shutil
import urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

base = (
    "https://huggingface.co/datasets/Shanmuk4622/ai-detection-dataset-v2/resolve/main/"
)


def get(name):
    target = Path("paired") / name.split("/")[-1]
    if not target.exists():
        with (
            urllib.request.urlopen(base + name, timeout=120) as r,
            target.with_suffix(".part").open("wb") as f,
        ):
            shutil.copyfileobj(r, f)
        target.with_suffix(".part").replace(target)
    return target


if __name__ == "__main__":
    Path("paired").mkdir(exist_ok=True)
    if not Path("real.parquet").exists():
        shutil.copy(get("real/real-70beac4d-00000.parquet"), "real.parquet")
    names = [
        "data/flux_schnell/flux_schnell-301fd92e-%05d.parquet" % i for i in range(10)
    ] + ["data/flux_schnell/flux_schnell-3d012539-%05d.parquet" % i for i in range(2)]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        parts = list(pool.map(get, names))
    rows = []
    for file in parts:
        rows.extend(
            pq.read_table(
                file, columns=["image", "generator", "label", "source_real_id"]
            ).to_pylist()
        )
    rows.sort(key=lambda row: row["source_real_id"])
    real = pq.read_table(
        "real.parquet", columns=["image", "generator", "label", "source_real_id"]
    ).to_pylist()
    generated = [row for row in rows if int(row["source_real_id"].split("_")[-1]) > 500]
    data = generated + real[: len(generated)]
    print(len(generated), len(data))
    pq.write_table(pa.Table.from_pylist(data), "modern.parquet")
