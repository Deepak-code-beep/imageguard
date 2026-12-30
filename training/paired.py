"""Make a balanced holdout. Keep both items for each source ID."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def read(files):
    rows = {}
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(
            32, columns=["image", "generator", "label", "source_real_id"]
        ):
            for row in batch.to_pylist():
                key = int(row["source_real_id"].split("_")[-1])
                if 8675 <= key < 9255:
                    rows[key] = row
    return rows


if __name__ == "__main__":
    p = Path("sdxl")
    synthetic = read([p / f"{i}.parquet" for i in range(5)])
    real = read([p / "real17.parquet", p / "real18.parquet"])
    assert len(real) == len(synthetic) == 580 and real.keys() == synthetic.keys()
    for name, lo, hi in [
        ("matched", 8675, 8875),
        ("sdtrain", 8875, 9155),
        ("reserve", 9155, 9255),
    ]:
        rows = []
        for key in range(lo, hi):
            assert real[key]["label"] == 0 and synthetic[key]["label"] == 1
            rows.extend([real[key], synthetic[key]])
        pq.write_table(pa.Table.from_pylist(rows), name + ".parquet")
