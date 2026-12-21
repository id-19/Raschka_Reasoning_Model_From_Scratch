"""Write the TinyStories train files again with only the first copy of each exact duplicate.

Run from Phase_B (on Colab too):
    python -m data_check.dedup_files --in /content/tinystories/data --out /content/tinystories_dedup

Reads  IN/train-*.parquet, a row group at a time. Writes OUT/ the same file names, the same columns.
The text is not changed, so the train / validation split (a hash of the raw text) is the same as before.
A story counts as a duplicate when its text is exactly equal to an earlier one; only a short hash of each is kept.
"""
import argparse
import hashlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def short_hash(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()


def dedup_file(source: Path, target: Path, seen: set[bytes], column: str = "text") -> tuple[int, int]:
    """Copy source to target without stories whose hash is in seen (and add the new ones to it). Returns (rows in, rows out)."""
    reader = pq.ParquetFile(source)
    rows_in = rows_out = 0
    with pq.ParquetWriter(target, reader.schema_arrow) as writer:
        for group in range(reader.num_row_groups):
            table = reader.read_row_group(group)
            keep = []
            for text in table.column(column).to_pylist():
                key = short_hash(text or "")
                keep.append(key not in seen)
                seen.add(key)
            rows_in += table.num_rows
            kept = table.filter(pa.array(keep, type=pa.bool_()))
            rows_out += kept.num_rows
            writer.write_table(kept)
    return rows_in, rows_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in", dest="source", required=True, help="folder with train-*.parquet")
    parser.add_argument("--out", required=True, help="folder to write; same file names")
    args = parser.parse_args()
    files = sorted(Path(args.source).glob("train-*.parquet"))
    if not files:
        raise SystemExit(f"no train-*.parquet files in {args.source}")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    seen, total_in, total_out = set(), 0, 0
    for path in files:
        rows_in, rows_out = dedup_file(path, Path(args.out) / path.name, seen)
        total_in, total_out = total_in + rows_in, total_out + rows_out
        print(f"{path.name}: {rows_in:,} stories in, {rows_out:,} kept, {rows_in - rows_out:,} duplicates dropped", flush=True)
    print(f"total: {total_in:,} in, {total_out:,} kept, {total_in - total_out:,} duplicates dropped ({(total_in - total_out) / total_in:.1%})")


if __name__ == "__main__":
    main()
