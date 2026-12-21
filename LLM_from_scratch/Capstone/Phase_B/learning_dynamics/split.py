"""Which TinyStories stories are set aside for a later experiment, and so never trained on in the study.

The rule looks only at the story's text, so it gives the same answer in any order, on any machine:
a story is reserved if bytes 8 to 16 of sha256(text), as a number, mod 100 is below RESERVED_PERCENT.
(data_loader.is_val uses bytes 0 to 8, so the two choices are independent.)

Validation: the study uses the existing val rule (data_loader.is_val, 1 story in 100). Those stories are never
trained on, whether reserved or not.

Run from Phase_B: uv run --no-sync python -m learning_dynamics.split [--limit 100000]   prints the reserved share
"""
import argparse
import glob
import hashlib
from pathlib import Path

import pyarrow.parquet as pq

RESERVED_PERCENT = 19
LOCAL = Path.home() / ".cache/huggingface/hub/datasets--roneneldan--TinyStories/snapshots"


def is_reserved(text: str) -> bool:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[8:16], "big") % 100 < RESERVED_PERCENT


def local_files() -> list[str]:
    return sorted(glob.glob(str(LOCAL / "*/data/train-*.parquet")))


def stories(files: list[str] | None = None, limit: int | None = None):
    """Every story text of the local copy (or of the first `limit`), file by file, in file order."""
    count = 0
    for path in files or local_files():
        for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=5000):
            for text in batch.column("text").to_pylist():
                if limit is not None and count >= limit:
                    return
                count += 1
                yield text


def reserved_stories(files: list[str] | None = None, limit: int | None = None):
    """The reserved stories, for the later experiment."""
    return (text for text in stories(files, limit) if text and is_reserved(text))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None, help="only the first this many stories (default: all)")
    args = parser.parse_args()
    total = reserved = 0
    for text in stories(limit=args.limit):
        total += 1
        reserved += bool(text) and is_reserved(text)
    print(f"{reserved:,} of {total:,} stories reserved: {reserved / total:.2%}")


if __name__ == "__main__":
    main()
