"""Pick 50 fixed story beginnings from TinyStories VALIDATION stories and save them to prompts.json.

Stories that also appear in TRAIN (full text, or the same first 200 chars, after normalising) are skipped.
Each story is cut at a sentence end 30-45% of the way in. Fixed seed, so the file is reproducible.
Run (from Phase_B): uv run --no-sync python evals/prompts.py
"""

import argparse
import glob
import hashlib
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
VAL_GLOB = (
    "/Users/id19/.cache/huggingface/hub/datasets--roneneldan--TinyStories/snapshots/*/data/validation-*.parquet"
)
TRAIN_GLOB = VAL_GLOB.replace("validation-*", "train-*")
PREFIX_CHARS = 200


def norm(text: str, ftfy=None) -> str:
    if ftfy is not None and not text.isascii():  # ftfy is slow and a no-op on pure ASCII
        text = ftfy.fix_text(text)
    return " ".join(text.split()).lower()


def h8(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def train_hashes(ftfy=None, glob_pat=TRAIN_GLOB):
    """Sorted uint64 arrays: hashes of whole normalised train stories, and of their first PREFIX_CHARS chars."""
    import numpy as np
    import pyarrow.parquet as pq

    full, pre = [], []
    for f in sorted(glob.glob(glob_pat)):
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            for t in pf.read_row_group(g, columns=["text"]).column("text").to_pylist():
                n = norm(t, ftfy)
                full.append(h8(n))
                pre.append(h8(n[:PREFIX_CHARS]))
    return np.unique(np.array(full, dtype=np.uint64)), np.unique(np.array(pre, dtype=np.uint64))


def _in(arr, v: int) -> bool:
    i = int(arr.searchsorted(v))
    return i < len(arr) and int(arr[i]) == v


def contamination(texts, ftfy=None, hashes=None):
    """Per text: (full-story match, prefix match) against train."""
    full, pre = hashes or train_hashes(ftfy)
    out = []
    for t in texts:
        n = norm(t, ftfy)
        out.append((_in(full, h8(n)), _in(pre, h8(n[:PREFIX_CHARS]))))
    return out


def cut_point(text: str, rng: random.Random, lo=0.30, hi=0.45) -> int | None:
    """Index just after a sentence end that lies lo..hi of the way through the text, or None."""
    ends = [m.end() for m in re.finditer(r"[.!?][\"')]?(?=\s)", text) if lo <= m.end() / len(text) <= hi]
    return rng.choice(ends) if ends else None


def build(n=50, seed=0, parquet=None) -> list[dict]:
    import pandas as pd

    try:
        import ftfy
    except ImportError:
        ftfy = None
        print("ftfy not installed: mojibake in prompts is not repaired")
    path = parquet or sorted(glob.glob(VAL_GLOB))[0]
    texts = pd.read_parquet(path)["text"].tolist()
    hashes = train_hashes(ftfy)
    rng = random.Random(seed)
    order = list(range(len(texts)))
    rng.shuffle(order)
    out = []
    skipped = {"full": 0, "prefix_only": 0}
    for i in order:
        text = texts[i].strip()
        if ftfy is not None:
            text = ftfy.fix_text(text)
        if len(text) < 400:
            continue
        cut = cut_point(text, rng)
        if cut is None:
            continue
        cf, cp = contamination([text], ftfy, hashes)[0]
        if cf or cp:  # cut is drawn first so the rng stream matches the old unfiltered run
            skipped["full"] += cf
            skipped["prefix_only"] += (not cf) and cp
            continue
        out.append({"id": len(out), "story_index": i, "prompt": text[:cut].strip()})
        if len(out) == n:
            break
    print(f"excluded as seen in train while picking: {skipped}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(HERE / "prompts.json"))
    args = p.parse_args()
    prompts = build(args.n, args.seed)
    Path(args.out).write_text(json.dumps(prompts, indent=1, ensure_ascii=False))
    print(f"wrote {len(prompts)} prompts to {args.out}")


if __name__ == "__main__":
    main()
