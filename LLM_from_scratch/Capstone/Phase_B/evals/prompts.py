"""Pick 50 fixed story beginnings from TinyStories VALIDATION stories and save them to prompts.json.

Each story is cut at a sentence end 30-45% of the way in. Fixed seed, so the file is reproducible.
Run (from Phase_B): uv run --no-sync python evals/prompts.py
"""

import argparse
import glob
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
VAL_GLOB = (
    "/Users/id19/.cache/huggingface/hub/datasets--roneneldan--TinyStories/snapshots/*/data/validation-*.parquet"
)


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
    rng = random.Random(seed)
    order = list(range(len(texts)))
    rng.shuffle(order)
    out = []
    for i in order:
        text = texts[i].strip()
        if ftfy is not None:
            text = ftfy.fix_text(text)
        if len(text) < 400:
            continue
        cut = cut_point(text, rng)
        if cut is None:
            continue
        out.append({"id": len(out), "story_index": i, "prompt": text[:cut].strip()})
        if len(out) == n:
            break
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
