"""Score every checkpoint of a run on all the measures, and write one row per checkpoint per measure.

Run from Phase_B: uv run --no-sync python -m learning_dynamics.score --run runs/dynamics_s0 [--pairs-per 100] [--device cuda]

Reads  RUN/pretrain/step_*.pt and latest.pt (the last step, if it has no step_ file), RUN/tokenizer.json, RUN/cache/val_*.pt
Writes RUN/dynamics.jsonl, one line each: {"step", "tokens", "measure", "result"}. It can be stopped and started again:
a (checkpoint, measure) pair already in the file is skipped. Also writes RUN/token_counts.json once (how often each
token occurs in 3,000 training stories; it sets the common / medium / rare bands).
"""
import argparse
import glob
import json
import time
from pathlib import Path

import torch

from data_loader import is_val
from generate import load_checkpoint
from learning_dynamics.measures import MEASURES, Prepared
from learning_dynamics.split import is_reserved, stories
from tokenizer import MyTokenizer

COUNT_STORIES = 3000


def checkpoints(run: Path) -> list[Path]:
    """step_*.pt in step order, then latest.pt if it is a later step than all of them."""
    folder = run / "pretrain" if (run / "pretrain").exists() else run
    found = sorted(folder.glob("step_*.pt"))
    latest = folder / "latest.pt"
    if latest.exists() and (not found or torch.load(latest, map_location="cpu", weights_only=True)["step"] > int(found[-1].stem[5:])):
        found.append(latest)
    return found


def token_counts(tokenizer: MyTokenizer, run: Path, files: list[str] | None) -> list[int]:
    """Occurrences of each token id in training stories (not validation, not reserved). Counted once, then read from the run folder."""
    path = run / "token_counts.json"
    if not path.exists():
        counts = [0] * len(tokenizer.vocab)
        used = 0
        for text in stories(files):
            if text and not is_val(text, 100) and not is_reserved(text):
                for i in tokenizer.tokenize(text, end_of_doc=True):
                    counts[i] += 1
                used += 1
                if used == COUNT_STORIES:
                    break
        path.write_text(json.dumps(counts))
    return json.loads(path.read_text())


def scored(path: Path) -> set[tuple[int, str]]:
    if not path.exists():
        return set()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {(r["step"], r["measure"]) for r in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="the run's out folder")
    parser.add_argument("--pairs-per", type=int, default=None, help="use only this many pairs per Zorro paradigm")
    parser.add_argument("--only", nargs="+", choices=list(MEASURES), default=list(MEASURES))
    parser.add_argument("--stories", default=None, help="glob of TinyStories train parquet files, for the token counts (default: the local Hugging Face copy)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    run = Path(args.run)
    out = run / "dynamics.jsonl"
    tokenizer = MyTokenizer.load(str(run / "tokenizer.json"))
    val_files = sorted((run / "cache").glob("val_*.pt"))
    val_batches = torch.load(val_files[0], weights_only=True) if val_files else []
    prepared = Prepared(tokenizer, val_batches, token_counts(tokenizer, run, sorted(glob.glob(args.stories)) if args.stories else None), args.pairs_per)
    done = scored(out)
    for path in checkpoints(run):
        saved, model = load_checkpoint(path, args.device)
        step, data = saved["step"], saved["data"]
        todo = [m for m in args.only if (step, m) not in done]
        if not todo:
            continue
        start = time.perf_counter()
        with open(out, "a") as f:
            for name in todo:
                row = {"step": step, "tokens": step * data["batch"] * data["context"], "measure": name, "result": MEASURES[name](model, prepared)}
                f.write(json.dumps(row) + "\n")
                f.flush()
        print(f"{path.name}: step {step}, {len(todo)} measures in {time.perf_counter() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
