"""Score every checkpoint of a run on all the measures, and write one row per checkpoint per measure.

Run from Phase_B: uv run --no-sync python -m learning_dynamics.score --run runs/dynamics_s0 [--pairs-per 100] [--device cuda]

Reads  RUN/pretrain/step_*.pt and latest.pt (the last step, if it has no step_ file), RUN/tokenizer.json, RUN/cache/val_*.pt
Writes RUN/dynamics.jsonl, one line each: {"step", "tokens", "measure", "result"}. It can be stopped and started again:
a (checkpoint, measure) pair already in the file is skipped. Also writes RUN/token_counts.json once (how often each
token occurs in 3,000 training stories, counted with the run's own data settings: val_every, skip, transform; it sets the common / medium / rare bands).
"""
import argparse
import glob
import importlib
import json
import time
from pathlib import Path

import torch

from data_loader import is_val
from generate import load_checkpoint
from learning_dynamics.measures import MEASURES, Prepared
from learning_dynamics import split
from learning_dynamics.split import stories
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


def named(name: str | None, what: str, given: str | None):
    """The function a checkpoint's data settings name (saved by name only): from learning_dynamics.split, or --skip / --transform module:function."""
    if name is None:
        return None
    if given is not None:
        module, function = given.split(":")
        found = getattr(importlib.import_module(module), function)
        if found.__name__ != name:
            raise SystemExit(f"the run's {what} is {name!r}, not {found.__name__!r}")
        return found
    if hasattr(split, name):
        return getattr(split, name)
    raise SystemExit(f"the run's {what} is {name!r}: pass --{what} module:function")


def token_counts(tokenizer: MyTokenizer, run: Path, files: list[str] | None, data: dict | None = None, skip_given: str | None = None, transform_given: str | None = None) -> list[int]:
    """Occurrences of each token id in training stories, as the run saw them: not validation, not skipped, cleaned by its transform.
    data is the run's saved data settings (default: val_every 100, no skip, no transform). Counted once, then read from the run folder."""
    data = data or {}
    path = run / "token_counts.json"
    if not path.exists():
        val_every, skip, transform = data.get("val_every", 100), named(data.get("skip"), "skip", skip_given), named(data.get("transform"), "transform", transform_given)
        counts = [0] * len(tokenizer.vocab)
        used = 0
        for text in stories(files):
            if text and not is_val(text, val_every):
                raw = text
                if transform is not None:
                    text = transform(text)
                if not text or (skip is not None and skip(raw if getattr(skip, "on_raw", False) else text)):
                    continue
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
    parser.add_argument("--skip", default=None, help="module:function of the run's skip rule, if it is not in learning_dynamics.split")
    parser.add_argument("--transform", default=None, help="module:function of the run's transform")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    run = Path(args.run)
    out = run / "dynamics.jsonl"
    tokenizer = MyTokenizer.load(str(run / "tokenizer.json"))
    val_files = sorted((run / "cache").glob("val_*.pt"))
    val_batches = torch.load(val_files[0], weights_only=True) if val_files else []
    first = checkpoints(run)
    data = torch.load(first[0], map_location="cpu", weights_only=True)["data"] if first else {}
    prepared = Prepared(tokenizer, val_batches, token_counts(tokenizer, run, sorted(glob.glob(args.stories)) if args.stories else None, data, args.skip, args.transform), args.pairs_per)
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
