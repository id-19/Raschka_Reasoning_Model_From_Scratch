"""Run the model-seed x data-seed grid one run after another; finished runs are skipped.

Run from Phase_B: uv run --no-sync python sandbox/run_grid.py [--seeds 4] [--tokens 6000000] [--runs sandbox/runs]
Writes <runs>/summary.jsonl, one row per run, rebuilt after every run.
"""
import argparse
import json
import time
from pathlib import Path

from core import HERE, TOKENS, run_one

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=TOKENS)
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    runs = Path(args.runs)
    rows = []
    for m in range(args.seeds):
        for d in range(args.seeds):
            t = time.perf_counter()
            row = run_one(m, d, runs / f"m{m}_d{d}", args.tokens, device=args.device, cache=runs / "cache")
            rows.append(row)
            (runs / "summary.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            print(f"== model seed {m}, data seed {d}: val {row['final_val_loss']:.4f}, copy {row['copy_loss']:.3f}, "
                  f"zorro {row['zorro']:.3f} ({time.perf_counter() - t:.0f} s)", flush=True)
