"""Two-way variance split of the grid results, and the val-curve plots.

Run from Phase_B: uv run --no-sync python sandbox/analyse.py [--runs sandbox/runs]
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b), by Lentz's continued fraction (no scipy here)."""
    if x <= 0 or x >= 1:
        return float(x >= 1)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    if x > (a + 1) / (a + b + 2):
        return 1 - betainc(b, a, 1 - x)
    tiny, c, d = 1e-300, 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)), -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1 + num * d
            c = 1 + num / c
            d = 1 / (d if abs(d) > tiny else tiny)
            c = c if abs(c) > tiny else tiny
            h *= d * c
    return front * h / a


def f_pvalue(f: float, d1: int, d2: int) -> float:
    """P(F >= f) for an F distribution with d1 and d2 degrees of freedom."""
    return betainc(d2 / 2, d1 / 2, d2 / (d2 + d1 * f))


def anova(grid: np.ndarray) -> dict:
    """grid[i, j]: the value for model seed i, data seed j (one run per cell). Standard two-way ANOVA without replication."""
    a, b = grid.shape
    mean = grid.mean()
    ss_model = b * ((grid.mean(1) - mean) ** 2).sum()
    ss_data = a * ((grid.mean(0) - mean) ** 2).sum()
    ss_total = ((grid - mean) ** 2).sum()
    ss_rest = ss_total - ss_model - ss_data  # interaction and noise cannot be told apart with one run per cell
    df_model, df_data, df_rest = a - 1, b - 1, (a - 1) * (b - 1)
    ms_rest = ss_rest / df_rest
    out = {}
    for name, ss, df in (("model seed", ss_model, df_model), ("data seed", ss_data, df_data)):
        f = (ss / df) / ms_rest
        out[name] = dict(share=ss / ss_total, ss=ss, df=df, F=f, p=f_pvalue(f, df, df_rest))
    out["remainder"] = dict(share=ss_rest / ss_total, ss=ss_rest, df=df_rest, F=float("nan"), p=float("nan"))
    out["mean"], out["sd"] = mean, grid.std(ddof=1)
    out["sd_model_means"], out["sd_data_means"] = grid.mean(1).std(ddof=1), grid.mean(0).std(ddof=1)
    return out


def table(name: str, grid: np.ndarray) -> None:
    r = anova(grid)
    print(f"\n{name}: mean {r['mean']:.4f}, sd over the {grid.size} runs {r['sd']:.4f}")
    print(f"{'source':<12}{'share of variance':>19}{'sum sq':>12}{'df':>4}{'F':>8}{'p':>8}")
    for k in ("model seed", "data seed", "remainder"):
        v = r[k]
        print(f"{k:<12}{v['share']:>18.1%}{v['ss']:>12.3g}{v['df']:>4}{v['F']:>8.2f}{v['p']:>8.3f}")
    ms, ds = r["model seed"]["share"], r["data seed"]["share"]
    big, small = ("model seed", "data seed") if ms >= ds else ("data seed", "model seed")
    sig = lambda k: r[k]["p"] < 0.05
    print(f"  Plain English: the {big} moves {name} more ({max(ms, ds):.0%} of the variance against {min(ms, ds):.0%} for the {small}); "
          f"averaged over the other seed, the 4 {big}s differ by an sd of {r['sd_model_means'] if big == 'model seed' else r['sd_data_means']:.4f}, "
          f"the {small}s by {r['sd_data_means'] if big == 'model seed' else r['sd_model_means']:.4f}. "
          f"{'Both are distinguishable from the remainder (p<0.05).' if sig('model seed') and sig('data seed') else 'Only the ' + big + ' clears p<0.05.' if sig(big) else 'Neither clears p<0.05 against the remainder.'}")


def plot(rows, key: str, label: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = plt.cm.tab10.colors
    for r in rows:
        steps, losses = zip(*r["val_curve"])
        ax.plot(steps[1:], losses[1:], color=colors[r[key]], alpha=0.7, lw=1.2, label=f"{label} {r[key]}" if r["model_seed" if key == "data_seed" else "data_seed"] == 0 else None)
    ax.set_xlabel("step"); ax.set_ylabel("validation loss"); ax.set_title(f"16 runs coloured by {label}"); ax.set_yscale("log")
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "runs"))
    args = ap.parse_args()
    runs = Path(args.runs)
    rows = [json.loads(l) for l in (runs / "summary.jsonl").read_text().splitlines()]
    n = int(round(len(rows) ** 0.5))
    assert n * n == len(rows), "the grid must be square"
    for key, name in (("final_val_loss", "final validation loss"), ("zorro", "Zorro accuracy"), ("copy_loss", "copying loss")):
        grid = np.zeros((n, n))
        for r in rows:
            grid[r["model_seed"], r["data_seed"]] = r[key]
        table(name, grid)
    plot(rows, "model_seed", "model seed", runs / "val_curves_by_model_seed.png")
    plot(rows, "data_seed", "data seed", runs / "val_curves_by_data_seed.png")
    print(f"\nplots written to {runs}")
