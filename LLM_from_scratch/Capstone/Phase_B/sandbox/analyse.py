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
    ratio = r[big]["ss"] / r[small]["ss"]  # both have the same df, so the ratio of mean squares is the ratio of sums of squares
    p_apart = min(1.0, 2 * f_pvalue(ratio, r[big]["df"], r[small]["df"]))  # two-sided: is the larger one really larger than the other?
    sig = lambda k: r[k]["p"] < 0.05
    sds = {"model seed": r["sd_model_means"], "data seed": r["sd_data_means"]}
    head = (f"  Plain English: the {big} moves {name} more in this sample ({max(ms, ds):.0%} of the variance against {min(ms, ds):.0%} for the {small}), "
            f"with seed-means differing by an sd of {sds[big]:.4f} against {sds[small]:.4f}. ")
    if p_apart < 0.05:
        verdict = f"The two are distinguishable (variance ratio {ratio:.1f}, p={p_apart:.3f}): the {big} matters more."
    else:
        verdict = f"But the two are NOT distinguishable from each other (variance ratio {ratio:.1f}, two-sided p={p_apart:.2f}), so no winner is named."
    print(head + verdict + (" Each clears p<0.05 against the remainder." if sig("model seed") and sig("data seed") else
                            f" Only the {'model seed' if sig('model seed') else 'data seed'} clears p<0.05 against the remainder." if sig("model seed") or sig("data seed")
                            else " Neither clears p<0.05 against the remainder."))


def gamma_p(a: float, x: float) -> float:
    """Regularised lower incomplete gamma P(a, x), by series (x < a + 1) or continued fraction."""
    if x <= 0:
        return 0.0
    if x < a + 1:
        term = total = 1 / a
        for n in range(1, 1000):
            term *= x / (a + n)
            total += term
            if term < total * 1e-14:
                break
        return total * math.exp(-x + a * math.log(x) - math.lgamma(a))
    tiny = 1e-300
    b, c = x + 1 - a, 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = d if abs(d) > tiny else tiny
        c = b + an / c
        c = c if abs(c) > tiny else tiny
        d = 1 / d
        h *= d * c
        if abs(d * c - 1) < 1e-14:
            break
    return 1 - math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_quantile(q: float, df: int) -> float:
    lo, hi = 0.0, 10.0 * df + 100
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gamma_p(df / 2, mid / 2) < q else (lo, mid)
    return (lo + hi) / 2


def sd_interval(var: float, df: int) -> tuple[float, float, float]:
    """sd and its 95% chi-square interval from a variance with df degrees of freedom."""
    return math.sqrt(var), math.sqrt(df * var / chi2_quantile(0.975, df)), math.sqrt(df * var / chi2_quantile(0.025, df))


def pooled_var(groups: list[np.ndarray]) -> tuple[float, int]:
    """Variance pooled over groups of values (within-group), with its degrees of freedom."""
    df = sum(len(g) - 1 for g in groups)
    return sum(((g - g.mean()) ** 2).sum() for g in groups) / df, df


def variability(runs: Path) -> None:
    """sd of the final numbers when only the order / the data seed / the model seed changes, on the small and the large test sets."""
    grid = [json.loads(l) for l in (runs / "summary.jsonl").read_text().splitlines()]
    order = [json.loads(l) for l in (runs / "order" / "summary.jsonl").read_text().splitlines()]
    big = json.loads((runs / "rescore.json").read_text())
    metrics = [("validation loss", "small (32k tok)", lambda n, r: r["final_val_loss"]), ("validation loss", "large (327k tok)", lambda n, r: big[n]["val_big"]),
               ("Zorro", "small (200/phen.)", lambda n, r: r["zorro"]), ("Zorro", "large (all pairs)", lambda n, r: big[n]["zorro_big"]),
               ("copying loss", "small (300 seq)", lambda n, r: r["copy_loss"]), ("copying loss", "large (3000 seq)", lambda n, r: big[n]["copy_big"])]
    fig_rows = {}
    for metric, size, get in metrics:
        g = np.zeros((4, 4))
        for r in grid:
            g[r["model_seed"], r["data_seed"]] = get(f"m{r['model_seed']}_d{r['data_seed']}", r)
        o = np.array([get(f"order/o{r['order_seed']}", r) for r in order])
        v_order, df_o = pooled_var([o])
        v_data0, df_d0 = pooled_var([g[0]])  # data seed varies, model seed 0
        v_data, df_d = pooled_var(list(g))  # data seed varies, pooled within each model seed (rows)
        v_model, df_m = pooled_var(list(g.T))  # model seed varies, pooled within each data seed (columns)
        print(f"\n{metric}, {size}: mean {g.mean():.4f}")
        print(f"  {'source':<46}{'sd':>9}{'95% interval':>22}{'df':>4}")
        for label, var, df in (("only the order varies (4 runs)", v_order, df_o), ("data seed varies, model seed 0 (4 runs)", v_data0, df_d0),
                               ("data seed varies, pooled within model seeds", v_data, df_d), ("model seed varies, pooled within data seeds", v_model, df_m)):
            sd, lo, hi = sd_interval(var, df)
            print(f"  {label:<46}{sd:>9.4f}{f'[{lo:.4f}, {hi:.4f}]':>22}{df:>4}")
        for label, num, dn, a, b in (("data seed (model seed 0) / order", v_data0, v_order, df_d0, df_o), ("data seed (pooled) / order", v_data, v_order, df_d, df_o),
                                     ("model seed (pooled) / data seed (pooled)", v_model, v_data, df_m, df_d)):
            f = num / dn
            p = min(1.0, 2 * min(f_pvalue(f, a, b), 1 - f_pvalue(f, a, b)))
            print(f"  variance ratio {label}: F({a},{b}) = {f:.2f}, two-sided p = {p:.2f}")
        if size.startswith("large") and metric == "validation loss":
            fig_rows = {"model seed varies\n(data seed 0)": g[:, 0], "data seed varies\n(model seed 0)": g[0], "only order varies\n(model 0, data 0)": o}
    if fig_rows:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        rng = np.random.default_rng(0)
        for i, (label, vals) in enumerate(fig_rows.items()):
            ax.scatter(i + rng.uniform(-0.08, 0.08, len(vals)), vals, s=40, color=plt.cm.tab10.colors[i], zorder=3)
            ax.hlines(vals.mean(), i - 0.25, i + 0.25, color="black", lw=1.5)
        ax.set_xticks(range(len(fig_rows))); ax.set_xticklabels(list(fig_rows)); ax.set_xlim(-0.6, len(fig_rows) - 0.4)
        ax.set_ylabel("final validation loss (327k-token set)"); ax.set_title("4 runs per group, bar = mean"); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(runs / "seed_groups_strip.png", dpi=130); plt.close(fig)
        print(f"\nfigure: {runs / 'seed_groups_strip.png'}")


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
    if (runs / "rescore.json").exists() and (runs / "order" / "summary.jsonl").exists():
        variability(runs)
