"""Draws a run's log as one picture: loss, whole-model gradient size, and gradient size per part of the model.

uv run --no-sync python plot_run.py runs/hybrid_tinystories_s0
uv run --no-sync python plot_run.py runs/hybrid_tinystories_s0 runs/vanilla_tinystories_s0    # compare up to 3

It only reads log.jsonl, so it also works while the run is still going. Saves gradients.png in the first folder (or --out).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draws to a file, opens no window
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import MaxNLocator, NullLocator

COLORS = ["#257de0", "#f47230", "#00b894"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
INK, MUTED, GRID = "#191919", "#666666", "#e8e8e8"


def read_log(folder: Path) -> list[dict]:
    rows = []
    for line in (folder / "log.jsonl").read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line the run is still writing
    return rows


def series(rows: list[dict], key: str) -> tuple[list[int], list[float]]:
    kept = [(row["step"], row[key]) for row in rows if row.get(key) is not None]
    return [step for step, _ in kept], [value for _, value in kept]


def part_order(name: str) -> tuple[int, str]:
    """embed, then block 0 to the last, then final_norm."""
    first = name.split(".")[0]
    return (-1 if name == "embed" else int(first) if first.isdigit() else 10**6, name)


def plain_ticks(lo: float, hi: float) -> list[float]:
    """Ticks 1, 2 or 5 times a power of ten inside [lo, hi]; only the powers of ten when there are many.
    When the range is inside one decade, plain round numbers such as 0.6, 0.8, 1.0."""
    cands = [(m * 10.0**k, m) for k in range(-12, 13) for m in (1, 2, 5) if lo <= m * 10.0**k <= hi]
    ticks = [value for value, _ in cands]
    if len(ticks) > 6:
        ticks = [value for value, m in cands if m == 1]
    if len(ticks) < 3:
        ticks = [t for t in MaxNLocator(5).tick_values(lo, hi) if lo <= t <= hi]
    return sorted(ticks) or [lo, hi]


def draw(folders: list[Path], out: Path, max_norm: float = 1.0) -> None:
    logs = [read_log(folder) for folder in folders]
    with_parts = [(folder, rows) for folder, rows in zip(folders, logs) if any("grad_parts" in row for row in rows)]
    sizes = [size for _, rows in with_parts for row in rows for size in row.get("grad_parts", {}).values() if size > 0]
    vmin = min(sizes) if sizes else 1e-2
    vmax = max(sizes) if sizes else 1.0
    if vmax <= vmin:
        vmax = vmin * 10
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(11, 3.6 + 3.8 * len(with_parts)), layout="constrained")
    grid = fig.add_gridspec(1 + len(with_parts), 2, height_ratios=[3.4] + [3.8] * len(with_parts))
    loss_ax, norm_ax = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    for folder, rows, color in zip(folders, logs, COLORS):
        loss_ax.plot(*series(rows, "train_loss"), color=color, lw=1, alpha=0.45, label=f"{folder.name}, train")
        loss_ax.plot(*series(rows, "val_loss"), color=color, lw=2, marker="o", ms=3, label=f"{folder.name}, validation")
        norm_ax.plot(*series(rows, "grad_norm"), color=color, lw=2, label=folder.name)
    norm_ax.axhline(max_norm, color=MUTED, lw=1.5, dashes=(6, 4), zorder=1, label=f"clipped above {max_norm:g}")
    norm_ax.set_yscale("log")
    lo, hi = norm_ax.get_ylim()
    ticks = plain_ticks(lo, hi)
    norm_ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    norm_ax.yaxis.set_minor_locator(NullLocator())
    for ax, title in ((loss_ax, "Loss"), (norm_ax, "Gradient size, whole model, before clipping")):
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("step")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8)

    for i, (folder, rows) in enumerate(with_parts):
        rows = [row for row in rows if "grad_parts" in row]
        names = sorted({name for row in rows for name in row["grad_parts"]}, key=part_order)
        table = [[max(row["grad_parts"].get(name, 0.0), vmin) for row in rows] for name in names]
        ax = fig.add_subplot(grid[1 + i, :])
        steps = [row["step"] for row in rows]
        # shared colours across runs, so the same shade is the same size in both
        mesh = ax.pcolormesh([0] + steps, range(len(names) + 1), table, cmap=BLUES, norm=LogNorm(vmin, vmax))
        ax.set_yticks([y + 0.5 for y in range(len(names))], names)
        ax.invert_yaxis()
        ax.tick_params(length=0)
        ax.set_title(f"Gradient size per part: {folder.name}", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("step")
        bar = fig.colorbar(mesh, ax=ax, pad=0.01)
        bar.outline.set_visible(False)
        bar.set_label("gradient size (log scale)")
        ticks = plain_ticks(vmin, vmax)
        bar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
        bar.ax.yaxis.set_minor_locator(NullLocator())
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+", help="1 to 3 run folders")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if len(args.runs) > len(COLORS):
        raise SystemExit(f"at most {len(COLORS)} runs in one picture")
    for folder in args.runs:
        if not (folder / "log.jsonl").is_file():
            raise SystemExit(f"no log.jsonl in {folder}")
    out = args.out or args.runs[0] / "gradients.png"
    draw(args.runs, out)
    print(out)
