"""Plot what score.py wrote, and print how many tokens each skill took to reach 90% of its final score.

Run from Phase_B: uv run --no-sync python -m learning_dynamics.plot --run runs/dynamics_s0 [runs/dynamics_s1 runs/dynamics_s2]

With several runs each plot shows the mean as a bold line, the min to max as a band, and each run as a thin line. Runs are
labelled by their two seeds: init (starting weights) and data (training data order); runs_compared.png has one colour per run.
Writes into RUN/plots/ (of the first run, or --out): one figure per measure, zorro_grid.png (Zorro by group), runs_compared.png,
samples.txt (the samples of the first run, ordered by checkpoint), tokens_to_90.txt (the table, also printed).
"""
import argparse
import json
from pathlib import Path

import torch

import matplotlib

matplotlib.use("Agg")  # draws to a file, opens no window
import matplotlib.pyplot as plt

from matplotlib.ticker import NullFormatter

from plot_run import COLORS, GRID, INK, MUTED

LOWER_IS_BETTER = {"frequency_loss", "copying"}  # losses; the other measures are accuracies
PAIR_MEASURES = ("zorro",)
CHANCE_FLOOR = 0.55  # a pair accuracy at or below this at the end counts as "not learned" in the table
EXTRA = ["#8e44ad", "#c0392b", "#7f8c8d", "#d4ac0d", "#16a085", "#2c3e50"]


def run_label(run: Path) -> str:
    """"init 0, data 1": the seed of the starting weights and the seed of the data order, read from the run's checkpoint."""
    folder = run / "pretrain" if (run / "pretrain").exists() else run
    for path in [folder / "latest.pt", *sorted(folder.glob("step_*.pt"))]:
        if path.exists():
            data = torch.load(path, map_location="cpu", weights_only=True)["data"]
            return f"init {data['seed']}, data {data.get('data_seed', data['seed'])}"
    return run.name


def read_rows(run: Path) -> list[dict]:
    path = run / "dynamics.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def flatten(measure: str, result: dict) -> dict[str, float]:
    """One number per curve: {"zorro/overall": ..., "zorro/binding-principle_a": ..., "copying/second_copy": ...}."""
    if measure in PAIR_MEASURES:
        values = {"overall": result["overall"], **result["per_phenomenon"]}
    elif measure == "pronoun":
        values = {f"distance_{d}": v for d, v in result.items()}
    elif measure == "samples":
        return {}
    else:
        values = result
    return {f"{measure}/{k}": v for k, v in values.items() if v is not None}


def curves(runs: list[Path]) -> dict[str, dict[str, tuple[list[int], list[float]]]]:
    """name -> run label -> (tokens, values), checkpoints in order."""
    out: dict[str, dict] = {}
    labels = [run_label(run) for run in runs]
    for run, label in zip(runs, labels):
        if labels.count(label) > 1:
            label = f"{label} ({run.name})"  # two runs with the same seeds
        for row in sorted(read_rows(run), key=lambda r: r["tokens"]):
            for name, value in flatten(row["measure"], row["result"]).items():
                xs, ys = out.setdefault(name, {}).setdefault(label, ([], []))
                xs.append(row["tokens"])
                ys.append(value)
    return out


def draw(ax, by_run: dict, color: str, label: str | None = None, lw: float = 2, alpha_band: float = 0.2) -> None:
    """Mean over runs as a line, min to max as a band. Runs are lined up by token count."""
    tokens = sorted({t for xs, _ in by_run.values() for t in xs})
    rows = [[dict(zip(*r)).get(t) for t in tokens] for r in by_run.values()]
    kept = [t for t, column in zip(tokens, zip(*rows)) if all(v is not None for v in column)]
    columns = [[v for v in column] for t, column in zip(tokens, zip(*rows)) if t in kept]
    mean = [sum(c) / len(c) for c in columns]
    ax.plot(kept, mean, color=color, lw=lw, marker="o", ms=3, label=label)
    if len(by_run) > 1 and alpha_band:
        for xs, ys in by_run.values():
            ax.plot(xs, ys, color=color, lw=0.7, alpha=0.5)
    if len(by_run) > 1:
        ax.fill_between(kept, [min(c) for c in columns], [max(c) for c in columns], color=color, alpha=alpha_band, lw=0)


def style(ax, title: str, ylabel: str, accuracy: bool) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel("training tokens seen")
    ax.set_ylabel(ylabel)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if accuracy:
        ax.set_ylim(0, 1.02)


def figure(path: Path, title: str, ylabel: str, accuracy: bool, lines: list[tuple[str, dict]], dashed: set[str] = frozenset(), colors: dict[str, str] | None = None) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    for i, (label, by_run) in enumerate(lines):
        draw(ax, by_run, (colors or {}).get(label) or (COLORS + EXTRA)[i % 9], label)
        if label in dashed:
            ax.lines[-1].set_linestyle("--")
    if accuracy:
        ax.axhline(0.5, color=MUTED, lw=1, dashes=(6, 4))  # chance, for two-way choices
    style(ax, title, ylabel, accuracy)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def grid_by_term(path: Path, measure: str, data: dict, terms: dict[str, str]) -> None:
    """Small multiples, one per group of phenomena (Zorro's phenomenon): thin lines per phenomenon, bold the group mean."""
    groups: dict[str, list[str]] = {}
    for name in data:
        uid = name.split("/", 1)[1]
        if name.startswith(f"{measure}/") and uid in terms:
            groups.setdefault(terms[uid], []).append(name)
    cols = 4
    rows = -(-len(groups) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows), sharey=True, squeeze=False, layout="constrained")
    for ax, (term, names) in zip(axes.flat, sorted(groups.items())):
        for name in names:
            draw(ax, data[name], "#bbbbbb", lw=0.8, alpha_band=0)
        mean = {run: ([], []) for run in data[names[0]]}
        for run in mean:
            tokens = data[names[0]][run][0]
            for i, t in enumerate(tokens):
                mean[run][0].append(t)
                mean[run][1].append(sum(data[n][run][1][i] for n in names) / len(names))
        draw(ax, mean, COLORS[0])
        style(ax, f"{term} ({len(names)})", "", True)
        ax.set_xlabel("")
    for ax in list(axes.flat)[len(groups):]:
        ax.set_visible(False)
    fig.suptitle(f"{measure}: accuracy by group of phenomena (bold: group mean, grey: each phenomenon)", fontsize=10)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def tokens_to_90(measure: str, tokens: list[int], values: list[float]) -> int | None:
    """First checkpoint at 90% of the final score (accuracy), or 90% of the way from the first loss to the final loss. None: never learned."""
    final = values[-1]
    if measure in LOWER_IS_BETTER:
        reached = [t for t, v in zip(tokens, values) if values[0] - final > 0 and (values[0] - v) / (values[0] - final) >= 0.9]
    else:
        if final <= CHANCE_FLOOR and measure in PAIR_MEASURES:
            return None
        reached = [t for t, v in zip(tokens, values) if v >= 0.9 * final]
    return reached[0] if reached else None


def table(data: dict) -> str:
    """Per curve: tokens to 90% of its final score for each run, and the range over runs."""
    labels = sorted({label for by_run in data.values() for label in by_run})
    lines = [f"{'measure/curve':<52}" + "".join(f"{label:<16}" for label in labels) + "range over runs", "-" * (52 + 16 * len(labels) + 20)]
    for name, by_run in data.items():
        measure = name.split("/")[0]
        found = {label: tokens_to_90(measure, *series) for label, series in by_run.items()}
        have = [t for t in found.values() if t]
        shown = "".join(f"{(f'{found[l] / 1e6:.3g}M' if found.get(l) else '-'):<16}" for l in labels)
        spread = f"{min(have) / 1e6:.3g}M to {max(have) / 1e6:.3g}M" if have else "-"
        lines.append(f"{name:<52}{shown}{spread}   (final " + ", ".join(f"{s[1][-1]:.3f}" for s in by_run.values()) + ")")
    return "\n".join(lines)


def compare_runs(path: Path, data: dict) -> None:
    """One colour per run, for a few headline curves: differences between runs that share the init seed come from data order, and between those that share the data seed from init."""
    picks = [("zorro/overall", "Zorro, mean", True), ("frequency_loss/all", "validation loss", False), ("copying/second_copy", "second-copy loss", False),
             ("pronoun/distance_0", "pronoun, same sentence run", True)]
    picks = [p for p in picks if p[0] in data]
    if not picks:
        return
    fig, axes = plt.subplots(1, len(picks), figsize=(4.2 * len(picks), 3.6), squeeze=False, layout="constrained")
    for ax, (name, title, accuracy) in zip(axes[0], picks):
        for i, (label, (xs, ys)) in enumerate(sorted(data[name].items())):
            ax.plot(xs, ys, color=(COLORS + EXTRA)[i % 9], lw=1.8, marker="o", ms=3, label=label)
        style(ax, title, "", accuracy)
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, nargs="+", required=True, help="one or more run folders (seeds)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or args.run[0] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False})
    data = curves(args.run)
    pick = lambda prefix: {n.split("/", 1)[1]: v for n, v in data.items() if n.startswith(prefix + "/")}

    present = [m for m in PAIR_MEASURES if f"{m}/overall" in data]
    if present:
        figure(out / "grammar_overall.png", "Zorro, mean over paradigms", "pairs where the grammatical sentence wins", True,
               [(m, data[f"{m}/overall"]) for m in present])
    rows = [row for run in args.run for row in read_rows(run)]
    for m in ("zorro",):
        terms = next((r["result"]["terms"] for r in rows if r["measure"] == m), None)
        if terms:
            grid_by_term(out / f"{m}_grid.png", m, data, terms)
    if "frequency_loss/all" in data:
        figure(out / "frequency_loss.png", "Validation loss by how common the token is", "loss per token (nats)", False,
               [(k, v) for k, v in pick("frequency_loss").items()])
    if "copying/second_copy" in data:
        figure(out / "copying.png", "Random tokens shown twice: loss on each copy", "loss per token (nats)", False,
               [(k, v) for k, v in pick("copying").items()])
    if "pronoun/distance_0" in data:
        figure(out / "pronoun.png", "He or she, by sentences since the name", "right pronoun wins", True,
               [(k, v) for k, v in pick("pronoun").items()])
    cap = pick("capitals")
    if cap:
        lines = sorted((k, v) for k, v in cap.items() if "/" in k)  # group/cued and group/plain
        groups = sorted({k.split("/")[0] for k, _ in lines})
        colors = {k: (COLORS + EXTRA)[groups.index(k.split("/")[0]) % 9] for k, _ in lines}
        figure(out / "capitals.png", "Right spelling wins (dashed: name-cued templates)", "right spelling wins", True,
               lines, {k for k, _ in lines if k.endswith("/cued")}, colors)

    compare_runs(out / "runs_compared.png", data)
    sample_rows = sorted((r for r in read_rows(args.run[0]) if r["measure"] == "samples"), key=lambda r: (r["tokens"], r["step"]))
    text = []
    for r in sample_rows:
        text.append(f"===== step {r['step']}, {r['tokens']:,} tokens =====")
        for kind in ("greedy", "sampled"):
            for i, s in enumerate(r["result"][kind]):
                text.append(f"[{kind} {i + 1}] {s}\n")
    (out / "samples.txt").write_text("\n".join(text))
    summary = table(data)
    (out / "tokens_to_90.txt").write_text(summary + "\n")
    print(summary)
    print(f"plots in {out}")


if __name__ == "__main__":
    main()
