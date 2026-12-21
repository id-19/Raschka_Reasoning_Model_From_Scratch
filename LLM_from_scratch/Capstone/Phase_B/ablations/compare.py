"""Compare the sweep runs. Run from Phase_B:

uv run --no-sync python -m ablations.compare --runs runs/ablation_*
Prints a table of final validation loss per run, the best lr per warmup and per optimizer, and the runs that diverged.
Draws val_curves.png and final_vs_lr.png in --out.
"""
import argparse
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

SPIKE = 2.0  # a train loss more than this many times the lowest one before it counts as a spike


def read_log(run: Path) -> list[dict]:
    return [json.loads(line) for line in (run / "pretrain" / "log.jsonl").read_text().splitlines() if line.strip()]


def run_settings(run: Path) -> dict:
    """optimizer, peak lr and warmup of a run: from its checkpoint, else from its folder name."""
    latest = run / "pretrain" / "latest.pt"
    if latest.exists():
        c = torch.load(latest, map_location="cpu", weights_only=True)["train_config"]
        return dict(optimizer=c["optimizer"], lr=c["peak_lr"], warmup=c["warmup_frac"])
    m = re.search(r"(adamw_)?lr_([0-9.e+-]+?)(?:_wu(\d+))?$", run.name)
    if m is None:
        raise ValueError(f"{run}: no checkpoint, and the name does not say optimizer, lr and warmup")
    return dict(optimizer="adamw" if m.group(1) else "muon", lr=float(m.group(2)), warmup=int(m.group(3) or 2) / 100)


def summarise(run: Path) -> dict:
    log = read_log(run)
    val = [(r["step"], r["val_loss"]) for r in log if r.get("val_loss") is not None]
    train = [(r["step"], r["train_loss"]) for r in log if r.get("train_loss") is not None]
    nan = any(not math.isfinite(v) for _, v in val + train)
    spike, low = False, math.inf
    for _, loss in train:
        spike = spike or loss > SPIKE * low
        low = min(low, loss)
    finite_val = [v for _, v in val if math.isfinite(v)]
    final = val[-1][1] if val else math.nan
    why = []
    if nan:
        why.append("NaN")
    if spike:
        why.append(f"loss spike > {SPIKE:g}x")
    if finite_val and not final < val[0][1]:
        why.append("final val above start")
    return dict(run=run.name, **run_settings(run), val=val, final=final, step=val[-1][0] if val else 0, why=why)


def table(rows: list[dict]) -> str:
    lines = [f"{'run':28} {'optimizer':9} {'lr':>8} {'warmup':>6} {'step':>6} {'final val':>9}  note"]
    for r in sorted(rows, key=lambda r: (r["optimizer"], r["warmup"], r["lr"])):
        lines.append(f"{r['run']:28} {r['optimizer']:9} {r['lr']:8.0e} {r['warmup']:6.2f} {r['step']:6d} {r['final']:9.4f}  {', '.join(r['why'])}")
    lines.append("")
    groups = {}
    for r in rows:
        if math.isfinite(r["final"]):
            groups.setdefault((r["optimizer"], r["warmup"]), []).append(r)
    for (opt, wu), rs in sorted(groups.items()):
        best = min(rs, key=lambda r: r["final"])
        lines.append(f"best lr for {opt}, warmup {wu:.2f}: {best['lr']:.0e} (final val {best['final']:.4f})")
    bad = [r for r in rows if r["why"]]
    lines.append("diverged: " + ("; ".join(f"{r['run']} ({', '.join(r['why'])})" for r in bad) if bad else "none"))
    return "\n".join(lines)


def plot(rows: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    muon_lrs = sorted({r["lr"] for r in rows if r["optimizer"] == "muon"})
    colours = {lr: plt.cm.viridis(i / max(1, len(muon_lrs) - 1)) for i, lr in enumerate(muon_lrs)}
    wus = sorted({r["warmup"] for r in rows if r["optimizer"] == "muon"})
    styles = {wu: ["-", "--", ":", "-."][i % 4] for i, wu in enumerate(wus)}
    fig, ax = plt.subplots(figsize=(9, 6))
    for r in rows:
        steps, losses = zip(*r["val"])
        if r["optimizer"] == "muon":
            ax.plot(steps, losses, color=colours[r["lr"]], linestyle=styles[r["warmup"]], label=f"muon lr {r['lr']:.0e}, warmup {r['warmup']:.2f}")
        else:
            ax.plot(steps, losses, color="grey", linestyle=(0, (1, 3)), label=f"adamw lr {r['lr']:.0e}, warmup {r['warmup']:.2f}")
    finals = [r["final"] for r in rows if math.isfinite(r["final"])]
    if finals:
        ax.set_ylim(min(finals) * 0.95, min(max(finals) * 1.3, 4 * min(finals)))  # a diverged run does not squash the rest
    ax.set_xlabel("step")
    ax.set_ylabel("validation loss")
    ax.legend(fontsize=6, ncol=2)
    fig.savefig(out / "val_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for label, chosen in [(f"muon, warmup {wu:.2f}", [r for r in rows if r["optimizer"] == "muon" and r["warmup"] == wu]) for wu in wus] + [("adamw", [r for r in rows if r["optimizer"] == "adamw"])]:
        chosen = sorted((r for r in chosen if math.isfinite(r["final"])), key=lambda r: r["lr"])
        if chosen:
            ax.plot([r["lr"] for r in chosen], [r["final"] for r in chosen], marker="o", label=label)
    ax.set_xscale("log")
    ax.set_xlabel("peak lr")
    ax.set_ylabel("final validation loss")
    ax.legend()
    fig.savefig(out / "final_vs_lr.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True, help="run folders, each with pretrain/log.jsonl")
    parser.add_argument("--out", default="runs/ablation_plots")
    args = parser.parse_args()
    rows = [summarise(Path(r)) for r in args.runs if (Path(r) / "pretrain" / "log.jsonl").exists()]
    if not rows:
        raise SystemExit("no run has a pretrain/log.jsonl yet")
    text = table(rows)
    print(text)
    plot(rows, Path(args.out))
    (Path(args.out) / "table.txt").write_text(text + "\n")
    print(f"plots and table in {args.out}")


if __name__ == "__main__":
    main()
