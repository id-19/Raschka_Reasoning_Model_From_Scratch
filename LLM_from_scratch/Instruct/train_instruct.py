"""Item 7: instruction fine-tuning run, written by Claude to meet training_spec.md.

Debug on the tiny model (CPU, light):
  uv run python LLM_from_scratch/Instruct/train_instruct.py --quick
The real run (GPT-2 124M, loads the GPU):
  uv run python LLM_from_scratch/Instruct/train_instruct.py

Output goes to runs/quick or runs/gpt2: best.pt, history.jsonl and loss.png.
"""
import json
import math
import sys
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F

from instruct_setup import load_model, load_splits, make_loaders, print_samples  # type: ignore

HERE = Path(__file__).resolve().parent
IGNORE_INDEX = -100  # what collate puts on prompt and padding targets


def summed_loss(model, inputs, targets, device):
    """Total loss over the counted targets, and how many there are."""
    inputs, targets = inputs.to(device), targets.to(device)
    logits = model(inputs)
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE_INDEX, reduction="sum")
    return loss, (targets != IGNORE_INDEX).sum().item()


def evaluate(model, loader, device):
    """Average loss per counted target over the whole loader."""
    was_training = model.training
    model.eval()  # dropout off
    total, count = 0.0, 0
    with torch.no_grad():
        for inputs, targets in loader:
            loss, n = summed_loss(model, inputs, targets, device)
            total += loss.item()
            count += n
    model.train(was_training)
    return total / count


def save_best(model, step, val_loss, path):
    """Write to a temporary file first, so an interrupted save can't damage the old best.pt."""
    tmp = path.with_suffix(".tmp.pt")
    torch.save({"model": model.state_dict(), "step": step, "val_loss": val_loss}, tmp)
    tmp.replace(path)


def train(model, train_loader, val_loader, device, epochs, lr, eval_every, out_dir,
          sample_entries=(), eval_batches=7):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path, history_path = out_dir / "best.pt", out_dir / "history.jsonl"
    best_path.unlink(missing_ok=True)
    history_path.write_text("")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    train_sample = list(islice(train_loader, eval_batches))  # the same batches at every record
    last_step = epochs * len(train_loader)
    history, best_val = [], math.inf

    def record(step):
        nonlocal best_val
        row = {"step": step,
               "train_loss": evaluate(model, train_sample, device),
               "val_loss": evaluate(model, val_loader, device)}
        history.append(row)
        with history_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"step {step}/{last_step}: train loss {row['train_loss']:.3f}, val loss {row['val_loss']:.3f}")
        if row["val_loss"] < best_val:
            best_val = row["val_loss"]
            save_best(model, step, best_val, best_path)
        if sample_entries:
            print_samples(model, sample_entries, device)

    record(0)
    step = 0
    for _ in range(epochs):
        for inputs, targets in train_loader:
            step += 1
            model.train()  # dropout on
            loss, n = summed_loss(model, inputs, targets, device)
            loss = loss / n
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is {loss.item()} at step {step}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % eval_every == 0 or step == last_step:
                record(step)
    return history


def plot_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = [row["step"] for row in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, [row["train_loss"] for row in history], label="train (fixed batches)")
    ax.plot(steps, [row["val_loss"] for row in history], label="validation")
    best = min(history, key=lambda row: row["val_loss"])
    ax.axvline(best["step"], color="gray", linestyle=":", label=f"best: step {best['step']}")
    ax.set(xlabel="step", ylabel="loss per counted token")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    torch.manual_seed(123)
    train_loader, val_loader, test_entries = make_loaders(quick)
    model, device = load_model(quick)
    settings = {"lr": 1e-3, "eval_every": 5} if quick else {"lr": 5e-5, "eval_every": 20}
    out_dir = HERE / "runs" / ("quick" if quick else "gpt2")

    history = train(model, train_loader, val_loader, device, epochs=2, out_dir=out_dir,
                    sample_entries=load_splits()[1][:2], **settings)
    plot_history(history, out_dir / "loss.png")

    best = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(best["model"])
    print(f"\n=== test examples, using the best model (step {best['step']}, val loss {best['val_loss']:.3f})")
    print_samples(model, test_entries[:3], device)
