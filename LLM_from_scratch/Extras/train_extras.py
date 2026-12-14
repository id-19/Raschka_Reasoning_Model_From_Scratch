"""Item 8: instruction fine-tuning loop with linear warmup, cosine decay and gradient clipping (appendix D).

Bug hunt (item 8): this loop has 5 planted bugs. Find them by reading, before running. List them in your log, then
fix them and plot the schedule.

Tiny check on the CPU (also writes lr_schedule.png next to this file):
  uv run python LLM_from_scratch/Extras/train_extras.py
"""
import math
import sys
from itertools import islice
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Instruct"))

from instruct_setup import load_model, make_loaders  # type: ignore  # noqa: E402
from train_instruct import evaluate, summed_loss  # type: ignore  # noqa: E402


def train_with_extras(model, train_loader, val_loader, device, epochs, peak_lr, eval_every,
                      initial_lr=3e-5, min_lr=1e-6, warmup_frac=0.2, max_norm=1.0, eval_batches=7):
    """Linear warmup from initial_lr to peak_lr, then cosine decay to min_lr; gradients are clipped to a global norm
    of max_norm once warmup is over. Returns (history, lrs), lrs holding the learning rate of every step."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=0.1)
    train_sample = list(islice(train_loader, eval_batches))
    total_steps = epochs * len(train_loader)
    warmup_steps = int(warmup_frac * total_steps)
    lr_increment = (peak_lr - initial_lr) / total_steps
    history, lrs = [], []

    def record(step):
        row = {"step": step,
               "train_loss": evaluate(model, train_sample, device),
               "val_loss": evaluate(model, val_loader, device)}
        history.append(row)
        print(f"step {step}/{total_steps}: train loss {row['train_loss']:.3f}, val loss {row['val_loss']:.3f}")

    record(0)
    step = 0
    for _ in range(epochs):
        for inputs, targets in train_loader:
            step += 1
            model.train()
            if step <= warmup_steps:
                lr = initial_lr + step * lr_increment
            else:
                progress = step / total_steps
                lr = min_lr + (peak_lr - min_lr) * (1 + math.cos(math.pi * progress))
            for group in optimizer.param_groups:
                group = {**group, "lr": lr}
            lrs.append(lr)

            optimizer.zero_grad()
            loss, n = summed_loss(model, inputs, targets, device)
            loss = loss / n
            if step > warmup_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            loss.backward()
            optimizer.step()
            if step % eval_every == 0 or step == total_steps:
                record(step)
    return history, lrs


def plot_lrs(lrs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(lrs) + 1), lrs)
    ax.set(xlabel="step", ylabel="learning rate")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    torch.manual_seed(123)
    train_loader, val_loader, _ = make_loaders(quick=True)
    model, device = load_model(quick=True)
    history, lrs = train_with_extras(model, train_loader, val_loader, device, epochs=1, peak_lr=1e-3, eval_every=2)
    plot_lrs(lrs, HERE / "lr_schedule.png")
    print(f"{len(lrs)} steps, first lr {lrs[0]:.2e}, max lr {max(lrs):.2e}, last lr {lrs[-1]:.2e}")
