"""Item 7: instruction fine-tuning run, written by Claude to meet training_spec.md.

Debug on the tiny model (CPU, light):
  uv run python LLM_from_scratch/Instruct/train_instruct.py --quick
The real run (GPT-2 124M, loads the GPU):
  uv run python LLM_from_scratch/Instruct/train_instruct.py
Add --track to either to also record attention and gradient statistics at every record (track_inside.py;
it changes nothing about training), e.g. the tiny check:
  uv run python LLM_from_scratch/Instruct/train_instruct.py --quick --track
Memory: --micro-batch N splits every loader batch into chunks of N rows and accumulates their gradients, with one
weight update per loader batch (the same update as without it, up to rounding), e.g.
  uv run python LLM_from_scratch/Instruct/train_instruct.py --micro-batch 2 --track
Optional flags: --epochs N (2), --lr X (1e-3 quick, 5e-5 real), --eval-every N (5 quick, 20 real), --out NAME
(directory under runs/, default quick or gpt2), e.g. a longer real run kept apart from the first one:
  uv run python LLM_from_scratch/Instruct/train_instruct.py --epochs 10 --out gpt2_long --track

Output goes to runs/quick or runs/gpt2 (or runs/NAME): best.pt, history.jsonl and loss.png (and inside/ with --track).
"""
import argparse
import contextlib
import json
import math
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F

from instruct_setup import load_model, load_splits, make_loaders, print_samples  # type: ignore

HERE = Path(__file__).resolve().parent
IGNORE_INDEX = -100  # what collate puts on prompt and padding targets
PAD_ID = 50256  # <|endoftext|>, what collate pads inputs with


def summed_loss(model, inputs, targets, device):
    """Total loss over the counted targets, and how many there are."""
    inputs, targets = inputs.to(device), targets.to(device)
    logits = model(inputs)
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE_INDEX, reduction="sum")
    return loss, (targets != IGNORE_INDEX).sum().item()


def trim_padding(inputs, targets):
    """Drop the trailing columns that are padding in every row (input == PAD_ID and target == -100). Causal attention
    and ignored targets mean they change neither the loss nor the gradients. Returns None if nothing is left."""
    pad = ((inputs == PAD_ID) & (targets == IGNORE_INDEX)).all(dim=0)
    keep = (~pad).nonzero()
    if len(keep) == 0:
        return None
    end = int(keep[-1]) + 1
    return inputs[:, :end], targets[:, :end]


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
          sample_entries=(), eval_batches=7, on_record=None, amp_dtype=None, micro_batch=None):
    """amp_dtype (e.g. torch.bfloat16) runs only the training forward under autocast; weights, optimizer,
    evaluation and the tracker stay in fp32.
    micro_batch=m (gradient accumulation) splits each loader batch into chunks of m rows: each chunk's summed loss is
    divided by the counted targets of the WHOLE batch and back-propagated, so the accumulated gradient is the
    full-batch mean gradient, and there is still one optimizer step per loader batch. None: one pass per batch."""
    out_dir = Path(out_dir)
    amp = lambda: torch.autocast(device.type, dtype=amp_dtype) if amp_dtype else contextlib.nullcontext()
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
        if on_record is not None:
            on_record(model, step)  # opt-in observer, e.g. track_inside.InsideTracker; must not change the model

    record(0)
    step = 0
    for _ in range(epochs):
        for inputs, targets in train_loader:
            step += 1
            model.train()  # dropout on
            if micro_batch is None:
                with amp():
                    loss, n = summed_loss(model, inputs, targets, device)
                loss = loss.float() / n
                if not torch.isfinite(loss):
                    raise RuntimeError(f"loss is {loss.item()} at step {step}")
                optimizer.zero_grad()
                loss.backward()
            else:
                n_total = (targets != IGNORE_INDEX).sum().item()  # counted targets of the whole batch
                loss = torch.zeros((), device=device)
                optimizer.zero_grad()
                for start in range(0, len(inputs), micro_batch):
                    chunk = trim_padding(inputs[start:start + micro_batch], targets[start:start + micro_batch])
                    if chunk is None:  # all padding: no loss, no gradient
                        continue
                    with amp():
                        part, _ = summed_loss(model, *chunk, device)
                    part = part.float() / n_total
                    part.backward()
                    loss = loss + part.detach()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"loss is {loss.item()} at step {step}")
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--out")
    parser.add_argument("--micro-batch", type=int, help="rows per chunk for gradient accumulation (default: whole batch)")
    parser.add_argument("--bf16", action="store_true", help="train forward in bfloat16 autocast; evaluation stays fp32")
    args = parser.parse_args()
    quick, track = args.quick, args.track
    lr = args.lr or (1e-3 if quick else 5e-5)
    eval_every = args.eval_every or (5 if quick else 20)
    out_dir = HERE / "runs" / (args.out or ("quick" if quick else "gpt2"))
    print(f"settings: quick={quick} track={track} bf16={args.bf16} micro_batch={args.micro_batch} epochs={args.epochs} lr={lr} eval_every={eval_every} out={out_dir}")
    torch.manual_seed(123)
    train_loader, val_loader, test_entries = make_loaders(quick)
    model, device = load_model(quick)

    tracker = None
    if track:
        from track_inside import make_tracker  # type: ignore
        tracker = make_tracker(quick, out_dir, device)

    history = train(model, train_loader, val_loader, device, epochs=args.epochs, lr=lr, eval_every=eval_every,
                    out_dir=out_dir, sample_entries=load_splits()[1][:2], on_record=tracker,
                    amp_dtype=torch.bfloat16 if args.bf16 else None, micro_batch=args.micro_batch)
    plot_history(history, out_dir / "loss.png")

    best = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(best["model"])
    print(f"\n=== test examples, using the best model (step {best['step']}, val loss {best['val_loss']:.3f})")
    print_samples(model, test_entries[:3], device)
