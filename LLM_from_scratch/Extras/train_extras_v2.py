"""Bug hunt (item 8, redo): this loop has 6 planted bugs. Find them by reading, before running. List them, then fix
them and plot the schedule.

SPEC (every bug is a deviation from this):
- Optimizer: AdamW with two parameter groups. Weight decay (weight_decay) applies to the 2-D weight matrices of the
  linear layers only (attention projections and feed-forward layers). No decay on biases, LayerNorm parameters or
  the embeddings (position and token; the output head shares the token matrix and counts as an embedding).
- Gradient accumulation: every loader batch is split into micro-batches of `micro_batch` rows. The gradient
  accumulated over them must equal the gradient of the whole batch's loss, the mean over the batch's counted
  targets. There is exactly one optimizer step per loader batch.
- Schedule: it counts optimizer steps. Linear warmup from initial_lr to peak_lr over the first warmup_frac of the
  optimizer steps (int(warmup_frac * total), at least 1; peak_lr is reached on the last warmup step), then a
  half-cosine decay down to min_lr, reached on the last optimizer step. The learning rate the optimizer really uses
  is the one appended to `lrs`, one entry per optimizer step.
- Clipping: once per optimizer step, on the true (unscaled) gradient of the whole batch, to a global norm of
  max_norm. It is applied at every step, and leaves a gradient already within max_norm unchanged.
- fp16=True: the training forward runs under torch.autocast with float16, with a torch.amp.GradScaler (device type
  taken from `device`). fp16=False: plain fp32; the GradScaler is created with enabled=fp16, so the same code path
  runs either way.
- Dropout is active in every training micro-batch. Evaluation (train_sample and val_loader, every eval_every
  optimizer steps and at step 0 and the last step) runs with dropout off and without gradients.
- Returns (history, lrs).

Tiny check on the CPU (also writes lr_schedule_v2.png next to this file):
  uv run python LLM_from_scratch/Extras/train_extras_v2.py
"""
import math
import sys
import time
from itertools import islice
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Instruct"))

from instruct_setup import load_model, make_loaders  # type: ignore  # noqa: E402
from train_instruct import summed_loss  # type: ignore  # noqa: E402


def train_v2(model, train_loader, val_loader, device, epochs, peak_lr, eval_every,
             initial_lr=3e-5, min_lr=1e-6, warmup_frac=0.1, max_norm=1.0, micro_batch=2,
             weight_decay=0.1, fp16=False, eval_batches=7):
    """See the module docstring for the spec."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        # BUG 1: Wasn't appending the right set of params for weight decay before, fixed now - as per GPT2model.py
        if ("FFN" in name and "weight" in name) or ("attn" in name and "weight" in name):
          decay.append(param)
        else:
          no_decay.append(param)
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=initial_lr)
    scaler = torch.amp.GradScaler(device.type, enabled=fp16)

    train_sample = list(islice(train_loader, eval_batches))
    total_steps = epochs * len(train_loader)
    warmup_steps = max(1, int(warmup_frac * total_steps))

    def lr_at(step):
        if step <= warmup_steps:
            return initial_lr + (peak_lr - initial_lr) * step / warmup_steps
        progress = min((step - warmup_steps) / max(1, total_steps - warmup_steps), 1.0)
        return min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))

    def average_loss(loader):
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for inputs, targets in loader:
                loss, n = summed_loss(model, inputs, targets, device)
                total += loss.item()
                count += n
        model.train() # BUG 2: model.train() was missing here, fixed now
        return total / count

    history, lrs = [], []
    timing = {"seconds": 0.0, "tokens": 0, "steps": 0}

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    def record(step):
        row = {"step": step, "train_loss": average_loss(train_sample), "val_loss": average_loss(val_loader)}
        if timing["steps"] > 0 and timing["seconds"] > 0:
            row["ms_per_step"] = 1000 * timing["seconds"] / timing["steps"]
            row["tokens_per_s"] = timing["tokens"] / timing["seconds"]
        else:
            row["ms_per_step"] = None
            row["tokens_per_s"] = None
        timing.update(seconds=0.0, tokens=0, steps=0)
        history.append(row)
        line = f"step {step}/{total_steps}: train loss {row['train_loss']:.3f}, val loss {row['val_loss']:.3f}"
        if row["ms_per_step"] is not None:
            line += f", {row['ms_per_step']:.1f} ms/step, {row['tokens_per_s']:,.0f} tok/s"
        print(line)

    record(0)
    model.train()
    step = 0
    global_step = 0
    for _ in range(epochs):
        for inputs, targets in train_loader:
            step += 1
            sync()
            t0 = time.perf_counter()
            optimizer.zero_grad()
            batch_count = torch.count_nonzero(targets.masked_fill(targets == -100, 0))
            for chunk_inputs, chunk_targets in zip(inputs.split(micro_batch), targets.split(micro_batch)):
              global_step += 1
              with torch.autocast(device.type, dtype=torch.float16, enabled=fp16):
                  chunk_loss, chunk_count = summed_loss(model, chunk_inputs, chunk_targets, device)
                  l = scaler.scale(chunk_loss.float() / batch_count) # Need to divide by batch_count
              l.backward()
            
            
            # BUG 4: Clipping, per spec, is once per batch. It would distort grad if applied per mini batch
            scaler.unscale_(optimizer) # Needed to unscale gradients before clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            
            # BUG 3: Lrs were being updated by number of mini batches, should be updated by number of batches
            lr = lr_at(step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            lrs.append(lr)
            scaler.step(optimizer)
            scaler.update()
            sync()
            timing["seconds"] += time.perf_counter() - t0
            timing["tokens"] += inputs.numel()
            timing["steps"] += 1
            if step % eval_every == 0 or step == total_steps:
                record(step)
    return history, lrs


def plot_lrs(lrs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(lrs) + 1), lrs)
    ax.set(xlabel="optimizer step", ylabel="learning rate")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    torch.manual_seed(123)
    train_loader, val_loader, _ = make_loaders()
    model, device = load_model()
    history, lrs = train_v2(model, train_loader, val_loader, device, epochs=2, peak_lr=1e-4, eval_every=10)
    plot_lrs(lrs, HERE / "lr_schedule_v2.png")
    print(f"{len(lrs)} steps, first lr {lrs[0]:.2e}, max lr {max(lrs):.2e}, last lr {lrs[-1]:.2e}")
