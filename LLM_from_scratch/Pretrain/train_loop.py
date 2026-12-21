"""Item 4, part 2: training + evaluation loop (ch5, Core, Bug hunt). AI-written.

This file runs, and the loss goes down. It also has planted bugs, mostly silent ones.
You aren't told how many.

Rules (from book_phase/llm_book_test_out.md):
1. Read it first. Write down every suspected bug (line number and why) before running anything.
2. Then run and debug. Note which bugs you found only by running.

Uses your calc_loss_batch and generate from pretrain.py.

Data: the-verdict.txt in this folder (any short public-domain text works).
Run from the repo root:  uv run python LLM_from_scratch/Pretrain/train_loop.py

Done when (this part):
- Every planted bug is found.
- The model overfits the text, and you can explain the train/val gap.
- You report the validation perplexity.
"""
import gc
import math
from pathlib import Path

import matplotlib.pyplot as plt
import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset

from pretrain import GPT_CONFIG_124M, GPTModel, calc_loss_batch, generate, text_to_token_ids, token_ids_to_text  # type: ignore

HERE = Path(__file__).resolve().parent
TEXT_PATH = HERE / "the-verdict.txt"
CKPT_PATH = HERE / "checkpoint.pt"

# Seems okay
class SlidingWindows(Dataset):
    """Rows of max_length + 1 consecutive token ids; calc_loss_batch does the shift."""

    def __init__(self, ids, max_length, stride):
        self.rows = [torch.tensor(ids[i:i + max_length + 1]) for i in range(0, len(ids) - max_length, stride)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]

# seems okay now
def make_loaders(text, tokenizer, context_length, batch_size, train_ratio=0.8):
    ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"}) # BUG?: I think start of sequence also should also be included here as special no?
    split = int(train_ratio * len(ids))
    train_ids = ids[:split]
    val_ids = ids[split:]

    train_ds = SlidingWindows(train_ids, context_length, stride=context_length)
    val_ds = SlidingWindows(val_ids, context_length, stride=context_length)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    return train_loader, val_loader

# seems okay
def calc_loss_loader(data_loader, model, device, num_batches=None):
    if len(data_loader) == 0:
        return float("nan")
    total = 0.0
    for i, batch in enumerate(data_loader):
        if num_batches is not None and i >= num_batches:
            break
        total += calc_loss_batch(batch, model, device).item() # BUG? This already returns a scalar
    return total / min(len(data_loader), num_batches if num_batches else 1e6)

# okay
def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss

# okay
def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    idx = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        out = generate(model, idx, max_new_tokens=256, context_size=context_size)
    print("  sample:", token_ids_to_text(out, tokenizer).replace("\n", " "))
    model.train()


def train_model(model, train_loader, val_loader, optimizer, device, num_epochs,
                eval_freq, eval_iter, start_context, tokenizer):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    model.train()
    for epoch in range(num_epochs):
        for batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(batch, model, device)
            loss.backward()
            optimizer.step()
            tokens_seen += batch[:, :-1].numel()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"ep {epoch + 1} (step {global_step:04d}): train {train_loss:.3f}, val {val_loss:.3f}")

        generate_and_print_sample(model, tokenizer, device, start_context)
    return train_losses, val_losses, track_tokens_seen


def plot_losses(tokens_seen, train_losses, val_losses, path):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(tokens_seen, train_losses, label="train")
    ax.plot(tokens_seen, val_losses, linestyle="--", label="val")
    ax.set_xlabel("tokens seen")
    ax.set_ylabel("loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    print(f"loss plot saved to {path}")


def main():
    torch.manual_seed(123)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    cfg = type(GPT_CONFIG_124M)({**GPT_CONFIG_124M, "context_length": 128, "drop_rate": 0.1})
    tokenizer = tiktoken.get_encoding("gpt2")

    text = TEXT_PATH.read_text(encoding="utf-8")
    train_loader, val_loader = make_loaders(text, tokenizer, cfg.context_length, batch_size=2)
    print(f"{len(train_loader)} train batches, {len(val_loader)} val batches")

    model = GPTModel(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.1)

    train_losses, val_losses, tokens_seen = train_model(
        model, train_loader, val_loader, optimizer, device, num_epochs=50,
        eval_freq=10, eval_iter=10, start_context="I HAD", tokenizer=tokenizer,
    )
    plot_losses(tokens_seen, train_losses, val_losses, HERE / "loss.png")
    print(f"val perplexity: {math.exp(val_losses[-1]):.1f}")

    # checkpoint: save, reload into a fresh model, check it matches, then resume for one epoch
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, CKPT_PATH)
    ckpt = torch.load(CKPT_PATH, map_location=device)
    model2 = GPTModel(cfg).to(device)
    model2.load_state_dict(ckpt["model"])
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=4e-4, weight_decay=0.1)
    optimizer2.load_state_dict(ckpt["optimizer"])

    _, val_orig = evaluate_model(model, train_loader, val_loader, device, eval_iter=5)
    _, val_reloaded = evaluate_model(model2, train_loader, val_loader, device, eval_iter=5)
    print(f"reload check: val {val_orig:.4f} (original) vs {val_reloaded:.4f} (reloaded)")

    # The reload check needed both models. The extra epoch only needs model2.
    del model, optimizer, ckpt
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

    print("resuming from the checkpoint for one more epoch:")
    train_model(model2, train_loader, val_loader, optimizer2, device, num_epochs=1,
                eval_freq=5, eval_iter=5, start_context="Every effort moves you", tokenizer=tokenizer)


if __name__ == "__main__":
    main()
