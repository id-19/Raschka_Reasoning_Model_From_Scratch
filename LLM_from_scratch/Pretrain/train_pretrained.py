"""Continue training pretrained GPT-2 on The Verdict.

Loads OpenAI gpt2 into the item-3 GPTModel, ties out_head to tok_emb, then
trains on Pretrain/the-verdict.txt. The position table stays length 1024 so
the pretrained wpe fits. Each training row is a 256-token window.

The learning rate is 5e-5. The from-scratch run used 5e-4, which takes steps
large enough to wipe a pretrained model on a few thousand tokens.

Run from the repo root:
  uv run python LLM_from_scratch/Pretrain/train_pretrained.py
"""
import gc
import math
import sys
from pathlib import Path

import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "GPT2"))

from gpt2_model import GPT_CONFIG_124M, GPTModel, Config  # type: ignore  # noqa: E402
from load_weights import load_weights  # type: ignore  # noqa: E402
from pretrain import calc_loss_batch, generate, text_to_token_ids, token_ids_to_text  # type: ignore  # noqa: E402
from transformers import GPT2LMHeadModel

TEXT_PATH = HERE / "the-verdict.txt"
PLOT_PATH = HERE / "pretrained_loss.png"
WINDOW = 256
BATCH_SIZE = 2
LR = 5e-5
EPOCHS = 5
EVAL_EVERY = 5


class SlidingWindows(Dataset):
    """Rows of max_length + 1 token ids. calc_loss_batch shifts them."""

    def __init__(self, ids, max_length, stride):
        self.rows = [
            torch.tensor(ids[i:i + max_length + 1])
            for i in range(0, len(ids) - max_length, stride)
        ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def make_loaders(text, tokenizer, max_length, batch_size, train_ratio=0.8):
    ids = tokenizer.encode(text)
    split = int(train_ratio * len(ids))
    train_ids, val_ids = ids[:split], ids[split:]
    train_ds = SlidingWindows(train_ids, max_length, stride=max_length)
    val_ds = SlidingWindows(val_ids, max_length, stride=max_length)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    return train_loader, val_loader


def mean_loss(loader, model, device):
    if len(loader) == 0:
        return float("nan")
    total = 0.0
    for batch in loader:
        total += calc_loss_batch(batch, model, device).item()
    return total / len(loader)


def evaluate(model, train_loader, val_loader, device):
    model.eval()
    with torch.no_grad():
        train_loss = mean_loss(train_loader, model, device)
        val_loss = mean_loss(val_loader, model, device)
    model.train()
    return train_loss, val_loss


def sample(model, tokenizer, device, prompt):
    model.eval()
    idx = text_to_token_ids(prompt, tokenizer).to(device)
    with torch.no_grad():
        out = generate(
            model, idx, max_new_tokens=40,
            context_size=model.pos_emb.weight.shape[0],
            temperature=0.0,
        )
    text = token_ids_to_text(out, tokenizer).replace("\n", " ")
    model.train()
    return text


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    torch.manual_seed(123)
    device = pick_device()
    tokenizer = tiktoken.get_encoding("gpt2")
    text = TEXT_PATH.read_text(encoding="utf-8")
    train_loader, val_loader = make_loaders(text, tokenizer, WINDOW, BATCH_SIZE)
    print(f"device {device}  train batches {len(train_loader)}  val batches {len(val_loader)}")

    cfg = Config({**GPT_CONFIG_124M, "qkv_bias": True})
    model = GPTModel(cfg)
    hf = GPT2LMHeadModel.from_pretrained("gpt2")
    load_weights(model, hf)
    # Same values are already in both. Sharing the parameter is the GPT-2 tie.
    model.out_head.weight = model.tok_emb.weight
    del hf
    gc.collect()
    model.to(device)

    # parameters() yields the tied weight twice. AdamW would step it twice.
    params = list({id(p): p for p in model.parameters()}.values())
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.1)

    train_loss, val_loss = evaluate(model, train_loader, val_loader, device)
    print(f"before training: train {train_loss:.3f}  val {val_loss:.3f}  perplexity {math.exp(val_loss):.1f}")
    print("  sample:", sample(model, tokenizer, device, "I HAD always thought"))

    history = []
    tokens_seen = 0
    step = 0
    model.train()
    for epoch in range(EPOCHS):
        for batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(batch, model, device)
            loss.backward()
            optimizer.step()
            tokens_seen += batch[:, :-1].numel()
            step += 1
            if step % EVAL_EVERY == 0:
                train_loss, val_loss = evaluate(model, train_loader, val_loader, device)
                history.append((tokens_seen, train_loss, val_loss))
                print(
                    f"ep {epoch + 1} step {step:03d}: "
                    f"train {train_loss:.3f}  val {val_loss:.3f}  "
                    f"perplexity {math.exp(val_loss):.1f}"
                )
        print("  sample:", sample(model, tokenizer, device, "I HAD always thought"))

    if history:
        save_plot(history, PLOT_PATH)
    train_loss, val_loss = evaluate(model, train_loader, val_loader, device)
    print(f"after training: train {train_loss:.3f}  val {val_loss:.3f}  perplexity {math.exp(val_loss):.1f}")


def save_plot(history, path):
    import matplotlib.pyplot as plt

    tokens, train_losses, val_losses = zip(*history)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(tokens, train_losses, label="train")
    ax.plot(tokens, val_losses, linestyle="--", label="val")
    ax.set_xlabel("tokens seen")
    ax.set_ylabel("loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    print(f"loss plot saved to {path}")


if __name__ == "__main__":
    main()
