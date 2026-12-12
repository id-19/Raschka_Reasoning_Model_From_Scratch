"""Item 7: instruction fine-tuning run.

Claude wrote this basic version and left things out on purpose. You build it up, in steps,
until it meets training_spec.md.

Debug on the tiny model (CPU, light):
  uv run python LLM_from_scratch/Instruct/train_instruct.py --quick
The real run (GPT-2 124M, loads the GPU). Not yet, this version isn't ready for it:
  uv run python LLM_from_scratch/Instruct/train_instruct.py
"""
import sys

import torch
import torch.nn.functional as F

from instruct_setup import load_model, make_loaders, print_samples  # type: ignore


def batch_loss(model, inputs, targets):
    logits = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


def evaluate(model, loader):
    total = 0.0
    for inputs, targets in loader:
        total += batch_loss(model, inputs, targets).item()
    return total / len(loader)


def train(model, train_loader, val_loader, epochs, lr, eval_every):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    step = 0
    for epoch in range(epochs):
        for inputs, targets in train_loader:
            loss = batch_loss(model, inputs, targets)
            loss.backward()
            optimizer.step()
            step += 1
            if step % eval_every == 0:
                val_loss = evaluate(model, val_loader)
                print(f"epoch {epoch + 1}, step {step}: train loss {loss.item():.3f}, val loss {val_loss:.3f}")


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    train_loader, val_loader, test_entries = make_loaders(quick)
    model, device = load_model(quick)
    if quick:
        train(model, train_loader, val_loader, epochs=2, lr=1e-3, eval_every=5)
    else:
        train(model, train_loader, val_loader, epochs=2, lr=5e-5, eval_every=20)
    print_samples(model, test_entries[:3], device)
