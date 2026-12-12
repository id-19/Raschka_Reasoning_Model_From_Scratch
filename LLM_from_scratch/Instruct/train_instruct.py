"""Item 7: instruction fine-tuning run. You design and write this file.

Write your spec in training_spec.md first, then the code here.

Debug on the tiny model (CPU, light):
  uv run python LLM_from_scratch/Instruct/train_instruct.py --quick
The real run (GPT-2 124M, loads the GPU):
  uv run python LLM_from_scratch/Instruct/train_instruct.py
"""
import sys

from instruct_setup import load_model, make_loaders, print_samples  # type: ignore


# Your training loop goes here.


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    train_loader, val_loader, test_entries = make_loaders(quick)
    model, device = load_model(quick)
    # Call your training loop here.
    print_samples(model, test_entries[:3], device)
