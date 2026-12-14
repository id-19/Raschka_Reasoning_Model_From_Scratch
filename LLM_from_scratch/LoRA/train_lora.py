import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for folder in ("GPT2", "Extras", "Instruct"):
    sys.path.insert(0, str(HERE.parent / folder))

from lora import LoRALayer, LinearWithLoRA, replace_linear_with_lora
from gpt2_model import GPTModel, GPT_CONFIG_124M  # type: ignore  # noqa: E402
from instruct_setup import make_loaders, load_model  # type: ignore  # noqa: E402
from train_extras_v2 import train_v2, plot_lrs  # type: ignore  # noqa: E402
from train_instruct import plot_history  # type: ignore  # noqa: E402

device = torch.device("mps" if torch.mps.is_available() else "cpu")

def main(quick=False):
    train_loader, val_loader, _ = make_loaders(quick=quick)
    model, device = load_model(quick=quick)
    model.requires_grad_(False)
    replace_linear_with_lora(model, rank=8, alpha=16)
    total_params = sum(i.numel() for i in model.parameters())
    trainable_params = sum(i.numel() for i in model.parameters() if i.requires_grad)
    print(f"total params: {total_params}, trainable_params:{trainable_params}. % trainable = {100 * trainable_params / total_params}")
    history, lrs = train_v2(model, train_loader, val_loader, device, epochs=2, peak_lr=1e-4, eval_every=10)
    plot_lrs(lrs, HERE / "lora_lr_schedule.png")
    plot_history(history, HERE / "lora_loss.png")

if __name__ == "__main__":
    main(quick=True)
    print("FULL RUN:")
    main(quick=False)
