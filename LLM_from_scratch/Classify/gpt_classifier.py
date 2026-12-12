"""Chapter 6 classification model.

The body is your item-3 GPTModel. Two lines are still the pretrained language model.
You change the out_head line in __init__ and the return line in forward.

You write the weight load that skips this head, the SMS batches, and the training loop.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "GPT2"))
from gpt2_model import Config, GPT_CONFIG_124M, GPTModel  # type: ignore  # noqa: E402


CLASSIFIER_CONFIG = Config({
    **GPT_CONFIG_124M,
    "qkv_bias": True,   # OpenAI GPT-2 Q/K/V projections have bias
    "num_classes": 2,   # ham, spam
})


class GPTClassifier(GPTModel):
    def __init__(self, cfg):
        super().__init__(cfg)
        # You change this line.
        self.out_head = nn.Linear(cfg.emb_dim, cfg.num_classes, bias=False)

    def forward(self, in_idx):  # (B, T) token ids
        positions = torch.arange(in_idx.shape[-1], device=in_idx.device)
        emb = self.tok_emb(in_idx) + self.pos_emb(positions)
        emb = self.dropout(emb)
        x = self.blocks(emb)
        return self.out_head(self.fnorm(x))
