"""Test ppl_filter on a tiny random model (CPU, no checkpoint). Run from Phase_B: uv run --no-sync python data_check/test_ppl_filter.py"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
import ppl_filter
from model import ModelConfig, ModelConstructor


def test_tiny_model():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=128, context_length=64, layout="G", num_blocks=2, embed_dim=32, qkv_dim=32, n_heads=2, n_heads_kv=1, d_ff=64)
    model = ModelConstructor(cfg).eval()
    score = ppl_filter.model_scorer(model, lambda t: [ord(c) % 128 for c in t])
    stories = [f"story number {i} " * (i + 2) for i in range(20)] + ["x"]
    losses = ppl_filter.story_losses(stories, score)
    assert losses[-1] != losses[-1]  # one-character story: nan, never flagged
    assert all(0 < x < 20 for x in losses[:-1])
    bad = ppl_filter.flag_worst(losses, 0.2)
    assert len(bad) == 4 and 20 not in bad
    assert set(bad) == set(sorted(range(20), key=lambda i: -losses[i])[:4])
    assert ppl_filter.flag_above(losses, max(losses[:-1]) + 1) == []


if __name__ == "__main__":
    test_tiny_model()
    print("ok test_tiny_model")
