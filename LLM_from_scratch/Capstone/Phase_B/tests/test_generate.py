"""Checks for generate.py. Run: uv run --no-sync python -m tests.test_generate"""

import torch

from generate import generate
from model import ModelConfig, ModelConstructor

torch.manual_seed(0)
CONFIG = ModelConfig(vocab_size=50, context_length=16, layout="G", num_blocks=2, embed_dim=32, qkv_dim=32, n_heads=4, n_heads_kv=2, d_ff=48)
MODEL = ModelConstructor(CONFIG).eval()
with torch.no_grad():  # larger weights so the logits are not all nearly equal
    for _p in MODEL.parameters():
        if _p.dim() > 1:
            _p.mul_(10)
PROMPT = [5, 9, 3]


def greedy_by_hand(prompt, n):
    seq = list(prompt)
    for _ in range(n):
        with torch.no_grad():
            logits = MODEL(torch.tensor([seq[-CONFIG.context_length :]]))[0, -1]
        seq.append(int(logits.argmax()))
    return seq[len(prompt) :]


def temperature_zero_is_greedy_and_deterministic():
    a = generate(MODEL, PROMPT, 10, temperature=0, end_id=-1)
    b = generate(MODEL, PROMPT, 10, temperature=0, end_id=-1)
    assert a == b == greedy_by_hand(PROMPT, 10)


def top_k_one_matches_greedy():
    ids = generate(MODEL, PROMPT, 10, temperature=1.0, top_k=1, end_id=-1, generator=torch.Generator().manual_seed(1))
    assert ids == generate(MODEL, PROMPT, 10, temperature=0, end_id=-1)


def long_prompt_is_cropped_and_length_is_max_new():
    long_prompt = [i % 50 for i in range(40)]
    ids = generate(MODEL, long_prompt, 7, temperature=0, end_id=-1)
    assert len(ids) == 7


def stops_at_end_id_and_excludes_it():
    original = MODEL.forward
    calls = []

    def forward(x):
        out = original(x)
        calls.append(1)
        if len(calls) == 3:  # the third new token
            out = out.clone()
            out[:, -1, 0] = 1e4
        return out

    MODEL.forward = forward
    try:
        ids = generate(MODEL, PROMPT, 10, temperature=0, end_id=0)
    finally:
        del MODEL.forward
    assert len(ids) == 2 and 0 not in ids


def same_seed_same_sample_and_mode_restored():
    run = lambda seed: generate(MODEL, PROMPT, 12, temperature=1.0, top_k=10, end_id=-1, generator=torch.Generator().manual_seed(seed))
    assert run(3) == run(3)
    assert run(3) != run(4)
    MODEL.train()
    generate(MODEL, PROMPT, 2, end_id=-1)
    assert MODEL.training
    MODEL.eval()
    generate(MODEL, PROMPT, 2, end_id=-1)
    assert not MODEL.training


CHECKS = [
    temperature_zero_is_greedy_and_deterministic,
    top_k_one_matches_greedy,
    long_prompt_is_cropped_and_length_is_max_new,
    stops_at_end_id_and_excludes_it,
    same_seed_same_sample_and_mode_restored,
]

if __name__ == "__main__":
    passed = 0
    for check in CHECKS:
        try:
            check()
        except Exception as e:
            print(f"FAIL  {check.__name__}: {type(e).__name__} {e}")
        else:
            passed += 1
            print(f"ok    {check.__name__}")
    print(f"{passed}/{len(CHECKS)} passed")
