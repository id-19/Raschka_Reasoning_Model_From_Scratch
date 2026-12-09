"""Grouped-query attention checks (AI-written test file).

Run from the repo root:  uv run python LLM_from_scratch/MHA/test_gqa.py
"""
import importlib
import sys

import torch
import torch.nn.functional as F

GroupedQueryAttention = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "mha_gqa").GroupedQueryAttention

B, D_IN, CL, H, KV, HD = 2, 11, 13, 6, 2, 5  # 2 K/V heads, each shared by 3 query heads
D_OUT = H * HD
results = []


def check(name, fn):
    try:
        with torch.no_grad():
            ok, detail = fn()
    except Exception as e:  # a crash counts as a failure
        ok, detail = False, f"{type(e).__name__}: {str(e)[:120]}"
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def make(kv=KV):
    torch.manual_seed(0)
    return GroupedQueryAttention(D_IN, D_OUT, CL, 0.0, H, kv).eval(), torch.randn(B, CL, D_IN)


def reference(m, x, kv):
    """Runs each query head on its own, against the K/V head its group uses."""
    T = x.shape[1]
    q = m.W_q(x).view(B, T, H, HD)
    k, v = (w(x).view(B, T, kv, HD) for w in (m.W_k, m.W_v))
    heads = []
    for h in range(H):
        g = h // (H // kv)  # neighbouring query heads share a K/V head
        heads.append(F.scaled_dot_product_attention(q[:, :, h], k[:, :, g], v[:, :, g], is_causal=True))
    return m.W_o(torch.cat(heads, dim=-1))


def in_chunks(m, x, sizes):
    return torch.cat([m(c, use_cache=True) for c in x.split(sizes, dim=1)], dim=1)


def compare(got, want):
    if got.shape != want.shape:
        return False, f"shape {tuple(got.shape)}, expected {tuple(want.shape)}"
    diff = (got - want).abs().max().item()
    return diff < 1e-5, f"max abs diff {diff:.2e}"


# 1. Projection sizes
def sizes():
    m, _ = make()
    got = [w.out_features for w in (m.W_q, m.W_k, m.W_v)]
    return got == [H * HD, KV * HD, KV * HD], f"W_q, W_k, W_v outputs = {got}"


# 2-4. Uncached output, from plain multi-head (kv = H) to one shared K/V head (kv = 1)
def uncached(kv):
    def run():
        m, x = make(kv)
        return compare(m(x), reference(m, x, kv))
    return run


# 5-6. Cached output matches the uncached reference
def cached(*chunks):
    def run():
        m, x = make()
        return compare(in_chunks(m, x, list(chunks)), reference(m, x, KV))
    return run


# 7. The memory saving is real
def cache_shape():
    m, x = make()
    in_chunks(m, x[:, :7], [5, 1, 1])
    got = [None if c is None else tuple(c.shape) for c in (m.cache_k, m.cache_v)]
    want = (B, KV, 7, HD)
    return got == [want, want], f"k, v = {got}, expected {want}"


# 8. After reset_cache, a new sequence sees nothing of the old one
def reset():
    m, x = make()
    in_chunks(m, x[:, :7], [5, 2])
    m.reset_cache()
    y = torch.randn(B, 6, D_IN)
    return compare(in_chunks(m, y, [4, 1, 1]), reference(m, y, KV))


check("projection sizes", sizes)
check(f"{H} K/V heads = plain multi-head", uncached(H))
check(f"{KV} K/V heads", uncached(KV))
check("1 K/V head", uncached(1))
check("cached, one token at a time", cached(*[1] * CL))
check("cached, chunks of 3, 7, 1, 2", cached(3, 7, 1, 2))
check("cache size after 7 tokens", cache_shape)
check("reset_cache starts clean", reset)

print(f"\n{sum(results)}/{len(results)} passed")
