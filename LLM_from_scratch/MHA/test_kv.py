"""KV cache checks (AI-written test file).

Run from the repo root:  uv run python LLM_from_scratch/MHA/test_kv.py
"""
import importlib
import sys

import torch
import torch.nn.functional as F

MultiHeadAttention = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "mha_kv").MultiHeadAttention

B, D_IN, CL, H, HD = 2, 11, 13, 3, 5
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


def make():
    torch.manual_seed(0)
    return MultiHeadAttention(D_IN, D_OUT, CL, 0.0, H).eval(), torch.randn(B, CL, D_IN)


def reference(m, x):
    T = x.shape[1]
    q, k, v = (w(x).view(B, T, H, HD).transpose(1, 2) for w in (m.W_q, m.W_k, m.W_v))
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return m.W_o(out.transpose(1, 2).reshape(B, T, D_OUT))


def in_chunks(m, x, sizes):
    return torch.cat([m(c, use_cache=True) for c in x.split(sizes, dim=1)], dim=1)


def compare(got, want):
    if got.shape != want.shape:
        return False, f"shape {tuple(got.shape)}, expected {tuple(want.shape)}"
    diff = (got - want).abs().max().item()
    return diff < 1e-5, f"max abs diff {diff:.2e}"


# 1. The uncached path still works
def uncached():
    m, x = make()
    return compare(m(x), reference(m, x))


# 2-4. Feeding the sequence in pieces gives the same outputs as feeding it whole
def chunks(*sizes):
    def run():
        m, x = make()
        return compare(in_chunks(m, x, list(sizes)), reference(m, x))
    return run


# 5. The cache holds K and V for every token so far
def cache_shape():
    m, x = make()
    in_chunks(m, x[:, :7], [5, 1, 1])
    got = [None if c is None else tuple(c.shape) for c in (m.cache_k, m.cache_v)]
    want = (B, H, 7, HD)
    return got == [want, want], f"k, v = {got}, expected {want}"


# 6. After reset_cache, a new sequence sees nothing of the old one
def reset():
    m, x = make()
    in_chunks(m, x[:, :7], [5, 2])
    if m.cache_k is None:
        return False, "nothing was cached"
    m.reset_cache()
    y = torch.randn(B, 6, D_IN)
    return compare(in_chunks(m, y, [4, 1, 1]), reference(m, y))


# 7. An uncached call in the middle neither reads nor changes the cache
def isolation():
    m, x = make()
    first = m(x[:, :5], use_cache=True)
    if m.cache_k is None:
        return False, "nothing was cached"
    y = torch.randn(B, 4, D_IN)
    ok, detail = compare(m(y), reference(m, y))
    if not ok:
        return False, f"uncached call was affected: {detail}"
    rest = m(x[:, 5:], use_cache=True)
    return compare(torch.cat([first, rest], dim=1), reference(m, x))


# 8. Going past context_length is an error, not silent garbage
def overflow():
    m, x = make()
    in_chunks(m, x, [CL - 1, 1])
    try:
        m(torch.randn(B, 1, D_IN), use_cache=True)
    except Exception as e:
        return True, f"raised {type(e).__name__}"
    return False, f"token {CL + 1} was accepted with context_length={CL}"


check("uncached forward matches reference", uncached)
check("one token at a time", chunks(*[1] * CL))
check("prompt of 5, then one at a time", chunks(5, *[1] * (CL - 5)))
check("chunks of 3, 7, 1, 2", chunks(3, 7, 1, 2))
check("cache shape after 7 tokens", cache_shape)
check("reset_cache starts clean", reset)
check("uncached call leaves the cache alone", isolation)
check("past context_length raises", overflow)

print(f"\n{sum(results)}/{len(results)} passed")
