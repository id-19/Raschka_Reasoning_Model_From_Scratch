"""RoPE checks (AI-written test file).

Run from the repo root:  uv run python LLM_from_scratch/MHA/test_rope.py
"""
import importlib
import sys
from unittest import mock

import torch
import torch.nn.functional as F

RoPEAttention = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "mha_rope").RoPEAttention

B, D_IN, CL, H, KV, HD = 2, 11, 13, 6, 2, 8  # 8 features per head = 4 rotating pairs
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


def make(base=10000.0):
    torch.manual_seed(0)
    return RoPEAttention(D_IN, D_OUT, CL, 0.0, H, KV, rope_base=base).eval(), torch.randn(B, CL, D_IN)


def rotate(x, base, layout):
    """Treats each feature pair as one complex number, so a rotation is one multiplication."""
    T = x.shape[-2]
    theta = base ** (-torch.arange(0, HD, 2).float() / HD)
    turn = torch.polar(torch.ones(T, HD // 2), torch.outer(torch.arange(T).float(), theta))
    if layout == "neighbours":  # pairs (0, 1), (2, 3), ...
        z = torch.complex(x[..., 0::2], x[..., 1::2]) * turn
        return torch.stack([z.real, z.imag], dim=-1).flatten(-2)
    z = torch.complex(x[..., : HD // 2], x[..., HD // 2 :]) * turn  # pairs (0, HD/2), (1, HD/2 + 1), ...
    return torch.cat([z.real, z.imag], dim=-1)


def reference(m, x, base, layout):
    T = x.shape[1]
    q = m.W_q(x).view(B, T, H, HD).transpose(1, 2)
    k, v = (w(x).view(B, T, KV, HD).transpose(1, 2) for w in (m.W_k, m.W_v))
    q, k = rotate(q, base, layout), rotate(k, base, layout)
    k, v = (t.repeat_interleave(H // KV, dim=1) for t in (k, v))
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return m.W_o(out.transpose(1, 2).reshape(B, T, D_OUT))


def compare(got, m, x, base=10000.0):
    """Both ways of pairing up the features are correct RoPE, so either may match."""
    if got.shape != (*x.shape[:2], D_OUT):
        return False, f"shape {tuple(got.shape)}, expected {(*x.shape[:2], D_OUT)}"
    diffs = {p: (got - reference(m, x, base, p)).abs().max().item() for p in ("neighbours", "halves")}
    best = min(diffs, key=diffs.get)
    return diffs[best] < 1e-5, f"max abs diff {diffs[best]:.2e}, closest pairing: {best}"


def in_chunks(m, x, sizes):
    return torch.cat([m(c, use_cache=True) for c in x.split(sizes, dim=1)], dim=1)


# 1. Nothing to learn
def no_new_params():
    m, _ = make()
    got = sorted(n for n, _ in m.named_parameters())
    want = ["W_k.weight", "W_o.bias", "W_o.weight", "W_q.weight", "W_v.weight"]
    return got == want, "" if got == want else f"parameters = {got}"


# 2. Scores depend on distance only. The same 5 tokens sit at positions 0-4 and 5-9.
def relative():
    m, x = make()
    x = torch.cat([x[:, :5], x[:, :5]], dim=1)
    seen, softmax = [], F.softmax

    def spy(scores, *args, **kwargs):
        seen.append(scores.clone())
        return softmax(scores, *args, **kwargs)

    with mock.patch.object(F, "softmax", spy):
        m(x)
    if not seen:
        return False, "F.softmax was never called"
    s, low = seen[0], torch.tril(torch.ones(5, 5)).bool()
    first, second, across = s[..., :5, :5][..., low], s[..., 5:, 5:][..., low], s[..., 5:, :5][..., low]
    same = (first - second).abs().max().item()
    moved = (first - across).abs().max().item()
    return same < 1e-5 and moved > 1e-2, f"same distance: diff {same:.2e}, want 0; 5 further apart: diff {moved:.2e}, want > 0"


# 3-4. Uncached output, with the usual base and a larger one
def uncached(base):
    def run():
        m, x = make(base)
        return compare(m(x), m, x, base)
    return run


# 5-6. Cached output matches the uncached reference
def cached(*chunks):
    def run():
        m, x = make()
        return compare(in_chunks(m, x, list(chunks)), m, x)
    return run


# 7. The cache still holds one entry per K/V head
def cache_shape():
    m, x = make()
    in_chunks(m, x[:, :7], [5, 1, 1])
    got = [None if c is None else tuple(c.shape) for c in (m.cache_k, m.cache_v)]
    want = (B, KV, 7, HD)
    return got == [want, want], f"k, v = {got}, expected {want}"


# 8. After reset_cache, positions start from 0 again
def reset():
    m, x = make()
    in_chunks(m, x[:, :7], [5, 2])
    m.reset_cache()
    y = torch.randn(B, 6, D_IN)
    return compare(in_chunks(m, y, [4, 1, 1]), m, y)


check("no new learned parameters", no_new_params)
check("scores depend on distance, not absolute position", relative)
check("uncached, base 10,000", uncached(10000.0))
check("uncached, base 1,000,000", uncached(1e6))
check("cached, one token at a time", cached(*[1] * CL))
check("cached, chunks of 3, 7, 1, 2", cached(3, 7, 1, 2))
check("cache size after 7 tokens", cache_shape)
check("reset_cache starts clean", reset)

print(f"\n{sum(results)}/{len(results)} passed")
