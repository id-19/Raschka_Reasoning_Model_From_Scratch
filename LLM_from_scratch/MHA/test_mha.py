"""Item 2 checks for MultiHeadAttention (AI-written test file).

Run:  uv run python LLM_from_scratch/MHA/test_mha.py            (tests mha_manual.py)
      uv run python LLM_from_scratch/MHA/test_mha.py mha_cold   (tests mha_cold.py)
"""
import importlib
import sys

import torch
import torch.nn.functional as F

MultiHeadAttention = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "mha_manual").MultiHeadAttention

# Attribute names of your projections; the oracle test reuses your weights.
QKV_NAMES = ("W_q", "W_k", "W_v")
OUT_NAME = "W_o"

D_IN, D_OUT, CL, H = 12, 24, 8, 3  # d_in != d_out on purpose
results = []


def check(name, fn):
    try:
        ok, detail = fn()
    except Exception as e:  # a crash counts as a failure
        ok, detail = False, f"{type(e).__name__}: {str(e)[:120]}"
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def make(dropout=0.0, **kw):
    torch.manual_seed(0)
    return MultiHeadAttention(D_IN, D_OUT, CL, dropout, H, **kw)


# 1. Shapes, at full length and shorter
def shapes():
    m = make().eval()
    got = {T: tuple(m(torch.randn(2, T, D_IN)).shape) for T in (CL, 5, 1)}
    want = {T: (2, T, D_OUT) for T in got}
    return got == want, f"got {got}"


# 2. The head-divisibility assert is on d_out
def divisibility():
    MultiHeadAttention(10, 12, CL, 0.0, 3)  # valid: 12 % 3 == 0, d_in doesn't matter
    try:
        MultiHeadAttention(12, 10, CL, 0.0, 3)  # invalid: 10 % 3 != 0
    except AssertionError:
        return True, ""
    except Exception as e:
        return False, f"raised {type(e).__name__}, not AssertionError, for d_out=10, H=3"
    return False, "no error for d_out=10, H=3"


# 3. Attention-weight rows sum to 1 (captures the softmax output)
def row_sums():
    m, captured = make().eval(), []
    real = F.softmax

    def spy(*a, **kw):
        out = real(*a, **kw)
        captured.append(out)
        return out

    F.softmax = spy
    try:
        m(torch.randn(2, 6, D_IN))
    finally:
        F.softmax = real
    if not captured:
        return False, "couldn't capture weights: softmax not called via torch.nn.functional.softmax"
    w = captured[-1]
    return torch.allclose(w.sum(-1), torch.ones(())), f"weights shape {tuple(w.shape)}"


# 4. Causality: changing positions >= k leaves outputs < k unchanged
def causality():
    m = make().eval()
    x = torch.randn(2, CL, D_IN)
    worst = 0.0
    for k in range(1, CL):
        x2 = x.clone()
        x2[:, k:] = torch.randn(2, CL - k, D_IN)
        worst = max(worst, (m(x)[:, :k] - m(x2)[:, :k]).abs().max().item())
    return worst < 1e-6, f"max diff at earlier positions {worst:.2e}"


# 5. Matches a reference built from your own weights + PyTorch's attention
def oracle():
    m = make().eval()
    x = torch.randn(2, 7, D_IN)
    B, T, _ = x.shape
    q, k, v = (getattr(m, n)(x).view(B, T, H, D_OUT // H).transpose(1, 2) for n in QKV_NAMES)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    ref = getattr(m, OUT_NAME)(ref.transpose(1, 2).reshape(B, T, D_OUT))
    diff = (m(x) - ref).abs().max().item()
    return diff < 1e-5, f"max abs diff {diff:.2e}"


# 6. Train mode: runs, and dropout makes two passes differ; eval is deterministic
def train_eval():
    m = make(dropout=0.5)
    x = torch.randn(2, CL, D_IN)
    m.train()
    differs = not torch.allclose(m(x), m(x))
    m.eval()
    same = torch.allclose(m(x), m(x))
    return differs and same, f"train passes differ: {differs}, eval passes equal: {same}"


# 7. qkv_bias is honoured
def bias():
    off = all(getattr(make(qkv_bias=False), n).bias is None for n in QKV_NAMES)
    on = all(getattr(make(qkv_bias=True), n).bias is not None for n in QKV_NAMES)
    return off and on, f"False -> no bias: {off}, True -> bias: {on}"


# 8. Causal mask is a registered buffer (moves with .to(device), saved in state_dict)
def buffer():
    bufs = {n: tuple(b.shape) for n, b in make().named_buffers()}
    return any(s == (CL, CL) for s in bufs.values()), f"buffers: {bufs or 'none'}"


check("output shape for T = 8, 5, 1", shapes)
check("asserts d_out % num_heads == 0", divisibility)
check("attention rows sum to 1", row_sums)
check("causality", causality)
check("matches reference attention", oracle)
check("train mode runs, dropout active; eval deterministic", train_eval)
check("qkv_bias honoured", bias)
check("causal mask is a (context_length, context_length) buffer", buffer)

print(f"\n{sum(results)}/{len(results)} passed")
