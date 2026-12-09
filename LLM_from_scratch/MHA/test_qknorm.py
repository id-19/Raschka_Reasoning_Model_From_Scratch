"""QK-norm checks (AI-written test file).

Run from the repo root:  uv run python LLM_from_scratch/MHA/test_qknorm.py
"""
import importlib
import sys

import torch
import torch.nn.functional as F

QKNormAttention = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "mha_qknorm").QKNormAttention

B, D_IN, CL, H, KV, HD = 2, 11, 13, 6, 2, 8
D_OUT = H * HD
EPS = 1e-6
BASE = 10000.0
results = []


def check(name, fn):
    try:
        with torch.no_grad():
            ok, detail = fn()
    except Exception as e:  # a crash counts as a failure
        ok, detail = False, f"{type(e).__name__}: {str(e)[:120]}"
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def make(random_gain=True):
    """random_gain: set the norm weights away from 1, so a missing or misplaced weight shows up."""
    torch.manual_seed(0)
    m = QKNormAttention(D_IN, D_OUT, CL, 0.0, H, KV, rope_base=BASE).eval()
    if random_gain:
        with torch.no_grad():
            m.q_norm.weight.copy_(torch.rand(HD) + 0.5)
            m.k_norm.weight.copy_(torch.rand(HD) + 0.5)
    return m, torch.randn(B, CL, D_IN)


def rms_norm(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rotate(x, layout):
    """Treats each feature pair as one complex number, so a rotation is one multiplication."""
    T = x.shape[-2]
    theta = BASE ** (-torch.arange(0, HD, 2).float() / HD)
    turn = torch.polar(torch.ones(T, HD // 2), torch.outer(torch.arange(T).float(), theta))
    if layout == "neighbours":  # pairs (0, 1), (2, 3), ...
        z = torch.complex(x[..., 0::2], x[..., 1::2]) * turn
        return torch.stack([z.real, z.imag], dim=-1).flatten(-2)
    z = torch.complex(x[..., : HD // 2], x[..., HD // 2 :]) * turn  # pairs (0, HD/2), (1, HD/2 + 1), ...
    return torch.cat([z.real, z.imag], dim=-1)


def reference(m, x, layout, order):
    T = x.shape[1]
    q = m.W_q(x).view(B, T, H, HD).transpose(1, 2)
    k, v = (w(x).view(B, T, KV, HD).transpose(1, 2) for w in (m.W_k, m.W_v))
    wq, wk = m.q_norm.weight, m.k_norm.weight
    if order == "norm, then RoPE":
        q, k = rotate(rms_norm(q, wq), layout), rotate(rms_norm(k, wk), layout)
    else:
        q, k = rms_norm(rotate(q, layout), wq), rms_norm(rotate(k, layout), wk)
    k, v = (t.repeat_interleave(H // KV, dim=1) for t in (k, v))
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return m.W_o(out.transpose(1, 2).reshape(B, T, D_OUT))


def compare(got, m, x):
    """Either RoPE pairing is fine. Only 'norm, then RoPE' passes; an exact match to the other order is reported."""
    if got.shape != (*x.shape[:2], D_OUT):
        return False, f"shape {tuple(got.shape)}, expected {(*x.shape[:2], D_OUT)}"
    diff = {o: min((got - reference(m, x, p, o)).abs().max().item() for p in ("neighbours", "halves"))
            for o in ("norm, then RoPE", "RoPE, then norm")}
    if diff["norm, then RoPE"] < 1e-5:
        return True, f"max abs diff {diff['norm, then RoPE']:.2e}"
    if diff["RoPE, then norm"] < 1e-5:
        return False, "matches exactly if the norm is applied AFTER RoPE instead of before"
    return False, f"max abs diff {diff['norm, then RoPE']:.2e}"


def in_chunks(m, x, sizes):
    return torch.cat([m(c, use_cache=True) for c in x.split(sizes, dim=1)], dim=1)


# 1. Exactly two new learned weights, one per norm, each of size head_dim, starting at 1
def params():
    m, _ = make(random_gain=False)
    got = {n: tuple(p.shape) for n, p in m.named_parameters()}
    want = {"W_q.weight": (D_OUT, D_IN), "W_k.weight": (D_OUT // 3, D_IN), "W_v.weight": (D_OUT // 3, D_IN),
            "W_o.weight": (D_OUT, D_OUT), "W_o.bias": (D_OUT,), "q_norm.weight": (HD,), "k_norm.weight": (HD,)}
    if got != want:
        return False, f"parameters = {got}"
    ones = all(torch.equal(m.get_parameter(n), torch.ones(HD)) for n in ("q_norm.weight", "k_norm.weight"))
    return ones, "" if ones else "q_norm.weight / k_norm.weight should start as all ones"


# 2. Making W_q and W_k 100x bigger changes nothing: the scores can no longer blow up
def scale_invariant():
    m, x = make()
    before = m(x)
    m.W_q.weight.mul_(100)
    m.W_k.weight.mul_(100)
    diff = (m(x) - before).abs().max().item()
    return diff < 1e-4, f"output changed by {diff:.2e}, want 0"


# 3. Each head is normalized on its own. Making only head 0's slice of W_q bigger changes nothing.
def per_head():
    m, x = make()
    before = m(x)
    m.W_q.weight[:HD].mul_(100)
    diff = (m(x) - before).abs().max().item()
    return diff < 1e-4, f"output changed by {diff:.2e}, want 0"


# 4. Full uncached output
def uncached():
    m, x = make()
    return compare(m(x), m, x)


# 5-6. Cached output matches the uncached reference
def cached(*chunks):
    def run():
        m, x = make()
        return compare(in_chunks(m, x, list(chunks)), m, x)
    return run


# 7. After reset_cache, positions start from 0 again
def reset():
    m, x = make()
    in_chunks(m, x[:, :7], [5, 2])
    m.reset_cache()
    y = torch.randn(B, 6, D_IN)
    return compare(in_chunks(m, y, [4, 1, 1]), m, y)


# 8. The norm weights get gradients, so they can learn
def learns():
    m, x = make()
    with torch.enable_grad():
        m(x).sum().backward()
    g = [p.grad for p in (m.q_norm.weight, m.k_norm.weight)]
    ok = all(t is not None and t.abs().sum() > 0 for t in g)
    return ok, "" if ok else f"grads: q_norm {g[0] is not None and g[0].abs().sum() > 0}, k_norm {g[1] is not None and g[1].abs().sum() > 0}"


check("q_norm / k_norm: one weight each, size head_dim, starts at 1", params)
check("100x bigger W_q and W_k leaves output unchanged", scale_invariant)
check("each head normalized separately", per_head)
check("uncached output", uncached)
check("cached, one token at a time", cached(*[1] * CL))
check("cached, chunks of 3, 7, 1, 2", cached(3, 7, 1, 2))
check("reset_cache starts clean", reset)
check("norm weights get gradients", learns)

print(f"\n{sum(results)}/{len(results)} passed")
