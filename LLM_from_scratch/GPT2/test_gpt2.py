"""Item 3 checks: GPT-2 124M (AI-written test file).

Run from the repo root:  uv run python LLM_from_scratch/GPT2/test_gpt2.py
"""
import importlib
import sys

import torch
import torch.nn.functional as F

mod = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "gpt2_model")
LayerNorm, GELU = getattr(mod, "LayerNorm", None), getattr(mod, "GELU", None)  # optional
FeedForward = mod.FeedForward
TransformerBlock, GPTModel, CFG = mod.TransformerBlock, mod.GPTModel, mod.GPT_CONFIG_124M

# A tiny config for the block checks, so they run fast.
SMALL = {"vocab_size": 50, "context_length": 16, "emb_dim": 16, "n_heads": 4,
         "n_layers": 2, "drop_rate": 0.5, "qkv_bias": False}
SMALL = type(CFG)(SMALL)  # same config type as the module's, so cfg.key access works too
results = []


def check(name, fn):
    try:
        with torch.no_grad():
            ok, detail = fn()
    except Exception as e:  # a crash counts as a failure
        ok, detail = False, f"{type(e).__name__}: {str(e)[:120]}"
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def layernorm():
    D = 4  # small D makes biased vs unbiased variance differ a lot (factor 4/3)
    ln = LayerNorm(D)
    if n_params(ln) != 2 * D:
        return False, f"{n_params(ln)} params, want {2 * D}"
    torch.manual_seed(0)
    x = torch.randn(2, 3, D) * 3 + 5
    diff = (ln(x) - F.layer_norm(x, (D,), eps=1e-5)).abs().max().item()
    return diff < 1e-5, f"max abs diff vs torch's layer norm at init {diff:.2e}"


def gelu():
    x = torch.linspace(-6, 6, 1001)
    diff = (GELU()(x) - F.gelu(x, approximate="tanh")).abs().max().item()
    return diff < 1e-6, f"max abs diff {diff:.2e}"


def feedforward():
    ff = FeedForward(CFG)
    out = ff(torch.randn(2, 5, CFG["emb_dim"]))
    want = 4_722_432
    ok = tuple(out.shape) == (2, 5, CFG["emb_dim"]) and n_params(ff) == want
    return ok, f"out {tuple(out.shape)}, {n_params(ff):,} params, want {want:,}"


def ff_unbounded():
    """GELU never goes below about -0.17, so a FeedForward whose output does can't end in an activation."""
    torch.manual_seed(0)
    ff = FeedForward(CFG)
    lo = ff(torch.randn(4, 16, CFG["emb_dim"]) * 3).min().item()
    return lo < -0.5, f"smallest output {lo:.3f}"


def branch_dropout(branch):
    """Train mode, with the other branch zeroed and the dropout inside attention switched off:
    the output must still vary, so there is dropout on this branch's output."""
    torch.manual_seed(0)
    blk = TransformerBlock(SMALL).train()
    attn_mods = [m for m in blk.modules() if isinstance(m, mod.MultiHeadAttention)]
    ff_mods = [m for m in blk.modules() if isinstance(m, FeedForward)]
    for a in attn_mods:
        for d in a.modules():
            if isinstance(d, torch.nn.Dropout):
                d.p = 0.0
    for m in (ff_mods if branch == "attention" else attn_mods):
        for p in m.parameters():
            p.zero_()
    x = torch.randn(2, 7, SMALL["emb_dim"])
    varies = not torch.equal(blk(x), blk(x))
    return varies, f"output varies between calls: {varies}"


def zeroed_block(train):
    torch.manual_seed(0)
    blk = TransformerBlock(SMALL).train(train)
    for p in blk.parameters():
        p.zero_()
    x = torch.randn(2, 7, SMALL["emb_dim"])
    diff = (blk(x) - x).abs().max().item()
    return diff < 1e-6, f"max abs change {diff:.2e}, want 0"


torch.manual_seed(123)
model = None


def build():
    global model
    if model is None:
        model = GPTModel(CFG).eval()
    return model


def total_params():
    n = n_params(build())
    return n == 163_009_536, f"{n:,}, want 163,009,536"


def tied_params():
    m = build()
    n = n_params(m) - n_params(m.out_head)
    return n == 124_412_160, f"{n:,}, want 124,412,160"


def logits_shape():
    out = build()(torch.randint(0, CFG["vocab_size"], (2, 7)))
    return tuple(out.shape) == (2, 7, CFG["vocab_size"]), f"got {tuple(out.shape)}"


def causality():
    m, k = build(), 5
    torch.manual_seed(1)
    idx = torch.randint(0, CFG["vocab_size"], (2, 12))
    idx2 = idx.clone()
    idx2[:, k:] = torch.randint(0, CFG["vocab_size"], (2, 12 - k))
    diff = (m(idx)[:, :k] - m(idx2)[:, :k]).abs().max().item()
    return diff < 1e-5, f"positions < {k} changed by {diff:.2e}, want 0"


def dropout_modes():
    m = build()
    idx = torch.randint(0, CFG["vocab_size"], (1, 6))
    eval_same = torch.equal(m(idx), m(idx))
    m.train()
    train_differs = not torch.equal(m(idx), m(idx))
    m.eval()
    return eval_same and train_differs, f"eval repeatable: {eval_same}, train varies: {train_differs}"


def small_model_zeroed_blocks():
    """A small GPTModel whose blocks have every weight zeroed (so they pass their input through)."""
    torch.manual_seed(0)
    m = GPTModel(SMALL).eval()
    for blk in (b for b in m.modules() if isinstance(b, TransformerBlock)):
        for p in blk.parameters():
            p.zero_()
    return m


def final_norm_applied():
    m = small_model_zeroed_blocks()
    idx = torch.randint(0, SMALL["vocab_size"], (2, 7))
    before = m(idx)
    for e in (e for e in m.modules() if isinstance(e, torch.nn.Embedding)):
        e.weight.mul_(10)
    diff = (m(idx) - before).abs().max().item()
    return diff < 1e-4, f"logits changed by {diff:.2e}, want 0"


def embedding_dropout():
    m = small_model_zeroed_blocks().train()
    idx = torch.randint(0, SMALL["vocab_size"], (2, 7))
    varies = not torch.equal(m(idx), m(idx))
    return varies, f"train outputs vary: {varies}"


if LayerNorm is not None:
    check("LayerNorm: scale + shift, matches torch at init (biased variance, eps)", layernorm)
else:
    print("[SKIP] LayerNorm: no LayerNorm class defined")
if GELU is not None:
    check("GELU: matches the tanh approximation", gelu)
else:
    print("[SKIP] GELU: no GELU class defined")
check("FeedForward: output shape and parameter count", feedforward)
check("FeedForward: output can go below -0.17 (GELU's minimum)", ff_unbounded)
check("TransformerBlock, train: dropout on the attention branch's output", lambda: branch_dropout("attention"))
check("TransformerBlock, train: dropout on the feed-forward branch's output", lambda: branch_dropout("feedforward"))
check("TransformerBlock, eval: with every weight zeroed, the block passes its input through unchanged", lambda: zeroed_block(False))
check("TransformerBlock, train: same with dropout on", lambda: zeroed_block(True))
check("GPTModel: total parameters", total_params)
check("GPTModel: parameters without out_head (weight tying)", tied_params)
check("GPTModel: logits shape (B, T, vocab) for T < context_length", logits_shape)
check("GPTModel: causal (changing tokens >= k leaves logits < k unchanged)", causality)
check("GPTModel: dropout on in train(), off in eval()", dropout_modes)
check("GPTModel: with every block zeroed, scaling the embeddings 10x leaves the logits unchanged", final_norm_applied)
check("GPTModel: with every block zeroed, train() outputs still vary", embedding_dropout)

print(f"\n{sum(results)}/{len(results)} passed")
