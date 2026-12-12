"""Item 4, part 1 checks: loss + generate (AI-written test file).

Run from the repo root:  uv run python LLM_from_scratch/Pretrain/test_pretrain.py
"""
import importlib
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Usage: test_pretrain.py [module]. Default "pretrain" runs everything.
# A step file (gen_step1_greedy ... gen_step4_eos) runs only the generate checks up to that step.
name = sys.argv[1] if len(sys.argv) > 1 else "pretrain"
mod = importlib.import_module(name)
calc_loss_batch = getattr(mod, "calc_loss_batch", None)
generate = mod.generate
STEP = int(name[len("gen_step")]) if name.startswith("gen_step") else 4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "GPT2"))
from gpt2_model import GPT_CONFIG_124M as CFG, GPTModel  # type: ignore  # noqa: E402

SMALL = type(CFG)({"vocab_size": 50, "context_length": 16, "emb_dim": 16, "n_heads": 4,
                   "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False})
results = []


def check(name, fn):
    try:
        ok, detail = fn()
    except Exception as e:  # a crash counts as a failure
        ok, detail = False, f"{type(e).__name__}: {str(e)[:120]}"
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def small_model(seed=0):
    torch.manual_seed(seed)
    return GPTModel(SMALL).eval()


class FixedLogits(nn.Module):
    """A stand-in model: the same next-token logits at every position, whatever the input."""

    def __init__(self, logits):
        super().__init__()
        self.logits = torch.as_tensor(logits, dtype=torch.float)

    def forward(self, idx):
        B, T = idx.shape
        return self.logits.expand(B, T, -1).clone()


def next_logits(model, prefix, ctx):
    with torch.no_grad():
        return model(prefix[:, -ctx:])[:, -1]


# ---------------- loss ----------------

def loss_scalar():
    m = small_model()
    batch = torch.randint(0, SMALL.vocab_size, (3, 9))
    loss = calc_loss_batch(batch, m, "cpu")
    ok = torch.is_tensor(loss) and loss.dim() == 0
    return ok, f"got {type(loss).__name__} of shape {tuple(loss.shape) if torch.is_tensor(loss) else '-'}"


def loss_matches():
    m = small_model()
    torch.manual_seed(1)
    batch = torch.randint(0, SMALL.vocab_size, (3, 9))  # B=3, L=8
    with torch.no_grad():
        got = calc_loss_batch(batch, m, "cpu").item()
        logits = m(batch[:, :-1])
        want = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten()).item()
    return abs(got - want) < 1e-5, f"got {got:.5f}, want {want:.5f}"


def loss_backprop():
    m = small_model()
    m.zero_grad()
    batch = torch.randint(0, SMALL.vocab_size, (2, 7))
    calc_loss_batch(batch, m, "cpu").backward()
    n_with_grad = sum(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
    n = sum(1 for _ in m.parameters())
    return n_with_grad == n, f"{n_with_grad}/{n} parameters got a gradient"


def initial_loss():
    torch.manual_seed(123)
    m = GPTModel(CFG).eval()
    batch = torch.randint(0, CFG.vocab_size, (2, 33))
    with torch.no_grad():
        loss = calc_loss_batch(batch, m, "cpu").item()
    want = math.log(CFG.vocab_size)
    return abs(loss - want) < 1.0, f"{loss:.3f}, want about {want:.3f}"


# ---------------- generate ----------------

def gen_shape_prefix():
    m = small_model()
    idx = torch.randint(0, SMALL.vocab_size, (2, 5))
    out = generate(m, idx, max_new_tokens=4, context_size=SMALL.context_length)
    ok = tuple(out.shape) == (2, 9) and torch.equal(out[:, :5], idx)
    return ok, f"out {tuple(out.shape)}, want (2, 9) with the prompt kept"


def greedy_is_argmax():
    m, ctx = small_model(), SMALL.context_length
    torch.manual_seed(2)
    idx = torch.randint(0, SMALL.vocab_size, (2, 5))
    out = generate(m, idx, max_new_tokens=6, context_size=ctx)
    bad = sum((out[:, 5 + i] != next_logits(m, out[:, :5 + i], ctx).argmax(-1)).sum().item()
              for i in range(6))
    return bad == 0, f"{bad} of 12 tokens were not the argmax"


def greedy_deterministic():
    m = small_model()
    idx = torch.randint(0, SMALL.vocab_size, (2, 5))
    a = generate(m, idx, max_new_tokens=6, context_size=SMALL.context_length)
    torch.manual_seed(999)
    b = generate(m, idx, max_new_tokens=6, context_size=SMALL.context_length)
    return torch.equal(a, b), ""


def context_cropping():
    """Prompt 14 + 10 new tokens > the model's 16 positions; also crop to a smaller context_size."""
    m = small_model()
    torch.manual_seed(3)
    idx = torch.randint(0, SMALL.vocab_size, (1, 14))
    bad = 0
    for ctx in (16, 6):
        out = generate(m, idx, max_new_tokens=10, context_size=ctx)
        if out.shape[1] != 24:
            return False, f"context_size={ctx}: out length {out.shape[1]}, want 24"
        bad += sum((out[:, 14 + i] != next_logits(m, out[:, :14 + i], ctx).argmax(-1)).sum().item()
                   for i in range(10))
    return bad == 0, f"{bad} of 20 tokens differ from argmax over the last context_size tokens"


def topk1_matches_greedy():
    m = small_model()
    idx = torch.randint(0, SMALL.vocab_size, (3, 5))
    greedy = generate(m, idx, max_new_tokens=8, context_size=SMALL.context_length)
    same = True
    for seed in range(5):
        torch.manual_seed(seed)
        s = generate(m, idx, max_new_tokens=8, context_size=SMALL.context_length, temperature=1.5, top_k=1)
        same &= torch.equal(s, greedy)
    return same, f"matches greedy on 5 seeds: {same}"


def topk_membership():
    m, ctx, k = small_model(), SMALL.context_length, 3
    bad = total = 0
    for seed in range(5):
        torch.manual_seed(seed)
        idx = torch.randint(0, SMALL.vocab_size, (4, 5))
        out = generate(m, idx, max_new_tokens=8, context_size=ctx, temperature=2.0, top_k=k)
        for i in range(8):
            top = next_logits(m, out[:, :5 + i], ctx).topk(k).indices
            bad += (~(top == out[:, 5 + i:6 + i]).any(-1)).sum().item()
            total += out.shape[0]
    return bad == 0, f"{bad} of {total} sampled tokens outside the top {k}"


def sampling_varies():
    m = small_model()
    idx = torch.randint(0, SMALL.vocab_size, (2, 5))
    outs = set()
    for seed in range(5):
        torch.manual_seed(seed)
        outs.add(tuple(generate(m, idx, max_new_tokens=8, context_size=SMALL.context_length,
                                temperature=1.0).flatten().tolist()))
    return len(outs) > 1, f"{len(outs)} distinct outputs over 5 seeds"


def sampled_frequencies(logits, n=40_000, **kw):
    m = FixedLogits(logits)
    torch.manual_seed(0)
    idx = torch.zeros(n, 1, dtype=torch.long)
    out = generate(m, idx, max_new_tokens=1, context_size=4, **kw)[:, -1]
    return torch.bincount(out, minlength=len(logits)).float() / n


def temperature_distribution():
    logits = torch.tensor([0.0, 1.0, 2.0, 3.0])
    worst = 0.0
    for t in (0.5, 2.0):
        freq = sampled_frequencies(logits, temperature=t)
        worst = max(worst, (freq - F.softmax(logits / t, -1)).abs().max().item())
    return worst < 0.02, f"max gap between sampled and expected frequencies {worst:.3f}"


def topk_distribution():
    logits = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
    freq = sampled_frequencies(logits, temperature=1.0, top_k=2)
    want = torch.tensor([0.0, 0.0, 0.0, *F.softmax(logits[3:], -1).tolist()])
    gap = (freq - want).abs().max().item()
    return gap < 0.02, f"max gap between sampled and expected frequencies {gap:.3f}"


def eos_stops():
    logits = torch.full((10,), -5.0)
    logits[7] = 5.0  # greedy always picks 7
    idx = torch.zeros(1, 3, dtype=torch.long)
    out = generate(FixedLogits(logits), idx, max_new_tokens=20, context_size=4, eos_id=7)
    return out.shape[1] in (3, 4), f"out length {out.shape[1]}, want 3 or 4"


if calc_loss_batch is not None:
    check("loss: returns a scalar tensor", loss_scalar)
    check("loss: mean cross-entropy over all L positions of a (B, L+1) batch", loss_matches)
    check("loss: backward reaches every model parameter", loss_backprop)
    check("loss: untrained 124M model gives about ln(50257)", initial_loss)

print(f"-- generate checks up to step {STEP} --")
# step 1: greedy loop
check("generate: output is (B, T + n_new) and keeps the prompt", gen_shape_prefix)
check("generate, greedy: each new token is the argmax", greedy_is_argmax)
check("generate, greedy: deterministic", greedy_deterministic)
check("generate: context cropping (prompt + new > context, and context_size < model context)", context_cropping)
if STEP >= 2:  # temperature
    check("generate: temperature > 0 actually samples", sampling_varies)
    check("generate: sampled frequencies match softmax(logits / T)", temperature_distribution)
if STEP >= 3:  # top-k
    check("generate: top_k=1 with temperature > 0 matches greedy", topk1_matches_greedy)
    check("generate: with top_k=3, every sampled token is in the top 3", topk_membership)
    check("generate: with top_k, frequencies match the softmax over the top k only", topk_distribution)
if STEP >= 4:  # eos
    check("generate: stops at eos_id", eos_stops)

print(f"\n{sum(results)}/{len(results)} passed")
