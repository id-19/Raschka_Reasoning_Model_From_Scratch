"""Tests for lora.py (AI-written). Behaviour only. Uses your names: LoRALayer(d_in, d_out, r, alpha), wrapper attributes lin_layer and LoRA.

  uv run python LLM_from_scratch/LoRA/test_lora.py [path/to/another/lora.py]
"""
import importlib.util
import sys
import traceback
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Instruct"))
torch.set_num_threads(2)

lora_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE / "lora.py"
if not lora_path.is_file():
    print(f"lora.py not found at {lora_path}")
    sys.exit(1)
try:
    spec = importlib.util.spec_from_file_location("student_lora", lora_path)
    lora_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lora_mod)
    LoRALayer = lora_mod.LoRALayer
    LinearWithLoRA = lora_mod.LinearWithLoRA
    replace_linear_with_lora = lora_mod.replace_linear_with_lora
except Exception:
    print(f"import of {lora_path} failed")
    traceback.print_exc()
    sys.exit(1)

from instruct_setup import load_model  # type: ignore  # noqa: E402

RANK, ALPHA = 4, 8


def fresh_model():
    torch.manual_seed(0)
    model, _ = load_model(quick=True)
    model.eval()
    return model


def tokens():
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, 50000, (2, 16), generator=g)


def lora_params(model):
    out = []
    for m in model.modules():
        if isinstance(m, LinearWithLoRA):
            out += [m.LoRA.A, m.LoRA.B]
    return out


def wrapped(freeze=True):
    model = fresh_model()
    originals = [(m.in_features, m.out_features) for m in model.modules() if isinstance(m, nn.Linear)]
    if freeze:
        model.requires_grad_(False)
    replace_linear_with_lora(model, rank=RANK, alpha=ALPHA)
    return model, originals


def expect(cond, msg):
    if not cond:
        raise AssertionError(msg)


def check_layer_shapes():
    torch.manual_seed(0)
    layer = LoRALayer(10, 6, 3, 8)
    expect(isinstance(layer.A, nn.Parameter) and isinstance(layer.B, nn.Parameter), "A and B should be nn.Parameter")
    expect(tuple(layer.A.shape) == (10, 3), f"A shape: expected (10, 3), got {tuple(layer.A.shape)}")
    expect(tuple(layer.B.shape) == (3, 6), f"B shape: expected (3, 6), got {tuple(layer.B.shape)}")
    n = sum(p.numel() for p in layer.parameters())
    expect(n == 3 * (10 + 6), f"parameter count: expected {3 * 16}, got {n}")
    out = layer(torch.randn(2, 5, 10))
    expect(tuple(out.shape) == (2, 5, 6), f"output shape: expected (2, 5, 6), got {tuple(out.shape)}")


def check_layer_noop():
    torch.manual_seed(0)
    layer = LoRALayer(10, 6, 3, 8)
    expect(bool((layer.B == 0).all()), f"B at init: expected all zeros, got max abs {layer.B.abs().max().item()}")
    expect(bool((layer.A != 0).any()), "A at init: expected not all zeros, got all zeros")
    out = layer(torch.randn(4, 10))
    expect(bool((out == 0).all()), f"output at init: expected all zeros, got max abs {out.abs().max().item()}")


def check_wrapper_init():
    torch.manual_seed(0)
    lin = nn.Linear(10, 6)
    w = LinearWithLoRA(lin, 4, 8)
    expect(w.lin_layer is lin, "wrapper.lin_layer: expected the very same object that was passed in")
    expect(isinstance(w.LoRA, LoRALayer), f"wrapper.LoRA: expected a LoRALayer, got {type(w.LoRA).__name__}")
    x = torch.randn(3, 7, 10)
    expect(torch.equal(w(x), lin(x)), f"output at init: expected equal to linear(x), max diff {(w(x) - lin(x)).abs().max().item()}")


def check_wrapper_scaling():
    for rank, alpha in [(4, 8), (8, 8)]:
        torch.manual_seed(0)
        lin = nn.Linear(10, 6)
        w = LinearWithLoRA(lin, rank, alpha)
        with torch.no_grad():
            w.LoRA.B.copy_(torch.randn_like(w.LoRA.B))
        x = torch.randn(3, 7, 10)
        with torch.no_grad():
            want = lin(x) + (alpha / rank) * (x @ w.LoRA.A @ w.LoRA.B)
            got = w(x)
        diff = (got - want).abs().max().item()
        expect(diff < 1e-5, f"rank={rank}, alpha={alpha}: expected linear(x) + (alpha/rank) * x@A@B, max abs diff {diff:.3g}")


def check_replace_model():
    model = fresh_model()
    ids = tokens()
    with torch.no_grad():
        before = model(ids)
    n_linear = sum(isinstance(m, nn.Linear) for m in model.modules())
    originals = [(m.in_features, m.out_features) for m in model.modules() if isinstance(m, nn.Linear)]
    model.requires_grad_(False)
    replace_linear_with_lora(model, rank=RANK, alpha=ALPHA)
    n_wrapped = sum(isinstance(m, LinearWithLoRA) for m in model.modules())
    expect(n_wrapped == n_linear, f"LinearWithLoRA modules: expected {n_linear}, got {n_wrapped}")
    inner = {id(m.lin_layer) for m in model.modules() if isinstance(m, LinearWithLoRA)}
    bare = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and id(m) not in inner]
    expect(not bare, f"plain nn.Linear left outside a wrapper: {bare}")
    model.eval()
    with torch.no_grad():
        after = model(ids)
    expect(torch.equal(before, after), f"eval outputs: expected identical to the original, max diff {(before - after).abs().max().item()}")
    trainable = [p for p in model.parameters() if p.requires_grad]
    lp = lora_params(model)
    expect({id(p) for p in trainable} == {id(p) for p in lp},
           f"trainable tensors: expected exactly the {len(lp)} LoRA A/B tensors, got {len(trainable)} tensors")
    n_train = sum(p.numel() for p in trainable)
    want = sum(RANK * (i + o) for i, o in originals)
    expect(n_train == want, f"trainable parameter count: expected {want}, got {n_train}")
    total = sum(p.numel() for p in model.parameters())
    print(f"      trainable {n_train:,} of {total:,} ({100 * n_train / total:.2f}%)")


def check_gradients():
    model, _ = wrapped()
    ids = tokens()
    lp_ids = {id(p) for p in lora_params(model)}
    torch.manual_seed(2)
    out = model(ids)
    (out * torch.randn_like(out)).sum().backward()
    base_with_grad = [n for n, p in model.named_parameters() if id(p) not in lp_ids and p.grad is not None]
    expect(not base_with_grad, f"base parameters with a grad: expected none, got {base_with_grad[:3]}")
    bad = []
    for n, m in model.named_modules():
        if isinstance(m, LinearWithLoRA):
            g = m.LoRA.B.grad
            if g is None or not bool((g != 0).any()):
                bad.append(n)
    expect(not bad, f"B grad: expected non-None and not all zero, failing in {bad[:3]}")


def check_training():
    model, _ = wrapped()
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
    base = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    ids = tokens()
    inputs, targets = ids[:, :-1], ids[:, 1:]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    losses = []
    for _ in range(5):
        opt.zero_grad()
        loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten())
        loss.backward()
        opt.step()
        losses.append(loss.item())
    expect(losses[-1] < losses[0], f"loss over 5 steps: expected a decrease, got {[round(x, 4) for x in losses]}")
    changed = [n for n, p in model.named_parameters() if n in base and not torch.equal(p, base[n])]
    expect(not changed, f"base weights after training: expected unchanged, changed: {changed[:3]}")


CHECKS = [
    ("1 LoRALayer shapes and parameter count", check_layer_shapes),
    ("2 LoRALayer starts as a no-op", check_layer_noop),
    ("3 LinearWithLoRA equals wrapped linear at init", check_wrapper_init),
    ("4 LinearWithLoRA scaling", check_wrapper_scaling),
    ("5 replace_linear_with_lora on the item 7 model", check_replace_model),
    ("6 gradients reach only LoRA", check_gradients),
    ("7 short training sanity", check_training),
]

passed = failed = 0
for name, fn in CHECKS:
    try:
        fn()
        print(f"PASS  {name}")
        passed += 1
    except AssertionError as e:
        print(f"FAIL  {name}\n      {e}")
        failed += 1
    except Exception:
        print(f"FAIL  {name}\n      unexpected error")
        traceback.print_exc()
        failed += 1
print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
