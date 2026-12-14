"""Tests for train_extras_v2.py on a tiny model (AI-written).

  uv run python LLM_from_scratch/Extras/test_extras_v2.py [path/to/another/train_extras_v2.py]

The fp16 check runs torch.autocast("cpu", dtype=torch.float16) with a CPU GradScaler (both work in this torch).
"""
import contextlib
import importlib.util
import io
import math
import sys
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

EXTRAS = Path(__file__).resolve().parent
sys.path.insert(0, str(EXTRAS.parent / "Instruct"))

from instruct_setup import load_model, make_loaders  # type: ignore  # noqa: E402

torch.set_num_threads(2)
EPOCHS, PEAK, INITIAL, MIN_LR, WARMUP_FRAC, MICRO = 3, 1e-3, 3e-5, 1e-6, 0.2, 2


def load_module(path):
    spec = importlib.util.spec_from_file_location("student_train_extras_v2", path)
    mod = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    return mod


def flat_grad(params):
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).float().flatten() for p in params])


def switch_off_dropout(model):
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0


def setup():
    """Seeded tiny model, loaders and the first training batch, always built in the same order."""
    torch.manual_seed(123)
    train_loader, val_loader, _ = make_loaders(quick=True)
    batch = next(iter(train_loader))
    model, device = load_model(quick=True)
    return model, device, train_loader, val_loader, batch


def reference_grad(model, batch):
    """Mean-over-counted-targets gradient of the whole batch in fp32 with dropout off (the model is left unchanged)."""
    inputs, targets = batch
    model.zero_grad()
    logits = model(inputs)
    F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100).backward()
    g = flat_grad(list(model.parameters()))
    model.zero_grad()
    return g


def run(mod, *, epochs=EPOCHS, single_batch=False, dropout=True, fp16=False, max_norm=1.0, eval_every=1000):
    """Runs the loop on the tiny model. Returns history, lrs and the model, plus what the optimizer saw: per
    optimizer.step() the lr it used, the gradient vector and the global gradient norm; its parameter groups (names
    with their weight decay); and the training flag at every training forward."""
    model, device, train_loader, val_loader, batch = setup()
    if not dropout:
        switch_off_dropout(model)
    if single_batch:
        train_loader = [batch]
    seen, groups, flags = [], [], []
    real_adamw = torch.optim.AdamW
    names = {id(p): n for n, p in model.named_parameters()}
    params = list(model.parameters())

    class Watched(real_adamw):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            groups.extend((g["weight_decay"], [names[id(p)] for p in g["params"]]) for g in self.param_groups)

        def step(self, *args, **kwargs):
            g = flat_grad(params)
            seen.append({"lr": self.param_groups[0]["lr"], "grad": g, "norm": g.norm().item()})
            return super().step(*args, **kwargs)

    handle = model.register_forward_pre_hook(lambda m, args: flags.append(m.training) if torch.is_grad_enabled() else None)
    torch.optim.AdamW = Watched
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            history, lrs = mod.train_v2(model, train_loader, val_loader, device, epochs=epochs, peak_lr=PEAK,
                                        eval_every=eval_every, initial_lr=INITIAL, min_lr=MIN_LR,
                                        warmup_frac=WARMUP_FRAC, max_norm=max_norm, micro_batch=MICRO, fp16=fp16)
    finally:
        torch.optim.AdamW = real_adamw
        handle.remove()
    return {"history": history, "lrs": lrs, "seen": seen, "groups": groups, "flags": flags}


def fresh_model():
    """The same starting model and batch as run() builds, with dropout off."""
    model, _, _, _, batch = setup()
    switch_off_dropout(model)
    return model, batch


def cosine(a, b):
    return F.cosine_similarity(a, b, dim=0).item()


def check_decay_groups(mod):
    out = run(mod, single_batch=True, epochs=1)
    model, _ = fresh_model()
    tied = id(model.tok_emb.weight)
    want = {f"{n}.weight" for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)
            and id(m.weight) != tied}
    got = {name for wd, names in out["groups"] if wd > 0 for name in names}
    extra, missing = sorted(got - want), sorted(want - got)
    return got == want, f"decayed parameters: expected exactly the {len(want)} linear weights; wrongly decayed {extra}, not decayed {missing}"


def check_accumulation(mod):
    model, batch = fresh_model()
    out = run(mod, single_batch=True, epochs=1, dropout=False, max_norm=1e9)
    ref = reference_grad(model, batch)
    got = out["seen"][0]["grad"]
    err = ((got - ref).norm() / ref.norm()).item()
    return err <= 1e-4, f"accumulated gradient vs full-batch gradient: expected relative error <= 1e-4, got {err:.3g} (cosine {cosine(got, ref):.5f})"


def check_lr_schedule(mod):
    out = run(mod)
    total = 3 * 8
    warm = max(1, int(WARMUP_FRAC * total))
    used = [s["lr"] for s in out["seen"]]
    if len(used) != total or len(out["lrs"]) != total:
        return False, f"one lr per optimizer step: expected {total}, got {len(used)} optimizer steps and {len(out['lrs'])} recorded lrs"
    at_peak, at_end = used[warm - 1], used[-1]
    ok = abs(at_peak - PEAK) <= 1e-9 * PEAK and abs(at_end - MIN_LR) <= 1e-9 * MIN_LR
    return ok, f"optimizer lr at the last warmup step (step {warm}): expected {PEAK:.6g}, got {at_peak:.6g}; at the last step ({total}): expected {MIN_LR:.6g}, got {at_end:.6g}"


def check_clipping(mod):
    model, batch = fresh_model()
    ref = reference_grad(model, batch)
    true_norm = ref.norm().item()
    # (a) the true gradient is twice max_norm: the update sees the true gradient scaled down to norm max_norm
    out = run(mod, single_batch=True, epochs=1, dropout=False, max_norm=true_norm / 2)
    got = out["seen"][0]["grad"]
    cos, norm = cosine(got, ref), got.norm().item()
    # (b) the true gradient is within max_norm: it must be left alone
    out2 = run(mod, single_batch=True, epochs=1, dropout=False, max_norm=true_norm * 2)
    err = ((out2["seen"][0]["grad"] - ref).norm() / ref.norm()).item()
    # (c) at every step of a normal run
    small = 0.02
    worst = max(s["norm"] for s in run(mod, max_norm=small)["seen"])
    ok = abs(norm - true_norm / 2) <= 1e-4 * true_norm and cos > 0.9999 and err <= 1e-4 and worst <= small + 1e-6
    return ok, (f"clipped gradient: expected norm {true_norm / 2:.4g} along the true gradient, got norm {norm:.4g}, "
                f"cosine {cos:.5f}; unclipped case relative change {err:.3g} (expected <= 1e-4); "
                f"largest norm seen at any update with max_norm {small}: {worst:.4g}")


def check_fp16_clipping(mod):
    model, batch = fresh_model()
    ref = reference_grad(model, batch)
    max_norm = ref.norm().item() / 2
    out = run(mod, single_batch=True, epochs=1, dropout=False, fp16=True, max_norm=max_norm)
    if not out["seen"]:
        return False, "no optimizer step happened with fp16=True (every step skipped)"
    got = out["seen"][0]["grad"]
    cos, norm = cosine(got, ref), got.norm().item()
    ok = cos > 0.99 and abs(norm - max_norm) <= 0.03 * max_norm
    return ok, f"fp16 clipped gradient: expected cosine > 0.99 with the fp32 gradient and norm {max_norm:.4g} (+-3%), got cosine {cos:.4f}, norm {norm:.4g}"


def check_dropout_in_training(mod):
    out = run(mod, eval_every=2)
    flags = out["flags"]
    off = flags.count(False)
    return bool(flags) and off == 0, f"training forwards in train mode: expected all {len(flags)}, got {off} in eval mode"


def check_loss_decreases(mod):
    history = run(mod)["history"]
    first, last = history[0]["val_loss"], history[-1]["val_loss"]
    return last < 0.95 * first, f"val loss: expected below {0.95 * first:.3f}, got {last:.3f} (start {first:.3f})"


CHECKS = [("weight decay only on the linear weight matrices", check_decay_groups),
          ("accumulated gradient equals the full-batch gradient", check_accumulation),
          ("lr: peak at the end of warmup, minimum at the last step, one per optimizer step", check_lr_schedule),
          ("clipping: right norm, true direction, no change within max_norm, every step", check_clipping),
          ("clipping with fp16 autocast and a GradScaler matches fp32", check_fp16_clipping),
          ("dropout is active in every training forward", check_dropout_in_training),
          ("loss decreases", check_loss_decreases)]


def main():
    mod = load_module(sys.argv[1] if len(sys.argv) > 1 else EXTRAS / "train_extras_v2.py")
    passed = failed = 0
    for name, fn in CHECKS:
        try:
            ok, detail = fn(mod)
        except Exception as e:  # noqa: BLE001
            ok, detail = False, f"exception {type(e).__name__}: {str(e).splitlines()[0][:150] if str(e) else ''}"
            tb = traceback.extract_tb(e.__traceback__)[-1]
            detail += f" (at {Path(tb.filename).name}:{tb.lineno})"
        passed += ok
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
