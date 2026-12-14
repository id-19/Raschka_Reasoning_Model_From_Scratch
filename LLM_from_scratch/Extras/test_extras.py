"""Tests for train_extras.py on a tiny model (AI-written).

  uv run python LLM_from_scratch/Extras/test_extras.py [path/to/another/train_extras.py]
"""
import contextlib
import importlib.util
import io
import math
import sys
import traceback
from pathlib import Path

import torch

EXTRAS = Path(__file__).resolve().parent
sys.path.insert(0, str(EXTRAS.parent / "Instruct"))

from instruct_setup import load_model, make_loaders  # type: ignore  # noqa: E402

torch.set_num_threads(2)
EPOCHS, PEAK, INITIAL, MIN_LR, WARMUP_FRAC, MAX_NORM = 3, 1e-3, 3e-5, 1e-6, 0.2, 1.0


def load_module(path):
    spec = importlib.util.spec_from_file_location("student_train_extras", path)
    mod = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    return mod


def global_norm(params):
    grads = [p.grad for p in params if p.grad is not None]
    return torch.sqrt(sum((g.float() ** 2).sum() for g in grads)).item() if grads else 0.0


def run(mod, loss_scale=1.0):
    """Runs the loop on the tiny model. Returns history, lrs and, per optimizer.step(), the optimizer's real lr and
    the global gradient norm it saw."""
    torch.manual_seed(123)
    train_loader, val_loader, _ = make_loaders(quick=True)
    model, device = load_model(quick=True)
    seen = []
    real_adamw, real_loss = torch.optim.AdamW, mod.summed_loss

    class Watched(real_adamw):
        def step(self, *args, **kwargs):
            seen.append((self.param_groups[0]["lr"], global_norm([p for g in self.param_groups for p in g["params"]])))
            return super().step(*args, **kwargs)

    def scaled_loss(*args, **kwargs):
        loss, n = real_loss(*args, **kwargs)
        return loss * loss_scale, n

    torch.optim.AdamW, mod.summed_loss = Watched, scaled_loss
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            history, lrs = mod.train_with_extras(model, train_loader, val_loader, device, epochs=EPOCHS,
                                                 peak_lr=PEAK, eval_every=1000, initial_lr=INITIAL, min_lr=MIN_LR,
                                                 warmup_frac=WARMUP_FRAC, max_norm=MAX_NORM)
    finally:
        torch.optim.AdamW, mod.summed_loss = real_adamw, real_loss
    return history, lrs, seen


def sizes(lrs):
    total = len(lrs)
    return total, int(WARMUP_FRAC * total)


def check_warmup_end(mod):
    _, lrs, _ = run(mod)
    _, warm = sizes(lrs)
    got = lrs[warm - 1]
    return abs(got - PEAK) <= 1e-9 * PEAK, f"lr at the last warmup step: expected {PEAK:.6g}, got {got:.6g}"


def check_final_lr(mod):
    _, lrs, _ = run(mod)
    return abs(lrs[-1] - MIN_LR) <= 1e-9 * MIN_LR, f"last lr: expected {MIN_LR:.6g}, got {lrs[-1]:.6g}"


def check_never_above_peak(mod):
    _, lrs, _ = run(mod)
    return max(lrs) <= PEAK * (1 + 1e-9), f"largest lr: expected <= {PEAK:.6g}, got {max(lrs):.6g}"


def check_continuous(mod):
    _, lrs, _ = run(mod)
    _, warm = sizes(lrs)
    jump = abs(lrs[warm] - lrs[warm - 1])
    typical = (PEAK - INITIAL) / warm
    return jump <= typical, f"lr change across the warmup boundary: expected <= {typical:.3g}, got {jump:.3g}"


def check_applied_lr(mod):
    _, lrs, seen = run(mod)
    worst = max(abs(a - b) for (a, _), b in zip(seen, lrs)) if len(seen) == len(lrs) else math.inf
    return worst <= 1e-12, f"optimizer lr vs recorded lr over {len(lrs)} steps: expected max gap 0, got {worst:.3g}"


def check_clipped_norm(mod):
    _, lrs, seen = run(mod, loss_scale=1e6)
    _, warm = sizes(lrs)
    norms = [g for _, g in seen[warm:]]
    worst = max(norms) if norms else math.inf
    return worst <= MAX_NORM + 1e-6, f"gradient norm at the update after warmup: expected <= {MAX_NORM}, got {worst:.4g}"


def check_loss_decreases(mod):
    history, _, _ = run(mod)
    first, last = history[0]["val_loss"], history[-1]["val_loss"]
    return last < 0.95 * first, f"val loss: expected below {0.95 * first:.3f}, got {last:.3f} (start {first:.3f})"


CHECKS = [("lr at the end of warmup is the peak", check_warmup_end),
          ("schedule ends at the minimum lr", check_final_lr),
          ("lr never exceeds the peak", check_never_above_peak),
          ("lr is continuous at the warmup boundary", check_continuous),
          ("optimizer lr equals the recorded lr at every step", check_applied_lr),
          ("gradient norm at the update is within max_norm", check_clipped_norm),
          ("loss decreases", check_loss_decreases)]


def main():
    mod = load_module(sys.argv[1] if len(sys.argv) > 1 else EXTRAS / "train_extras.py")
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
