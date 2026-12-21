"""Checks for preflight.py. Run from Phase_B:

uv run --no-sync python -m tests.test_preflight                   everything
uv run --no-sync python -m tests.test_preflight healthy           one group: healthy, faults
uv run --no-sync python -m tests.test_preflight fault_no_rope     one check, with its prints and the full traceback

Small models on the CPU. A healthy vanilla and hybrid pass every preflight check. Each planted fault
(patched here only, never in train.py or model.py) must make the preflight check meant for it FAIL.
"""

import contextlib
import io
import math
import sys
import traceback

import torch
import torch.nn.functional as F

import model as model_module
import preflight
import train as train_module
from model import ModelConfig
from preflight import Setup, run_checks
from train import TrainConfig

SMALL = dict(vocab_size=50, context_length=16, num_blocks=4, embed_dim=32, qkv_dim=32, n_heads=4, n_heads_kv=2, d_ff=48, kda_chunk=8)
HYBRID = ModelConfig(layout="KKKG", **SMALL)
VANILLA = ModelConfig(layout="G", **SMALL)
ROWS, LENGTH = 4, 16


@contextlib.contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def fake_batches(count, shift=1, seed=0):
    """Like DataLoader: blocks of ids, inputs are all but the last, targets the block shifted by `shift` (1 is right)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(count):
        blocks = torch.randint(1, 50, (ROWS, LENGTH + 2), generator=g)  # no id 0: two in a row would be padding
        out.append((blocks[:, :LENGTH], blocks[:, shift:shift + LENGTH]))
    return out


def make_setup(model_config=HYBRID, shift=1, **config_kw):
    config = TrainConfig(total_steps=40, **config_kw)
    val = [fake_batches(1, seed=7)[0], fake_batches(1, seed=8)[0]]
    return Setup(model_config, config, torch.device("cpu"), 0, ROWS, LENGTH, fake_batches(preflight.BATCHES, shift), val)


def run(setup):
    lines = []
    results = run_checks(setup, out=lines.append)
    return results, lines


def must_fail(results, lines, number):
    assert results[number] == "FAIL", f"check {number} should FAIL, got {results[number]}:\n" + "\n".join(lines)


# ---- healthy ----

def healthy_models_pass_every_check():
    for config in (HYBRID, VANILLA):
        for optimizer in ("muon", "adamw"):
            results, lines = run(make_setup(config, optimizer=optimizer))
            failed = [line for line in lines if line.startswith("FAIL")]
            assert not failed, f"{config.layout} {optimizer}:\n" + "\n".join(failed)
            assert all(r == "PASS" for r in results.values()), f"{config.layout} {optimizer}:\n" + "\n".join(lines)
            assert len(results) == 22


def healthy_model_passes_with_micro_batches():
    results, lines = run(make_setup(HYBRID, micro_batch=2))
    assert all(r == "PASS" for r in results.values()), "\n".join(lines)


def a_model_without_gqa_skips_the_order_check():
    results, lines = run(make_setup(ModelConfig(layout="K", **SMALL)))
    assert results[10] == "SKIP", "\n".join(lines)


# ---- planted faults ----

def faulty_train_step(fault):
    """train.train_step as written there, with one change."""
    def step(model, optimizers, scaler, inputs, targets, config, lr):
        for optimizer in optimizers:
            optimizer.zero_grad()
            for group in (optimizer.param_groups if fault != "lr_second" or optimizer is optimizers[0] else []):
                group["lr"] = lr
        norm_early = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_norm).item() if fault == "clip_first" else None
        rows = config.micro_batch or len(inputs)
        loss = torch.zeros((), device=inputs.device)
        for x, y in zip(inputs.split(rows), targets.split(rows)):
            if fault == "zero_in_loop":
                for optimizer in optimizers:
                    optimizer.zero_grad()
            with torch.autocast(x.device.type, dtype=torch.float16, enabled=config.fp16):
                logits = model(x)
            piece = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="sum") / targets.numel()
            scaler.scale(piece).backward()
            loss += piece.detach()
        if fault != "no_unscale":
            for optimizer in optimizers:
                scaler.unscale_(optimizer)
        norm = norm_early if fault == "clip_first" else torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_norm).item()
        skipped = not math.isfinite(norm)
        if not skipped:
            for optimizer in optimizers:
                scaler.step(optimizer)
        scaler.update()
        return loss.item(), norm, skipped
    return step


def scale_output_weights(original):
    def build(s):
        model = original(s)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith(("W_o.weight", "W_down.weight")):
                    p.mul_(16)
        return model
    return build


def detach_one_ffn(original):
    def build(s):
        model = original(s)
        ffn = model.blocks[0].ffn
        forward = ffn.forward
        ffn.forward = lambda x: forward(x).detach()
        return model
    return build


def not_causal(original):
    return lambda q, k, v, *a, **kw: original(q, k, v, *a, **{**kw, "is_causal": False})


def fault_big_output_weights():
    with patched(preflight, "build_model", scale_output_weights(preflight.build_model)):
        results, lines = run(make_setup())
    must_fail(results, lines, 1)


def fault_missing_unscale():
    with patched(train_module, "train_step", faulty_train_step("no_unscale")):
        results, lines = run(make_setup())
    must_fail(results, lines, 14)


def fault_clip_before_backward():
    with patched(train_module, "train_step", faulty_train_step("clip_first")):
        results, lines = run(make_setup())
    must_fail(results, lines, 17)


def fault_lr_not_written_to_second_optimizer():
    with patched(train_module, "train_step", faulty_train_step("lr_second")):
        results, lines = run(make_setup())
    must_fail(results, lines, 19)


def fault_targets_shifted_by_two():
    results, lines = run(make_setup(shift=2))
    must_fail(results, lines, 5)


def fault_padding_counted():
    setup = make_setup()
    for inputs, targets in setup.first_batches:  # short documents: the second half of every row is padding
        inputs[:, LENGTH // 2:] = 0
        targets[:, LENGTH // 2 - 1:] = 0
    results, lines = run(setup)
    must_fail(results, lines, 22)
    assert results[5] == "PASS", "the shift check is not expected to see padding"


def fault_no_rope():
    for config in (HYBRID, VANILLA):
        with patched(model_module, "rope", lambda x, base=10000.0: x):
            results, lines = run(make_setup(config))
        must_fail(results, lines, 10)


def fault_later_tokens_visible():
    for config in (HYBRID, VANILLA):
        with patched(F, "scaled_dot_product_attention", not_causal(F.scaled_dot_product_attention)):
            results, lines = run(make_setup(config))
        must_fail(results, lines, 9)


def fault_one_ffn_output_detached():
    with patched(preflight, "build_model", detach_one_ffn(preflight.build_model)):
        results, lines = run(make_setup())
    must_fail(results, lines, 21)


def fault_zero_grad_inside_micro_batch_loop():
    with patched(train_module, "train_step", faulty_train_step("zero_in_loop")):
        results, lines = run(make_setup())
    must_fail(results, lines, 15)


def fault_evaluate_divides_by_twice_the_count():
    original = train_module.evaluate
    with patched(train_module, "evaluate", lambda model, batches, fp16: original(model, batches, fp16) / 2):
        results, lines = run(make_setup())
    must_fail(results, lines, 12)


def a_fault_does_not_leak_into_the_next_run():
    with patched(model_module, "rope", lambda x, base=10000.0: x):
        pass
    results, lines = run(make_setup())
    assert all(r == "PASS" for r in results.values()), "\n".join(lines)


GROUPS = {
    "healthy": [healthy_models_pass_every_check, healthy_model_passes_with_micro_batches, a_model_without_gqa_skips_the_order_check],
    "faults": [
        fault_big_output_weights, fault_missing_unscale, fault_clip_before_backward, fault_lr_not_written_to_second_optimizer,
        fault_targets_shifted_by_two, fault_padding_counted, fault_no_rope, fault_later_tokens_visible, fault_one_ffn_output_detached,
        fault_zero_grad_inside_micro_batch_loop, fault_evaluate_divides_by_twice_the_count, a_fault_does_not_leak_into_the_next_run,
    ],
}


def main(wanted):
    """wanted: group names, or parts of check names. Empty runs everything."""
    chosen = [(group, [c for c in checks if not wanted or any(w == group or w in c.__name__ for w in wanted)])
              for group, checks in GROUPS.items()]
    chosen = [(group, checks) for group, checks in chosen if checks]
    if not chosen:
        raise SystemExit(f"nothing matches {wanted}. Groups: {', '.join(GROUPS)}")
    total = sum(len(checks) for _, checks in chosen)
    passed = 0
    for group, checks in chosen:
        print(f"\n{group}")
        for check in checks:
            try:
                with contextlib.redirect_stdout(io.StringIO()) as printed:
                    check()
            except Exception as e:
                print(f"  FAIL  {check.__name__}\n          {type(e).__name__}: {e}")
                if total == 1:
                    print(printed.getvalue())
                    traceback.print_exc()
            else:
                passed += 1
                print(f"  ok    {check.__name__}")
    print(f"\n{passed}/{total} passed")
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
