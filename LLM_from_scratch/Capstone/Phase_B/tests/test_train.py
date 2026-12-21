"""Checks for train.py. Run from Phase_B:

uv run --no-sync python -m tests.test_train                  everything
uv run --no-sync python -m tests.test_train stage2           one group: config, optimizers, stage1 to stage5, loop
uv run --no-sync python -m tests.test_train s2_even_split    one check, with its prints and the full traceback
"""

import contextlib
import io
import json
import math
import signal
import sys
import tempfile
import traceback
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

import train as train_module
from model import ModelConfig, ModelConstructor
from tokenizer import MyTokenizer
from train import TrainConfig, build_data, evaluate, grad_norms_by_part, lr_factor, make_optimizers, train, train_step

torch.manual_seed(0)

SMALL = dict(vocab_size=50, context_length=16, num_blocks=4, embed_dim=32, qkv_dim=32, n_heads=4, n_heads_kv=2, d_ff=48, kda_chunk=8)
SMALL_HYBRID = ModelConfig(layout="KKKG", **SMALL)
SMALL_VANILLA = ModelConfig(layout="G", **SMALL)
HAS_MPS = torch.backends.mps.is_available()
LAYOUTS = (SMALL_HYBRID, SMALL_VANILLA)
OPTIMIZERS = ("muon", "adamw")


def make_model(config=SMALL_HYBRID, seed=0, std=0.3):
    torch.manual_seed(seed)
    model = ModelConstructor(config)
    with torch.no_grad():  # larger weights than the training init, so gradients are not near zero
        for name, p in model.named_parameters():
            if name.split(".")[-1] not in ("a_bias", "scale"):
                p.copy_(torch.randn_like(p) * std)
    return model


def make_batch(rows=6, length=16, seed=1, vocab=50):
    g = torch.Generator().manual_seed(seed)
    inputs = torch.randint(0, vocab, (rows, length), generator=g)
    targets = torch.randint(0, vocab, (rows, length), generator=g)
    targets[targets % 5 == 0] = 0  # id 0 is the end-of-document id: a real target
    return inputs, targets


class ListLoader:
    """Stands in for DataLoader: fixed batches, with the same batches(start_batch) rule."""

    def __init__(self, batches, batch_size=4, context_length=16):
        self.items, self.batch_size, self.context_length = batches, batch_size, context_length

    def batches(self, start_batch=0):
        yield from self.items[start_batch:]


def make_loader(count=40, rows=4):
    return ListLoader([make_batch(rows, 16, seed=100 + i) for i in range(count)], rows)


def grads(model):
    return [None if p.grad is None else p.grad.clone() for p in model.parameters()]


def true_grads(model, inputs, targets):
    """The full-batch fp32 gradients, worked out here without train_step."""
    loss = F.cross_entropy(model(inputs).reshape(-1, 50), targets.reshape(-1))
    return list(torch.autograd.grad(loss, list(model.parameters()), allow_unused=True))


def global_norm(tensors):
    assert any(t is not None for t in tensors), "no weight has a .grad after the step"
    return torch.sqrt(sum((t.double() ** 2).sum() for t in tensors if t is not None)).item()


def no_update(**kw):
    """lr 0 and no clipping: train_step leaves the weights alone and the gradients stay for inspection."""
    return TrainConfig(total_steps=10, optimizer="adamw", max_norm=1e9, **kw)


def run_step(model, config, inputs, targets, lr=0.0, scaler=None):
    scaler = scaler or torch.amp.GradScaler("cpu", enabled=False)
    return train_step(model, make_optimizers(model, config), scaler, inputs, targets, config, lr)


def lr_factor_matches_hand_values():
    config = TrainConfig(total_steps=105)  # warmup int(0.05 * 105) = 5, cosine over the other 100 steps
    assert lr_factor(1, config) == 0.2
    assert lr_factor(5, config) == 1.0
    assert abs(lr_factor(6, config) - (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * 0.01)))) < 1e-12
    assert abs(lr_factor(55, config) - 0.525) < 1e-12  # halfway through the cosine
    assert lr_factor(105, config) == 0.05
    short = TrainConfig(total_steps=10)  # int(0.5) = 0, but there is always one warmup step
    assert lr_factor(1, short) == 1.0 and lr_factor(10, short) == 0.05
    steps = [lr_factor(s, config) for s in range(5, 106)]
    assert all(a >= b for a, b in zip(steps, steps[1:]))


def wsd_schedule_has_warmup_stable_and_decay():
    config = TrainConfig(total_steps=100, schedule="wsd", warmup_frac=0.1, decay_frac=0.2, min_lr_frac=0.05)  # warmup 10, stable to 80, decay 81..100
    assert lr_factor(1, config) == 0.1 and lr_factor(10, config) == 1.0  # warmup end
    assert lr_factor(11, config) == 1.0 and lr_factor(45, config) == 1.0 and lr_factor(80, config) == 1.0  # stable
    assert abs(lr_factor(81, config) - (1 - 0.95 * 0.05)) < 1e-12  # first decay step
    assert abs(lr_factor(90, config) - (1 - 0.95 * 0.5)) < 1e-12
    assert abs(lr_factor(100, config) - 0.05) < 1e-12  # last step
    steps = [lr_factor(s, config) for s in range(10, 101)]
    assert all(a >= b for a, b in zip(steps, steps[1:]))
    assert lr_factor(1, TrainConfig(total_steps=100)) == lr_factor(1, replace(config, schedule="cosine", warmup_frac=0.05))  # default stays cosine
    assert TrainConfig(total_steps=10).schedule == "cosine"


def checkpoint_without_the_schedule_resumes_as_cosine():
    with tempfile.TemporaryDirectory() as tmp:
        loader, val, config = make_loader(), [make_batch(4, seed=7)], small_run_config("adamw")
        train(make_model(), loader, val, config, Path(tmp), dict(data="fake"))
        saved = torch.load(Path(tmp) / "latest.pt", weights_only=True)
        del saved["train_config"]["schedule"], saved["train_config"]["decay_frac"]  # as saved before wsd
        torch.save(saved, Path(tmp) / "latest.pt")
        train(make_model(), loader, val, config, Path(tmp), dict(data="fake"), resume=True)
        try:
            train(make_model(), loader, val, replace(config, schedule="wsd"), Path(tmp), dict(data="fake"), resume=True)
        except ValueError as e:
            assert "schedule" in str(e), str(e)
            return
        raise AssertionError("a wsd run resumed from a cosine checkpoint")


def bad_train_configs_raise():
    for kw in [dict(optimizer="sgd"), dict(total_steps=1), dict(warmup_frac=1.0), dict(min_lr_frac=1.5),
               dict(micro_batch=0), dict(peak_lr=0), dict(log_every=0), dict(schedule="linear"), dict(decay_frac=0)]:
        try:
            TrainConfig(**{"total_steps": 10, **kw})
        except ValueError:
            continue
        raise AssertionError(f"{kw} was accepted")


def every_parameter_is_in_one_group_with_the_right_decay():
    for layout in LAYOUTS:
        for name in OPTIMIZERS:
            model = make_model(layout)
            config = TrainConfig(total_steps=10, optimizer=name, weight_decay=0.1)
            optimizers = make_optimizers(model, config)
            assert len(optimizers) == (2 if name == "muon" else 1)
            seen = {}  # id -> (decay, optimizer class)
            for optimizer in optimizers:
                for group in optimizer.param_groups:
                    for p in group["params"]:
                        assert id(p) not in seen, "a parameter is in two places"
                        seen[id(p)] = (group["weight_decay"], type(optimizer).__name__)
            assert set(seen) == {id(p) for p in model.parameters()}
            for pname, p in model.named_parameters():  # expected values from the names, written out here
                is_matrix = pname.startswith("blocks.") and p.ndim == 2
                decay, kind = seen[id(p)]
                assert decay == (0.1 if is_matrix else 0.0), (pname, decay)
                assert kind == ("Muon" if is_matrix and name == "muon" else "AdamW"), (pname, kind)
            ffn = [n for n, _ in model.named_parameters() if ".ffn." in n]
            assert len(ffn) == 3 * layout.num_blocks and all(seen[id(dict(model.named_parameters())[n])][0] == 0.1 for n in ffn)
            assert id(model.tok_emb.weight) in seen and seen[id(model.tok_emb.weight)][0] == 0.0
            assert model.out_head.weight is model.tok_emb.weight


# ---- train_step, stage 1: one piece, fp32, no scaler ----

def mean_loss(model, inputs, targets):
    """The full-batch mean cross-entropy, worked out in one fp32 pass."""
    with torch.no_grad():
        return F.cross_entropy(model(inputs).reshape(-1, 50), targets.reshape(-1)).item()


def weights_of(model):
    return [p.detach().clone() for p in model.parameters()]


def moved(before, model):
    return any(not torch.equal(a, p) for a, p in zip(before, model.parameters()))


def s1_returns_float_float_bool():
    out = run_step(make_model(), no_update(), *make_batch())
    assert [type(x) for x in out] == [float, float, bool], f"returned types {[type(x).__name__ for x in out]}"


def s1_loss_is_the_mean_over_every_target():
    inputs, targets = make_batch()  # some targets are id 0, and they count
    model = make_model()
    expected = mean_loss(model, inputs, targets)
    loss, _, _ = run_step(model, no_update(), inputs, targets)
    assert abs(loss - expected) < 1e-5, f"loss {loss}, expected {expected}"


def s1_lr_is_set_on_every_group():
    for name in OPTIMIZERS:
        model = make_model()
        config = TrainConfig(total_steps=10, optimizer=name)
        optimizers = make_optimizers(model, config)
        train_step(model, optimizers, torch.amp.GradScaler("cpu", enabled=False), *make_batch(), config, 0.0123)
        found = [group["lr"] for optimizer in optimizers for group in optimizer.param_groups]
        assert all(lr == 0.0123 for lr in found), f"{name}: passed lr 0.0123, groups have {found}"


def s1_the_new_lr_is_used_in_the_same_step():
    for name in OPTIMIZERS:
        model = make_model()
        before = weights_of(model)
        run_step(model, replace(no_update(), optimizer=name), *make_batch(), lr=0.0)
        assert not moved(before, model), f"{name}: lr was 0 but a weight moved"
        run_step(model, replace(no_update(), optimizer=name), *make_batch(), lr=0.01)
        assert moved(before, model), f"{name}: lr was 0.01 but no weight moved"


def s1_old_gradients_do_not_carry_over():
    inputs, targets = make_batch()
    model = make_model()
    run_step(model, no_update(), inputs, targets)
    first = grads(model)
    run_step(model, no_update(), inputs, targets)  # lr 0: the same weights, so the same gradients
    ratio = global_norm(grads(model)) / global_norm(first)
    assert abs(ratio - 1) < 1e-4, f"the same step run twice: the second gradient is {ratio:.3f} times the first"


def norm_and_clip(name, factor):
    """Returns (true norm, unclipped grads, reported norm, grads) with max_norm = factor * the true norm."""
    inputs, targets = make_batch(4)
    model = make_model()
    config = replace(no_update(), optimizer=name)
    raw = true_grads(model, inputs, targets)
    norm = global_norm(raw)
    _, reported, _ = run_step(model, replace(config, max_norm=norm * factor), inputs, targets)
    return norm, raw, reported, grads(model)


def s1_reported_norm_is_from_before_the_clip():
    for name in OPTIMIZERS:
        for factor in (2.0, 0.5):
            norm, _, reported, _ = norm_and_clip(name, factor)
            assert abs(reported - norm) < 1e-4 * norm, f"{name}, max_norm {norm * factor:.4f}: reported {reported:.4f}, true norm {norm:.4f}"


def s1_no_clip_below_max_norm():
    for name in OPTIMIZERS:
        _, raw, _, now = norm_and_clip(name, 2.0)
        ratio = global_norm(now) / global_norm(raw)
        assert abs(ratio - 1) < 1e-4, f"{name}: the gradients are {ratio:.3f} times the true ones"
        assert all(torch.allclose(a, b, atol=1e-6, rtol=1e-4) for a, b in zip(raw, now) if a is not None), f"{name}: the norm was under max_norm but a gradient changed"


def s1_clipped_gradient_has_length_max_norm():
    for name in OPTIMIZERS:  # "muon" has two optimizers, and still one length over every weight
        norm, _, _, now = norm_and_clip(name, 0.5)
        got = global_norm(now)
        assert abs(got - 0.5 * norm) < 1e-3 * norm, f"{name}: max_norm {0.5 * norm:.4f}, length after the clip {got:.4f}"


def s1_clip_scales_every_gradient_alike():
    for name in OPTIMIZERS:
        _, raw, _, now = norm_and_clip(name, 0.5)
        global_norm(now)  # fails with a clear message if there are no gradients
        ratios = [(b.norm() / a.norm()).item() for a, b in zip(raw, now) if a is not None and a.norm() > 1e-6]
        assert max(ratios) - min(ratios) < 1e-3, f"{name}: gradients were multiplied by between {min(ratios):.3f} and {max(ratios):.3f}"


def s1_bad_gradient_in_fp32_raises():
    for bad in (float("nan"), float("inf")):
        model = make_model()
        model.tok_emb.weight.register_hook(lambda g: g * bad)
        try:
            run_step(model, TrainConfig(total_steps=10, optimizer="adamw"), *make_batch(4), lr=0.01)
        except FloatingPointError as e:
            assert "fp32" in str(e), f"the message does not say fp32: {e}"
        else:
            raise AssertionError(f"a {bad} gradient raised nothing")


def s1_bad_gradient_in_fp32_moves_no_weight():
    for part, get in BAD_WEIGHTS.items():
        model = make_model()
        get(model).register_hook(lambda g: g * float("nan"))
        before = weights_of(model)
        try:
            run_step(model, TrainConfig(total_steps=10, optimizer="muon"), *make_batch(4), lr=0.01)
        except FloatingPointError:
            pass
        assert not moved(before, model), f"bad gradient in {part}: a weight moved before the error"


# ---- stage 2: micro-batches ----

def rows_per_piece(micro, rows=6):
    model = make_model()
    seen = []
    model.register_forward_hook(lambda m, args, out: seen.append(args[0].shape[0]))
    run_step(model, no_update(micro_batch=micro), *make_batch(rows))
    return seen


def s2_no_micro_batch_is_one_piece():
    assert rows_per_piece(None) == [6], f"micro_batch=None on 6 rows ran pieces of {rows_per_piece(None)}"


def s2_even_split():
    for micro, expected in ((1, [1] * 6), (2, [2, 2, 2]), (3, [3, 3]), (6, [6])):
        assert rows_per_piece(micro) == expected, f"micro_batch={micro} on 6 rows ran pieces of {rows_per_piece(micro)}"


def s2_uneven_split_has_a_short_last_piece():
    for micro, expected in ((4, [4, 2]), (5, [5, 1])):
        assert rows_per_piece(micro) == expected, f"micro_batch={micro} on 6 rows ran pieces of {rows_per_piece(micro)}"


def s2_micro_batch_larger_than_the_batch():
    assert rows_per_piece(10) == [6], f"micro_batch=10 on 6 rows ran pieces of {rows_per_piece(10)}"


def loss_matches(micro):
    inputs, targets = make_batch()
    model = make_model()
    expected = mean_loss(model, inputs, targets)
    loss, _, _ = run_step(model, no_update(micro_batch=micro), inputs, targets)
    assert abs(loss - expected) < 1e-5, f"micro_batch={micro}: loss {loss}, full-batch mean {expected}"


def gradients_match(micro):
    inputs, targets = make_batch()
    for layout in LAYOUTS:
        model = make_model(layout)
        full = true_grads(model, inputs, targets)
        run_step(model, no_update(micro_batch=micro), inputs, targets)
        now = grads(model)
        ratio = global_norm(now) / global_norm(full)
        assert all(torch.allclose(a, b, atol=3e-5, rtol=1e-4) for a, b in zip(full, now) if a is not None), \
            f"layout {layout.layout}, micro_batch={micro}: not the full-batch gradient (its length is {ratio:.3f} times the full-batch one)"


def s2_loss_is_the_full_batch_mean_even_split():
    loss_matches(1), loss_matches(2)


def s2_loss_is_the_full_batch_mean_uneven_split():
    loss_matches(4)


def s2_gradients_are_the_full_batch_ones_even_split():
    gradients_match(1), gradients_match(2)


def s2_gradients_are_the_full_batch_ones_uneven_split():
    gradients_match(4)


def s2_returns_float_float_bool():
    out = run_step(make_model(), no_update(micro_batch=2), *make_batch())
    assert [type(x) for x in out] == [float, float, bool], f"returned types {[type(x).__name__ for x in out]}"


def s2_one_optimizer_step_per_batch():
    model = make_model()
    config = TrainConfig(total_steps=10, optimizer="muon", micro_batch=2)
    optimizers = make_optimizers(model, config)
    steps = [0] * len(optimizers)
    for i, optimizer in enumerate(optimizers):
        def count(*_, i=i):
            steps[i] += 1
        optimizer.register_step_post_hook(count)
    train_step(model, optimizers, torch.amp.GradScaler("cpu", enabled=False), *make_batch(), config, 0.01)
    assert steps == [1, 1], f"3 pieces: Muon stepped {steps[0]} times, AdamW {steps[1]}"


# ---- stage 3: fp16 forward, fp32 loss ----

def forward_dtypes(fp16):
    model = make_model()
    seen = set()
    model.blocks[0].ffn.W_up.register_forward_hook(lambda m, args, out: seen.add(out.dtype))
    run_step(model, no_update(fp16=fp16), *make_batch(), scaler=cpu_scaler() if fp16 else None)
    return seen


def cpu_scaler(scale=1024.0, **kw):
    return torch.amp.GradScaler("cpu", init_scale=scale, **kw)


def s3_fp16_on_runs_the_model_in_fp16():
    assert forward_dtypes(True) == {torch.float16}, f"fp16=True ran the model in {forward_dtypes(True)}"


def s3_fp16_off_runs_the_model_in_fp32():
    assert forward_dtypes(False) == {torch.float32}, f"fp16=False ran the model in {forward_dtypes(False)}"


def s3_weights_and_gradients_stay_fp32():
    model = make_model()
    run_step(model, no_update(fp16=True), *make_batch(), scaler=cpu_scaler())
    found = {t.dtype for p in model.parameters() for t in (p, p.grad) if t is not None}
    assert found == {torch.float32}, f"weights and gradients have dtypes {found}"


def s3_loss_is_computed_in_fp32():
    inputs, targets = make_batch(16)
    model = make_model()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
        logits = model(inputs)
    expected = F.cross_entropy(logits.float().reshape(-1, 50), targets.reshape(-1)).item()
    loss, _, _ = run_step(model, no_update(fp16=True), inputs, targets, scaler=cpu_scaler())
    assert abs(loss - expected) < 1e-5, f"loss {loss}, the same logits in fp32 give {expected}"


# ---- stage 4: the loss scaler ----

def s4_backward_runs_on_the_scaled_loss():
    model = make_model()
    weight, arriving = model.blocks[0].ffn.W_up.weight, []
    weight.register_hook(lambda g: arriving.append(g.detach().clone()))
    names = [n for n, _ in model.named_parameters()]
    plain = true_grads(model, *make_batch())[names.index("blocks.0.ffn.W_up.weight")].norm()
    arriving.clear()
    run_step(model, no_update(fp16=True), *make_batch(), scaler=cpu_scaler())
    assert arriving, "no gradient reached the weights: backward did not run"
    ratio = (arriving.pop().norm() / plain).item()
    assert abs(ratio / 1024 - 1) < 0.05, f"the loss scale is 1024, but backward gave gradients {ratio:.1f} times the true ones"


def true_norm_and_fp16_norm(name, device="cpu", **kw):
    inputs, targets = make_batch(4)
    norm32 = global_norm(true_grads(make_model(), inputs, targets))
    model = make_model().to(device)
    scaler = torch.amp.GradScaler(device, init_scale=1024.0)
    loss, norm16, skipped = run_step(model, replace(no_update(fp16=True), optimizer=name, **kw), inputs.to(device), targets.to(device), scaler=scaler)
    assert not skipped and math.isfinite(loss), f"{name}: skipped {skipped}, loss {loss}"
    return norm32, norm16, global_norm([None if g is None else g.cpu() for g in grads(model)])


def s4_reported_norm_is_unscaled():
    for name in OPTIMIZERS:
        norm32, norm16, _ = true_norm_and_fp16_norm(name)
        assert abs(norm16 - norm32) < 0.1 * norm32, f"{name}: reported {norm16:.4f}, true norm {norm32:.4f}"


def s4_clip_acts_on_the_unscaled_gradients():
    for name in OPTIMIZERS:
        norm32, _, _ = true_norm_and_fp16_norm(name)
        _, _, left = true_norm_and_fp16_norm(name, max_norm=2 * norm32)  # above the true norm, far below the scaled one
        assert abs(left - norm32) < 0.1 * norm32, f"{name}: true norm {norm32:.4f}, max_norm {2 * norm32:.4f}, but the gradients ended at {left:.4f}"


def s4_works_with_micro_batches():
    norm32, norm16, _ = true_norm_and_fp16_norm("muon", micro_batch=3)  # 4 rows: pieces of 3 and 1
    assert abs(norm16 - norm32) < 0.1 * norm32, f"reported {norm16:.4f}, true norm {norm32:.4f}"


def s4_fp16_on_mps():
    norm32, norm16, _ = true_norm_and_fp16_norm("adamw", device="mps")
    assert abs(norm16 - norm32) < 0.1 * norm32, f"reported {norm16:.4f}, true norm {norm32:.4f}"


# ---- stage 5: step or skip together, then update ----

BAD_WEIGHTS = {"a Muon weight": lambda m: m.blocks[0].ffn.W_up.weight, "an AdamW weight": lambda m: m.tok_emb.weight}


def bad_step(part):
    """One fp16 step with an infinite gradient in one weight. Returns (model, weights before, skipped, scaler, hook)."""
    model = make_model()
    config = TrainConfig(total_steps=10, optimizer="muon", fp16=True)
    scaler = cpu_scaler()
    hook = BAD_WEIGHTS[part](model).register_hook(lambda g: g * float("inf"))
    before = weights_of(model)
    optimizers = make_optimizers(model, config)
    _, _, skipped = train_step(model, optimizers, scaler, *make_batch(4), config, 0.01)
    return model, before, skipped, scaler, hook


def check_skip(part):
    model, before, skipped, _, _ = bad_step(part)
    assert skipped is True, f"infinite gradient in {part}: skipped is {skipped!r}"
    for name, a, p in zip([n for n, _ in model.named_parameters()], before, model.parameters()):
        assert torch.equal(a, p), f"infinite gradient in {part}: {name} moved"


def s5_bad_muon_gradient_skips_both_optimizers():
    check_skip("a Muon weight")


def s5_bad_adamw_gradient_skips_both_optimizers():
    check_skip("an AdamW weight")


def s5_scale_halves_after_a_skip():
    for part in BAD_WEIGHTS:
        scale = bad_step(part)[3].get_scale()
        assert scale == 512.0, f"infinite gradient in {part}: the scale went from 1024 to {scale}, not 512"


def s5_scale_is_updated_once_after_a_good_step():
    scaler = cpu_scaler(growth_interval=1)  # doubles after every good update
    run_step(make_model(), replace(no_update(fp16=True), optimizer="muon"), *make_batch(4), scaler=scaler)
    assert scaler.get_scale() == 2048.0, f"one good step took the scale from 1024 to {scaler.get_scale()}, not 2048"


def s5_the_next_good_step_works():
    for part in BAD_WEIGHTS:
        model, before, _, scaler, hook = bad_step(part)
        hook.remove()
        config = TrainConfig(total_steps=10, optimizer="muon", fp16=True)
        _, norm, skipped = train_step(model, make_optimizers(model, config), scaler, *make_batch(4), config, 0.01)
        assert skipped is False and math.isfinite(norm), f"after a skip: skipped {skipped!r}, norm {norm}"
        assert moved(before, model), "after a skip, a good step moved no weight"


# ---- make_optimizers, and the whole training loop ----

def muon_updates_have_similar_singular_values():
    model = make_model()
    config = TrainConfig(total_steps=10, optimizer="muon", weight_decay=0.0)
    optimizers = make_optimizers(model, config)
    weight = model.blocks[0].ffn.W_up.weight  # 48 x 32
    before = weight.detach().clone()
    g = torch.Generator().manual_seed(3)
    u, _ = torch.linalg.qr(torch.randn(48, 32, generator=g))
    v, _ = torch.linalg.qr(torch.randn(32, 32, generator=g))
    weight.grad = u @ torch.diag(torch.linspace(1.0, 0.05, 32)) @ v.T  # raw singular values: 20 times apart
    optimizers[0].step()
    s = torch.linalg.svdvals(before - weight.detach())
    assert s.max() / s.min() < 2.0, (s.max().item(), s.min().item())
    raw = torch.linalg.svdvals(weight.grad)
    assert raw.max() / raw.min() > 15


def loss_on_one_repeated_batch_falls_below_a_tenth():
    inputs, targets = make_batch(4)
    for name in OPTIMIZERS:
        model = make_model(std=0.02)
        config = TrainConfig(total_steps=150, optimizer=name, peak_lr=1e-2, warmup_frac=0.1)
        optimizers = make_optimizers(model, config)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        for step in range(1, 151):
            loss, _, _ = train_step(model, optimizers, scaler, inputs, targets, config, config.peak_lr * lr_factor(step, config))
        assert loss < 0.1, (name, loss)


def evaluate_leaves_the_model_in_train_mode():
    model = make_model()
    model.train()
    batches = [make_batch(4, seed=s) for s in (5, 6)]
    first = evaluate(model, batches, fp16=False)
    assert model.training and first == evaluate(model, batches, fp16=False)
    assert all(p.grad is None for p in model.parameters())
    inputs, targets = torch.cat([b[0] for b in batches]), torch.cat([b[1] for b in batches])
    with torch.no_grad():
        expected = F.cross_entropy(model(inputs).reshape(-1, 50), targets.reshape(-1)).item()
    assert abs(first - expected) < 1e-5


def small_run_config(name, **kw):
    return TrainConfig(total_steps=12, optimizer=name, peak_lr=1e-2, eval_every=6, log_every=3, save_every=4, **kw)


def read_log(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def interrupted_after(calls):
    """Wrap train_step so that Ctrl-C arrives during step number `calls`."""
    real, count = train_module.train_step, [0]

    def wrapper(*args):
        result = real(*args)
        count[0] += 1
        if count[0] == calls:
            signal.raise_signal(signal.SIGINT)
        return result

    return real, wrapper


def run_interrupted_and_resumed(name, tmp, stale_line=False):
    loader, val = make_loader(), [make_batch(4, seed=7)]
    settings = dict(data="fake")
    whole = make_model(seed=1)
    train(whole, loader, val, small_run_config(name), tmp / "whole", settings)
    real, train_module.train_step = interrupted_after(7)
    try:
        first = make_model(seed=1)
        reached = train(first, loader, val, small_run_config(name), tmp / "split", settings)
    finally:
        train_module.train_step = real
    assert reached == 7 and torch.load(tmp / "split" / "latest.pt", weights_only=True)["step"] == 7
    if stale_line:
        with open(tmp / "split" / "log.jsonl", "a") as f:
            f.write(json.dumps({"step": 9, "train_loss": 123.0}) + "\n")
    second = make_model(seed=5)  # a different start: everything must come from the checkpoint
    assert train(second, loader, val, small_run_config(name), tmp / "split", settings, resume=True) == 12
    return whole, second, read_log(tmp / "whole" / "log.jsonl"), read_log(tmp / "split" / "log.jsonl")


def grad_parts_add_up_to_the_true_norm():
    inputs, targets = make_batch(4)
    for layout in LAYOUTS:
        model = make_model(layout)
        true = true_grads(model, inputs, targets)
        norm = global_norm(true)
        for max_norm in (2 * norm, 0.5 * norm):  # not clipped, clipped
            _, reported, _ = run_step(model, replace(no_update(), max_norm=max_norm), inputs, targets)
            parts = grad_norms_by_part(model, reported, max_norm)
            assert set(parts) == {"embed", "final_norm"} | {f"{i}.{kind}" for i in range(4) for kind in ("attn", "ffn")}, parts
            total = math.sqrt(sum(x**2 for x in parts.values()))
            assert abs(total - norm) < 1e-2 * norm, f"max_norm {max_norm:.3f}: the parts add up to {total:.4f}, true norm {norm:.4f}"
            ffn = global_norm([g for (n, _), g in zip(model.named_parameters(), true) if n.startswith(("blocks.2.ffn", "blocks.2.norm2"))])
            assert abs(parts["2.ffn"] - ffn) < 1e-2 * ffn, (parts["2.ffn"], ffn)


def every_log_line_has_the_grad_parts():
    with tempfile.TemporaryDirectory() as tmp:
        _, _, log, _ = run_interrupted_and_resumed("adamw", Path(tmp))
        assert "grad_parts" not in log[0] and all(row["grad_parts"]["embed"] > 0 for row in log[1:])


def interrupted_and_resumed_run_matches_the_uninterrupted_one():
    for name in OPTIMIZERS:
        with tempfile.TemporaryDirectory() as tmp:
            whole, second, log_a, log_b = run_interrupted_and_resumed(name, Path(tmp))
            for (na, a), (nb, b) in zip(whole.named_parameters(), second.named_parameters()):
                assert torch.equal(a, b), (name, na)
            assert [r["step"] for r in log_a] == [0, 3, 6, 9, 12]
            for ra, rb in zip(log_a, log_b):
                for key in ("step", "train_loss", "val_loss", "lr", "grad_norm", "grad_parts", "clipped", "tokens_seen"):
                    assert ra.get(key) == rb.get(key), (name, ra["step"], key, ra.get(key), rb.get(key))
            assert len(log_a) == len(log_b)


def log_has_no_repeated_steps_after_a_resume():
    with tempfile.TemporaryDirectory() as tmp:
        _, _, log_a, log_b = run_interrupted_and_resumed("adamw", Path(tmp), stale_line=True)  # the stale step 9 is dropped
        steps = [r["step"] for r in log_b]
        assert steps == [0, 3, 6, 9, 12] and all(r.get("train_loss") != 123.0 for r in log_b)


def resuming_with_a_changed_setting_raises():
    with tempfile.TemporaryDirectory() as tmp:
        loader, val = make_loader(), [make_batch(4, seed=7)]
        config = small_run_config("muon")
        train(make_model(), loader, val, config, Path(tmp), dict(data="fake", batch=4))
        cases = [
            ("peak_lr", make_model(), TrainConfig(**{**config.__dict__, "peak_lr": 2e-2}), dict(data="fake", batch=4)),
            ("optimizer", make_model(), TrainConfig(**{**config.__dict__, "optimizer": "adamw"}), dict(data="fake", batch=4)),
            ("d_ff", make_model(ModelConfig(layout="KKKG", **{**SMALL, "d_ff": 64})), config, dict(data="fake", batch=4)),
            ("batch", make_model(), config, dict(data="fake", batch=8)),
        ]
        for setting, model, cfg, data in cases:
            try:
                train(model, loader, val, cfg, Path(tmp), data, resume=True)
            except ValueError as e:
                assert setting in str(e), (setting, str(e))
                continue
            raise AssertionError(f"a changed {setting} was accepted")
        train(make_model(seed=9), loader, val, config, Path(tmp), dict(data="fake", batch=4), resume=True)  # unchanged: fine
        try:  # a fresh run does not overwrite a checkpoint
            train(make_model(), loader, val, config, Path(tmp), dict(data="fake", batch=4))
        except FileExistsError:
            return
        raise AssertionError("a checkpoint was overwritten")


def data_ending_early_saves_and_raises():
    with tempfile.TemporaryDirectory() as tmp:
        loader = make_loader(count=5)
        try:
            train(make_model(), loader, [make_batch(4, seed=7)], small_run_config("adamw"), Path(tmp), dict(data="fake"))
        except RuntimeError as e:
            assert "step 5" in str(e)
            assert torch.load(Path(tmp) / "latest.pt", weights_only=True)["step"] == 5
            return
        raise AssertionError("no error")


def keyboard_interrupt_while_waiting_saves_a_checkpoint():
    with tempfile.TemporaryDirectory() as tmp:
        real = train_module.prefetch

        def interrupting(batches):
            for i, batch in enumerate(batches):
                if i == 5:
                    raise KeyboardInterrupt
                yield batch

        train_module.prefetch = interrupting
        try:
            reached = train(make_model(), make_loader(), [make_batch(4, seed=7)], small_run_config("adamw"), Path(tmp), dict(data="fake"))
        finally:
            train_module.prefetch = real
        assert reached == 5 and torch.load(Path(tmp) / "latest.pt", weights_only=True)["step"] == 5


def loss_and_grads_with_chunk(chunk):
    config = ModelConfig(layout="KKKG", **{**SMALL, "context_length": 40, "kda_chunk": chunk})
    model = make_model(config)
    inputs, targets = make_batch(3, 40)
    loss = F.cross_entropy(model(inputs).reshape(-1, 50), targets.reshape(-1))
    loss.backward()
    return loss.item(), grads(model)


def kda_chunk_changes_speed_not_results():
    loss, base = loss_and_grads_with_chunk(8)
    for chunk in (2, 16, 32, 64):  # 40 tokens: chunk 16 pads to 48, 32 and 64 to one chunk
        other_loss, other = loss_and_grads_with_chunk(chunk)
        assert abs(loss - other_loss) < 1e-5, f"chunk {chunk}: loss {other_loss} against {loss}"
        for (name, _), a, b in zip(make_model().named_parameters(), base, other):
            assert (a - b).abs().max() < 1e-4 * max(1.0, a.abs().max().item()), f"chunk {chunk}: gradient of {name} differs"


def kda_chunk_must_be_a_power_of_two():
    for bad in (0, 1, 48):
        try:
            ModelConfig(**{**SMALL, "kda_chunk": bad})
        except ValueError:
            continue
        raise AssertionError(f"kda_chunk {bad} was accepted")


def resuming_with_another_kda_chunk_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        loader, val, config = make_loader(), [make_batch(4, seed=7)], small_run_config("adamw")
        train(make_model(), loader, val, config, Path(tmp), dict(data="fake"))
        try:
            train(make_model(replace(SMALL_HYBRID, kda_chunk=16)), loader, val, config, Path(tmp), dict(data="fake"), resume=True)
        except ValueError as e:
            assert "kda_chunk" in str(e), str(e)
            return
        raise AssertionError("a changed kda_chunk was accepted")


def write_parquet(folder, name, documents):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.table({"text": documents}), Path(folder) / name)


def local_data_is_recorded_and_used():
    texts = [f"Once upon a time there was a small dog called number {i}. It liked to run." for i in range(300)]
    real = train_module.HERE
    with tempfile.TemporaryDirectory() as tmp:
        write_parquet(tmp, "train-00000-of-00001.parquet", texts)
        train_module.HERE = Path(tmp)  # the validation cache goes here, not into runs/
        try:
            tokenizer = MyTokenizer.load(real / "tokenizer.json")
            loader, _, settings = build_data("tinystories", tokenizer, 2, 8, 0, local_data=tmp)
            inputs, targets = next(loader.batches())
        finally:
            train_module.HERE = real
    assert settings["tinystories_local"] is True and settings["fineweb_local"] is False, settings
    assert inputs.shape == (2, 8) and (inputs[:, 1:] == targets[:, :-1]).all()


def local_data_needs_parquet_files():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            build_data("tinystories", MyTokenizer.load(train_module.HERE / "tokenizer.json"), 2, 8, 0, local_data=tmp)
        except SystemExit as e:
            assert "train-*.parquet" in str(e), str(e)
            return
        raise AssertionError("an empty folder was accepted")


def checkpoint_without_the_local_flag_resumes_only_as_not_local():
    with tempfile.TemporaryDirectory() as tmp:
        loader, val, config = make_loader(), [make_batch(4, seed=7)], small_run_config("adamw")
        train(make_model(), loader, val, config, Path(tmp), dict(data="fake", fineweb_local=False))  # as saved before --local-data
        train(make_model(), loader, val, config, Path(tmp), dict(data="fake", fineweb_local=False, tinystories_local=False), resume=True)
        try:
            train(make_model(), loader, val, config, Path(tmp), dict(data="fake", fineweb_local=False, tinystories_local=True), resume=True)
        except ValueError as e:
            assert "tinystories_local" in str(e), str(e)
            return
        raise AssertionError("a run on local data resumed from a streamed one")


def save_and_eval_every_are_used():
    with tempfile.TemporaryDirectory() as tmp:
        config = TrainConfig(total_steps=10, optimizer="adamw", eval_every=5, log_every=10, save_every=3)
        saved = []
        real = train_module.save_checkpoint
        train_module.save_checkpoint = lambda *a, **kw: (saved.append(a[4]), real(*a, **kw))
        try:
            train(make_model(), make_loader(), [make_batch(4, seed=7)], config, Path(tmp), dict(data="fake"))
        finally:
            train_module.save_checkpoint = real
        assert saved == [3, 6, 9, 10], saved
        assert [r["step"] for r in read_log(Path(tmp) / "log.jsonl") if "val_loss" in r] == [0, 5, 10]
    assert TrainConfig(total_steps=2).save_every == 200 and TrainConfig(total_steps=2).eval_every == 200


GROUPS = {
    "config": [lr_factor_matches_hand_values, wsd_schedule_has_warmup_stable_and_decay, bad_train_configs_raise],
    "optimizers": [every_parameter_is_in_one_group_with_the_right_decay, muon_updates_have_similar_singular_values],
    "stage1": [
        s1_returns_float_float_bool, s1_loss_is_the_mean_over_every_target, s1_lr_is_set_on_every_group,
        s1_the_new_lr_is_used_in_the_same_step, s1_old_gradients_do_not_carry_over, s1_reported_norm_is_from_before_the_clip,
        s1_no_clip_below_max_norm, s1_clipped_gradient_has_length_max_norm, s1_clip_scales_every_gradient_alike,
        s1_bad_gradient_in_fp32_raises, s1_bad_gradient_in_fp32_moves_no_weight, loss_on_one_repeated_batch_falls_below_a_tenth,
    ],
    "stage2": [
        s2_no_micro_batch_is_one_piece, s2_even_split, s2_uneven_split_has_a_short_last_piece, s2_micro_batch_larger_than_the_batch,
        s2_loss_is_the_full_batch_mean_even_split, s2_loss_is_the_full_batch_mean_uneven_split,
        s2_gradients_are_the_full_batch_ones_even_split, s2_gradients_are_the_full_batch_ones_uneven_split,
        s2_returns_float_float_bool, s2_one_optimizer_step_per_batch,
    ],
    "stage3": [
        s3_fp16_on_runs_the_model_in_fp16, s3_fp16_off_runs_the_model_in_fp32, s3_weights_and_gradients_stay_fp32,
        s3_loss_is_computed_in_fp32,
    ],
    "stage4": [
        s4_backward_runs_on_the_scaled_loss, s4_reported_norm_is_unscaled, s4_clip_acts_on_the_unscaled_gradients,
        s4_works_with_micro_batches, *([s4_fp16_on_mps] if HAS_MPS else []),
    ],
    "stage5": [
        s5_bad_muon_gradient_skips_both_optimizers, s5_bad_adamw_gradient_skips_both_optimizers, s5_scale_halves_after_a_skip,
        s5_scale_is_updated_once_after_a_good_step, s5_the_next_good_step_works,
    ],
    "options": [
        kda_chunk_changes_speed_not_results, kda_chunk_must_be_a_power_of_two, resuming_with_another_kda_chunk_is_refused,
        local_data_is_recorded_and_used, local_data_needs_parquet_files,
        checkpoint_without_the_local_flag_resumes_only_as_not_local, checkpoint_without_the_schedule_resumes_as_cosine, save_and_eval_every_are_used,
    ],
    "loop": [
        evaluate_leaves_the_model_in_train_mode, grad_parts_add_up_to_the_true_norm, every_log_line_has_the_grad_parts,
        interrupted_and_resumed_run_matches_the_uninterrupted_one,
        log_has_no_repeated_steps_after_a_resume, resuming_with_a_changed_setting_raises, data_ending_early_saves_and_raises,
        keyboard_interrupt_while_waiting_saves_a_checkpoint,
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
                with contextlib.redirect_stdout(io.StringIO()) as printed:  # train() prints its log lines
                    check()
            except Exception as e:
                print(f"  FAIL  {check.__name__}\n          {type(e).__name__}: {e}")
                if total == 1:  # one check on its own: show what it printed and where it failed
                    print(printed.getvalue())
                    traceback.print_exc()
            else:
                passed += 1
                print(f"  ok    {check.__name__}")
    print(f"\n{passed}/{total} passed")


if __name__ == "__main__":
    main(sys.argv[1:])
