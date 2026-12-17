"""Checks for train.py. Run: uv run --no-sync python test_train.py"""

import contextlib
import io
import json
import math
import signal
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

import train as train_module
from model import ModelConfig, ModelConstructor
from train import TrainConfig, evaluate, lr_factor, make_optimizers, train, train_step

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


def global_norm(tensors):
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


def bad_train_configs_raise():
    for kw in [dict(optimizer="sgd"), dict(total_steps=1), dict(warmup_frac=1.0), dict(min_lr_frac=1.5),
               dict(micro_batch=0), dict(peak_lr=0), dict(log_every=0)]:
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


def micro_batched_gradients_equal_full_batch_gradients():
    inputs, targets = make_batch(6)
    assert (targets == 0).any()
    for layout in LAYOUTS:
        model = make_model(layout)
        run_step(model, no_update(), inputs, targets)
        full = grads(model)
        for micro in (1, 2, 4):  # 4 leaves a short last piece of 2 rows
            run_step(model, no_update(micro_batch=micro), inputs, targets)
            for a, b in zip(full, grads(model)):
                assert torch.allclose(a, b, atol=3e-5, rtol=1e-4), (layout.layout, micro)  # fp32 summation order


def reported_loss_is_the_plain_mean_cross_entropy():
    inputs, targets = make_batch(6)
    for micro in (None, 4):
        model = make_model()
        with torch.no_grad():
            logits = model(inputs)
        expected = F.cross_entropy(logits.reshape(-1, 50), targets.reshape(-1)).item()
        loss, _, skipped = run_step(model, no_update(micro_batch=micro), inputs, targets)
        assert not skipped and abs(loss - expected) < 1e-5, (micro, loss, expected)


def clipping_acts_only_above_max_norm():
    inputs, targets = make_batch(4)
    model = make_model()
    _, norm, _ = run_step(model, no_update(), inputs, targets)
    raw = grads(model)
    assert abs(global_norm(raw) - norm) < 1e-4 * norm
    for factor, clipped in ((2.0, False), (0.5, True)):
        config = TrainConfig(total_steps=10, optimizer="adamw", max_norm=norm * factor)
        _, reported, _ = run_step(model, config, inputs, targets)
        assert abs(reported - norm) < 1e-4 * norm  # the norm before clipping, whatever the limit
        now = grads(model)
        if clipped:
            assert abs(global_norm(now) - 0.5 * norm) < 1e-3 * norm
            assert all(torch.allclose(a * 0.5, b, atol=1e-6, rtol=1e-3) for a, b in zip(raw, now))
        else:
            assert all(torch.equal(a, b) for a, b in zip(raw, now))


def fp16_on_mps_reports_the_true_grad_norm():
    inputs, targets = make_batch(4)
    cpu = make_model()
    _, norm32, _ = run_step(cpu, no_update(), inputs, targets)
    gpu = make_model().to("mps")
    config = no_update(fp16=True)
    scaler = torch.amp.GradScaler("mps", init_scale=1024.0)
    loss, norm16, skipped = run_step(gpu, config, inputs.to("mps"), targets.to("mps"), scaler=scaler)
    assert not skipped and math.isfinite(loss)
    assert abs(norm16 - norm32) < 0.1 * norm32, (norm16, norm32)  # still scaled by 1024 if not unscaled


def one_bad_optimizer_skips_both():
    inputs, targets = make_batch(4)
    for bad in ("matrix", "embedding"):  # the bad gradient is in the Muon group, then in the AdamW group
        model = make_model()
        config = TrainConfig(total_steps=10, optimizer="muon", fp16=True)
        scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
        target = model.blocks[0].ffn.W_up.weight if bad == "matrix" else model.tok_emb.weight
        hook = target.register_hook(lambda g: g * float("inf"))
        before = [p.detach().clone() for p in model.parameters()]
        _, _, skipped = train_step(model, make_optimizers(model, config), scaler, inputs, targets, config, 0.01)
        assert skipped, bad
        assert all(torch.equal(a, p) for a, p in zip(before, model.parameters())), "a weight moved"
        assert scaler.get_scale() < 1024.0, "the loss scale did not drop"
        hook.remove()  # the same step without the bad gradient does move the weights
        _, _, skipped = train_step(model, make_optimizers(model, config), scaler, inputs, targets, config, 0.01)
        assert not skipped and any(not torch.equal(a, p) for a, p in zip(before, model.parameters()))


def a_bad_gradient_in_fp32_raises():
    inputs, targets = make_batch(4)
    model = make_model()
    model.tok_emb.weight.register_hook(lambda g: g * float("nan"))
    try:
        run_step(model, TrainConfig(total_steps=10, optimizer="adamw"), inputs, targets, lr=0.01)
    except FloatingPointError as e:
        assert "fp32" in str(e)
        return
    raise AssertionError("no error")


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


def interrupted_and_resumed_run_matches_the_uninterrupted_one():
    for name in OPTIMIZERS:
        with tempfile.TemporaryDirectory() as tmp:
            whole, second, log_a, log_b = run_interrupted_and_resumed(name, Path(tmp))
            for (na, a), (nb, b) in zip(whole.named_parameters(), second.named_parameters()):
                assert torch.equal(a, b), (name, na)
            assert [r["step"] for r in log_a] == [0, 3, 6, 9, 12]
            for ra, rb in zip(log_a, log_b):
                for key in ("step", "train_loss", "val_loss", "lr", "grad_norm", "clipped", "tokens_seen"):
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


CHECKS = [
    lr_factor_matches_hand_values,
    bad_train_configs_raise,
    every_parameter_is_in_one_group_with_the_right_decay,
    micro_batched_gradients_equal_full_batch_gradients,
    reported_loss_is_the_plain_mean_cross_entropy,
    clipping_acts_only_above_max_norm,
    one_bad_optimizer_skips_both,
    a_bad_gradient_in_fp32_raises,
    muon_updates_have_similar_singular_values,
    loss_on_one_repeated_batch_falls_below_a_tenth,
    evaluate_leaves_the_model_in_train_mode,
    interrupted_and_resumed_run_matches_the_uninterrupted_one,
    log_has_no_repeated_steps_after_a_resume,
    resuming_with_a_changed_setting_raises,
    data_ending_early_saves_and_raises,
    keyboard_interrupt_while_waiting_saves_a_checkpoint,
]
if HAS_MPS:
    CHECKS.append(fp16_on_mps_reports_the_true_grad_norm)
else:
    print("note: MPS not available, skipping the fp16 grad norm check")

if __name__ == "__main__":
    passed = 0
    for check in CHECKS:
        try:
            with contextlib.redirect_stdout(io.StringIO()):  # train() prints its log lines
                check()
        except Exception as e:
            print(f"FAIL  {check.__name__}: {type(e).__name__} {e}")
        else:
            passed += 1
            print(f"ok    {check.__name__}")
    print(f"{passed}/{len(CHECKS)} passed")
