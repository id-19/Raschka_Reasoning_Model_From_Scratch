"""Pre-flight checks to run just before a long train.py run. Same choices as train.py:

uv run --no-sync python preflight.py --model hybrid --data fineweb --steps 20000 --batch 8 --context 256

The model, optimizers and data come from train.py's own functions, and the checks run on train.py's real
train_step, evaluate, lr_factor, make_optimizers and build_data. One line per check: PASS, FAIL or SKIP.
Exit code 1 if anything fails. Nothing is saved: no checkpoint, no log. Tests: python -m tests.test_preflight
"""
import argparse
import itertools
import math
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
import torch.nn.functional as F

import train as T  # always called as T.train_step, T.lr_factor, ...: the checks use whatever train.py has
from kda_kernels import IMPLS, set_kda_impl
from model import HYBRID, VANILLA, ModelConstructor
from tokenizer import MyTokenizer

HERE = Path(__file__).resolve().parent

# Limits. Every one is a judgement or a measured rounding level, so each has a name.
INIT_STD = 0.02  # chosen sizes, written here on purpose and not read from model.py
O_NORM_INIT = 0.05
STD_SIGMAS = 5  # a weight matrix with n entries has std 0.02 +- 0.02/sqrt(2n); allow this many of those
RESIDUAL_LIMIT = 4.0  # residual stream RMS after the last block / embedding RMS, at step 0
BATCHES = 10  # batches looked at for the data checks
STEP_ROWS, STEP_CONTEXT = 4, 128  # rows and context for the checks that run the model, capped by the user's settings
LOGIT_TOL = 1e-5  # absolute: the largest logit change that counts as rounding (fp32)
ORDER_MIN_CHANGE = 1e-4  # healthy real models measure about 2e-3; with RoPE removed the change is rounding, about 1e-7; relative change of the GQA output at the last position when two earlier tokens swap
LN_VOCAB_TOL = 0.5  # first loss within this of ln(vocab)
LOSS_TOL = 1e-4  # relative: two ways of working out the same loss
GRAD_TOL = 1e-3  # relative to the whole gradient norm: two ways of working out the same gradient
GRAD_MAX = 100.0  # largest sensible gradient entry
FP16_LOSS_TOL = 1e-2  # relative: fp16 against fp32 loss
FP16_NORM_TOL = 0.1  # relative: fp16 against fp32 gradient norm (a loss scale left in would be 65536 times off)
CLIP_SLACK = 1e-4  # relative: rounding allowed on "norm after clipping <= max_norm"
UPDATE_LR_LIMIT = 1.1  # a weight tensor's update RMS may be at most this times the lr
LR_TOL = 1e-6  # relative, learning rate schedule
SHORT_STEPS = 20  # the short run: schedule, step-size stability, moved weights
STEP_RATIO = 10.0  # update RMS / lr may stay within this factor of its first value
MOVED_AFTER = 5  # steps after which no weight tensor may be exactly where it started


class Fail(Exception):
    pass


class Skip(Exception):
    pass


def need(ok: bool, message: str) -> None:
    if not ok:
        raise Fail(message)


@dataclass
class Setup:
    model_config: object
    config: T.TrainConfig
    device: torch.device
    seed: int
    batch: int
    context: int
    first_batches: list  # the first batches of the training data, on the CPU
    val_batches: list
    cache: dict = field(default_factory=dict)

    @property
    def rows(self) -> int:
        return min(self.batch, STEP_ROWS)

    @property
    def length(self) -> int:
        return min(self.context, STEP_CONTEXT)


# ---- building things: all from the same start ----

def build_model(s: Setup) -> ModelConstructor:
    torch.manual_seed(s.seed)
    return ModelConstructor(s.model_config).to(s.device)


def fresh(s: Setup, config: T.TrainConfig | None = None):
    """A new model from the same start, with its optimizers and loss scaler, built as train() builds them."""
    config = config or s.config
    model = build_model(s)
    model.train()
    optimizers = T.make_optimizers(model, config)
    scaler = torch.amp.GradScaler(s.device.type, enabled=config.fp16)
    return model, optimizers, scaler


def small(s: Setup, i: int = 0):
    """Batch i cut down to rows x length, on the device."""
    inputs, targets = s.first_batches[i % len(s.first_batches)]
    return inputs[: s.rows, : s.length].to(s.device), targets[: s.rows, : s.length].to(s.device)


def step_once(s: Setup, config: T.TrainConfig, lr: float, i: int = 0):
    """One real train_step on a fresh model. Returns (model, loss, norm, skipped)."""
    model, optimizers, scaler = fresh(s, config)
    loss, norm, skipped = T.train_step(model, optimizers, scaler, *small(s, i), config, lr)
    return model, loss, norm, skipped


def plain_loss_and_grads(model, inputs, targets):
    """Loss and gradients from a plain fp32 forward and backward written here. Returns (loss, {name: grad}, norm)."""
    names, params = zip(*model.named_parameters())
    loss = F.cross_entropy(model(inputs).float().flatten(0, 1), targets.flatten())
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    grads = {n: (torch.zeros_like(p) if g is None else g.detach()) for n, p, g in zip(names, params, grads)}
    return loss.item(), grads, math.sqrt(sum(g.cpu().double().pow(2).sum().item() for g in grads.values()))


def own_grad_norm(model) -> float:
    return math.sqrt(sum(p.grad.cpu().double().pow(2).sum().item() for p in model.parameters() if p.grad is not None))


def planned_lr(step: int, total: int, peak: float, warmup_frac: float, min_frac: float, schedule: str = "cosine", decay_frac: float = 0.2) -> float:
    """Written here, not taken from train.py. Steps count from 1."""
    warmup = max(1, int(warmup_frac * total))
    if step <= warmup:
        return peak * step / warmup
    if schedule == "wsd":  # stable at peak, then linear down over the last decay_frac of the steps
        decay_start = max(warmup, total - max(1, int(decay_frac * total)))
        if step <= decay_start:
            return peak
        return peak * (1 - (1 - min_frac) * (step - decay_start) / (total - decay_start))
    progress = (step - warmup) / (total - warmup)
    return peak * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * progress)))


# ---- model init ----

def check_init_sizes(s: Setup) -> str:
    blocks = s.model_config.num_blocks
    bad, worst = [], 0.0
    for name, p in build_model(s).named_parameters():
        if "conv" in name or name.endswith("a_bias"):
            continue
        last = name.split(".")[-1]
        if name.endswith("o_norm.scale"):
            expected, exact = O_NORM_INIT, True
        elif last == "scale":
            expected, exact = 1.0, True
        elif name.endswith(("W_o.weight", "W_down.weight")):
            expected, exact = INIT_STD / math.sqrt(2 * blocks), False
        else:
            expected, exact = INIT_STD, False
        if exact:
            if not torch.all(p == expected):
                bad.append(f"{name}: not all {expected}")
            continue
        std = p.detach().float().std().item()
        allowed = STD_SIGMAS / math.sqrt(2 * p.numel())  # relative
        worst = max(worst, abs(std / expected - 1) / allowed)
        if abs(std / expected - 1) > allowed:
            bad.append(f"{name}: std {std:.5f}, expected {expected:.5f}")
    need(not bad, f"{len(bad)} off: " + "; ".join(bad[:6]))
    return f"all sizes as chosen (largest deviation is {worst:.2f} of the allowed)"


def residual_ratio(s: Setup) -> float:
    model = build_model(s).eval()
    seen = {}
    hooks = [model.tok_emb.register_forward_hook(lambda m, i, o: seen.update(emb=o)),
             model.blocks[-1].register_forward_hook(lambda m, i, o: seen.update(last=o))]
    with torch.no_grad():
        model(small(s)[0])
    for h in hooks:
        h.remove()
    rms = lambda x: x.float().pow(2).mean().sqrt().item()
    return rms(seen["last"]) / rms(seen["emb"])


def check_residual_size(s: Setup) -> str:
    ratio = residual_ratio(s)
    need(ratio <= RESIDUAL_LIMIT, f"residual RMS is {ratio:.2f} x the embedding RMS, limit {RESIDUAL_LIMIT}")
    return f"residual RMS after the last block / embedding RMS = {ratio:.2f} (limit {RESIDUAL_LIMIT})"


# ---- optimizer init ----

def check_one_optimizer_each(s: Setup) -> str:
    model, optimizers, _ = fresh(s)
    held = [id(p) for o in optimizers for g in o.param_groups for p in g["params"]]
    names = {id(p): n for n, p in model.named_parameters()}  # a tied weight is listed once
    wrong = [f"{names[i]} x{held.count(i)}" for i in names if held.count(i) != 1]
    wrong += [f"unknown tensor x{held.count(i)}" for i in set(held) - set(names)]
    need(not wrong, "not in exactly one group: " + ", ".join(wrong[:6]))
    return f"{len(names)} weights, each in exactly one of {len(optimizers)} optimizers"


# ---- batches ----

def check_batch_shapes(s: Setup) -> str:
    need(len(s.first_batches) == BATCHES, f"only {len(s.first_batches)} batches came out, wanted {BATCHES}")
    for i, (x, y) in enumerate(s.first_batches):
        need(tuple(x.shape) == tuple(y.shape) == (s.batch, s.context),
             f"batch {i}: inputs {tuple(x.shape)}, targets {tuple(y.shape)}, both should be {(s.batch, s.context)}")
    return f"inputs and targets are both {(s.batch, s.context)} in {BATCHES} batches"


def check_targets_are_next_input(s: Setup) -> str:
    for i, (x, y) in enumerate(s.first_batches):
        ok = (y[:, :-1] == x[:, 1:]) | (y[:, :-1] == -100)
        need(bool(ok.all()), f"batch {i}: {int((~ok).sum())} targets are neither the next input nor -100")
    return f"{BATCHES} batches: every target is the next input, or -100"


def check_no_padding_counted(s: Setup) -> str:
    """Id 0 ends a document, and is also what fills short rows. A document ends once, so a 0 right after a 0 is padding."""
    for i, (x, y) in enumerate(s.first_batches):
        padding = int(((x == 0) & (y == 0)).sum())
        need(padding == 0, f"batch {i}: {padding} of {y.numel()} targets are padding that counts in the loss (mark them -100)")
    return f"{BATCHES} batches: no padding among the targets"


def check_no_repeated_rows(s: Setup) -> str:
    rows = [tuple(r) for x, _ in s.first_batches for r in x.tolist()]
    repeats = len(rows) - len(set(rows))
    need(repeats == 0, f"{repeats} of {len(rows)} input rows are repeats")
    return f"{len(rows)} input rows, all different"


# ---- forward ----

def check_logit_shape(s: Setup) -> str:
    inputs, _ = small(s)
    with torch.no_grad():
        shape = tuple(build_model(s).eval()(inputs).shape)
    want = (inputs.shape[0], inputs.shape[1], s.model_config.vocab_size)
    need(shape == want, f"logits are {shape}, expected {want}")
    return f"logits are {shape}"


def check_same_logits_twice(s: Setup) -> str:
    model, inputs = build_model(s).eval(), small(s)[0]
    with torch.no_grad():
        gap = (model(inputs) - model(inputs)).abs().max().item()
    need(gap <= LOGIT_TOL, f"two forward passes differ by {gap:.1e}")
    return f"two passes differ by {gap:.1e}"


def check_no_peeking(s: Setup) -> str:
    model, inputs = build_model(s).eval(), small(s)[0]
    T_ = inputs.shape[1]
    worst = 0.0
    with torch.no_grad():
        logits = model(inputs)
        for t in sorted({0, T_ // 4, T_ // 2, T_ - 2}):
            changed = inputs.clone()
            changed[:, t + 1:] = (changed[:, t + 1:] + 1) % s.model_config.vocab_size
            gap = (model(changed)[:, : t + 1] - logits[:, : t + 1]).abs().max().item()
            worst = max(worst, gap)
            need(gap <= LOGIT_TOL, f"changing tokens after position {t} moves the logits up to it by {gap:.1e}")
    return f"largest change in earlier logits {worst:.1e} (limit {LOGIT_TOL:g})"


def check_order_matters(s: Setup) -> str:
    model = build_model(s).eval()
    block = next((b for b in model.blocks if b.kind == "G"), None)
    if block is None:
        raise Skip("no GQA layer")
    ids = small(s)[0].clone()
    ids[:, 1], ids[:, 2] = 1, 2
    swapped = ids.clone()
    swapped[:, 1], swapped[:, 2] = 2, 1
    with torch.no_grad():
        a, b = (block.attn(block.norm1(model.tok_emb(x)))[:, -1] for x in (ids, swapped))
    relative = ((a - b).abs().max() / a.abs().max()).item()
    need(relative >= ORDER_MIN_CHANGE, f"swapping two earlier tokens changes the last output by only {relative:.1e} of its size")
    return f"swapping two earlier tokens changes the last output by {relative:.1e} of its size (at least {ORDER_MIN_CHANGE:g})"


# ---- loss ----

def check_first_loss_size(s: Setup) -> str:
    _, loss, _, _ = step_once(s, replace(s.config, fp16=False), 1e-3)
    want = math.log(s.model_config.vocab_size)
    need(abs(loss - want) <= LN_VOCAB_TOL, f"first loss {loss:.3f}, ln(vocab) is {want:.3f}")
    return f"first loss {loss:.3f}, ln(vocab) {want:.3f}"


def check_loss_matches_own(s: Setup) -> str:
    config = replace(s.config, fp16=False)
    inputs, targets = small(s)
    model, loss, _, _ = step_once(s, config, 1e-3)
    own = F.cross_entropy(build_model(s)(inputs).float().flatten(0, 1), targets.flatten()).item()
    need(abs(loss - own) <= LOSS_TOL * own, f"train_step reports {loss:.5f}, a plain fp32 calculation gives {own:.5f}")
    # fp64 on the CPU, on a small batch
    x, y = inputs[:2, :64], targets[:2, :64]
    model, optimizers, scaler = fresh(s, config)
    step_loss = T.train_step(model, optimizers, scaler, x, y, config, 1e-3)[0]
    exact_model = build_model(s).cpu().double()
    with torch.no_grad():
        exact = F.cross_entropy(exact_model(x.cpu()).flatten(0, 1), y.cpu().flatten()).item()
    need(abs(step_loss - exact) <= LOSS_TOL * exact, f"train_step reports {step_loss:.6f}, fp64 on the CPU gives {exact:.6f}")
    # evaluate, on two batches of different sizes
    pairs = [small(s, 0), tuple(t[:2] for t in small(s, 1))]
    reported = T.evaluate(build_model(s), pairs, False)
    with torch.no_grad():
        model = build_model(s).eval()
        total = sum(F.cross_entropy(model(a).float().flatten(0, 1), b.flatten(), reduction="sum").item() for a, b in pairs)
    own_eval = total / sum(b.numel() for _, b in pairs)
    need(abs(reported - own_eval) <= LOSS_TOL * own_eval, f"evaluate reports {reported:.5f}, a plain calculation gives {own_eval:.5f}")
    return f"step {loss:.5f} vs fp32 {own:.5f}; fp64 gap {abs(step_loss - exact):.1e}; evaluate {reported:.5f} vs {own_eval:.5f}"


def check_first_loss_is_independent(s: Setup) -> str:
    config = replace(s.config, fp16=False)
    base = step_once(s, config, 1e-3)[1]
    others = {"lr 1e-2": (config, 1e-2), "max_norm 0.01": (replace(config, max_norm=0.01), 1e-3),
              "micro_batch 1": (replace(config, micro_batch=1), 1e-3), "micro_batch 3": (replace(config, micro_batch=3), 1e-3)}
    for name, (c, lr) in others.items():
        loss = step_once(s, c, lr)[1]
        need(abs(loss - base) <= LOSS_TOL * base, f"{name} changes the first loss from {base:.5f} to {loss:.5f}")
    return f"first loss {base:.5f} for lr, max_norm and micro-batch 1 and 3"


# ---- scaling ----

def check_fp16_matches_fp32(s: Setup) -> str:
    inputs, targets = small(s)
    ref_loss, _, ref_norm = plain_loss_and_grads(build_model(s), inputs, targets)
    config = replace(s.config, fp16=True, max_norm=1e9)
    model, optimizers, scaler = fresh(s, config)
    skips = 0
    for _ in range(20):  # the first steps may overflow in fp16 and be skipped: that is the scaler working
        try:
            loss, norm, skipped = T.train_step(model, optimizers, scaler, inputs, targets, config, 1e-3)
        except RuntimeError as e:
            raise Skip(f"fp16 autocast does not run on {s.device.type}: {e}") from None
        if not skipped:
            break
        skips += 1
    need(not skipped, f"every one of 20 tries was skipped as non-finite, the loss scale ends at {scaler.get_scale()}")
    need(abs(loss - ref_loss) <= FP16_LOSS_TOL * ref_loss, f"fp16 loss {loss:.5f}, fp32 loss {ref_loss:.5f}")
    need(abs(norm - ref_norm) <= FP16_NORM_TOL * ref_norm, f"fp16 gradient norm {norm:.4g}, fp32 {ref_norm:.4g}")
    return f"loss {loss:.5f} vs {ref_loss:.5f}, norm {norm:.4g} vs {ref_norm:.4g} ({skips} skipped before the first good step)"


# ---- backward ----

def unclipped_step(s: Setup, micro_batch):
    """Real train_step with no clipping, then a plain backward. Returns (reported norm, own norm, step grads, own grads)."""
    key = ("unclipped", micro_batch)
    if key not in s.cache:
        config = replace(s.config, fp16=False, max_norm=1e9, micro_batch=micro_batch)
        model, loss, norm, _ = step_once(s, config, 1e-3)
        _, own, own_norm = plain_loss_and_grads(build_model(s), *small(s))
        step = {n: (torch.zeros_like(p) if p.grad is None else p.grad.detach()) for n, p in model.named_parameters()}
        s.cache[key] = (norm, own_norm, step, own)
    return s.cache[key]


def check_norm_and_grads_match_plain(s: Setup) -> str:
    worst = 0.0
    for micro in dict.fromkeys([s.config.micro_batch, 1]):  # also one row at a time, so every piece is added up
        norm, own_norm, step, own = unclipped_step(s, micro)
        need(abs(norm - own_norm) <= GRAD_TOL * own_norm, f"micro_batch {micro}: reported norm {norm:.5g}, plain backward {own_norm:.5g}")
        for n, g in step.items():
            gap = (g - own[n]).norm().item() / own_norm
            worst = max(worst, gap)
            need(gap <= GRAD_TOL, f"micro_batch {micro}: {n} differs from a plain backward by {gap:.1e} of the norm")
    return f"norm {norm:.5g} vs {own_norm:.5g}; every gradient within {worst:.1e} of the norm"


def check_gradients_are_sane(s: Setup) -> str:
    _, _, step, _ = unclipped_step(s, s.config.micro_batch)
    biggest = 0.0
    for n, g in step.items():
        need(bool(torch.isfinite(g).all()), f"{n} has a non-finite gradient")
        biggest = max(biggest, g.abs().max().item())
        need(biggest <= GRAD_MAX, f"{n} has a gradient entry of {g.abs().max().item():.3g}, limit {GRAD_MAX:g}")
    return f"all finite, largest entry {biggest:.3g} (limit {GRAD_MAX:g})"


# ---- clip ----

def check_clip(s: Setup) -> str:
    _, norm, _, _ = unclipped_step(s, s.config.micro_batch)
    after = []
    for limit in (norm / 2, norm / 100):
        config = replace(s.config, fp16=False, max_norm=limit)
        model = step_once(s, config, 1e-3)[0]
        got = own_grad_norm(model)
        need(got <= limit * (1 + CLIP_SLACK), f"max_norm {limit:.4g}: the norm after clipping is {got:.4g}")
        after.append(f"{got:.4g} <= {limit:.4g}")
    return "norm after clipping " + ", ".join(after)


# ---- step and schedule ----

def update_rms(before: dict, model) -> dict:
    return {n: (p.detach() - before[n]).pow(2).mean().sqrt().item() for n, p in model.named_parameters()}


def check_update_size(s: Setup) -> str:
    config = replace(s.config, fp16=False)
    worst = (0.0, "", 0.0)
    for lr in (1e-2, 1e-3, 1e-4):
        model, optimizers, scaler = fresh(s, config)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        T.train_step(model, optimizers, scaler, *small(s), config, lr)
        for n, rms in update_rms(before, model).items():
            if rms / lr > worst[0]:
                worst = (rms / lr, n, lr)
            need(rms <= UPDATE_LR_LIMIT * lr, f"lr {lr:g}: {n} moves by RMS {rms:.2e} = {rms / lr:.2f} x lr, limit {UPDATE_LR_LIMIT}")
    return f"largest update RMS / lr is {worst[0]:.2f} ({worst[1]} at lr {worst[2]:g}), limit {UPDATE_LR_LIMIT}"


def short_run(s: Setup) -> dict:
    """SHORT_STEPS real steps on a fresh model, on the schedule train.py uses. Records what the checks need."""
    if "short" not in s.cache:
        config = replace(s.config, total_steps=SHORT_STEPS)
        model, optimizers, scaler = fresh(s, config)
        start = {n: p.detach().clone() for n, p in model.named_parameters()}
        run = dict(config=config, planned=[], held=[], ratios=[], after5=None, skipped=0, start=start)
        for k in range(1, SHORT_STEPS + 1):
            lr = config.peak_lr * T.lr_factor(k, config)
            before = {n: p.detach().clone() for n, p in model.named_parameters()}
            skipped = T.train_step(model, optimizers, scaler, *small(s, k - 1), config, lr)[2]
            run["planned"].append(planned_lr(k, SHORT_STEPS, config.peak_lr, config.warmup_frac, config.min_lr_frac, config.schedule, config.decay_frac))
            run["held"].append([g["lr"] for o in optimizers for g in o.param_groups])
            run["lr"] = run.get("lr", []) + [lr]
            run["skipped"] += skipped
            if not skipped:
                run["ratios"].append({n: r / lr for n, r in update_rms(before, model).items()})
            if k == MOVED_AFTER:
                run["after5"] = {n: p.detach().clone() for n, p in model.named_parameters()}
        s.cache["short"] = run
    return s.cache["short"]


def check_schedule(s: Setup) -> str:
    c = s.config
    worst = 0.0
    for step in range(1, c.total_steps + 1):
        want = planned_lr(step, c.total_steps, c.peak_lr, c.warmup_frac, c.min_lr_frac, c.schedule, c.decay_frac)
        got = c.peak_lr * T.lr_factor(step, c)
        worst = max(worst, abs(got - want) / c.peak_lr)
        need(abs(got - want) <= LR_TOL * c.peak_lr, f"step {step}/{c.total_steps}: lr_factor gives lr {got:.4e}, planned {want:.4e}")
    run = short_run(s)
    for k, (want, lr, held) in enumerate(zip(run["planned"], run["lr"], run["held"]), start=1):
        need(abs(lr - want) <= LR_TOL * c.peak_lr, f"short run step {k}: lr_factor gives {lr:.4e}, planned {want:.4e}")
        need(all(abs(h - want) <= LR_TOL * c.peak_lr for h in held), f"short run step {k}: planned lr {want:.4e}, the optimizer groups hold {held}")
    return (f"all {c.total_steps} steps within {worst:.1e} x peak of the plan ({c.schedule}, peak {c.peak_lr:g}, warmup {c.warmup_frac}, floor {c.min_lr_frac}); "
            f"every optimizer group held the planned lr over {SHORT_STEPS} steps")


def check_step_size_stable(s: Setup) -> str:
    ratios = short_run(s)["ratios"]
    need(len(ratios) >= 2, "fewer than 2 steps ran without being skipped")
    spread = 1.0
    for n in ratios[0]:
        series = [r[n] for r in ratios]
        first = next((v for v in series if v > 0), None)
        need(first is not None, f"{n} never moved")
        for k, v in enumerate(series, start=1):
            spread = max(spread, v / first, first / v if v > 0 else math.inf)
            need(first / STEP_RATIO <= v <= first * STEP_RATIO, f"{n}: update RMS / lr was {first:.3g} at first and {v:.3g} at step {k}")
    return f"over {len(ratios)} steps no weight tensor's update RMS / lr leaves a factor {spread:.1f} of its first value (limit {STEP_RATIO:g})"


def check_all_weights_move(s: Setup) -> str:
    run = short_run(s)
    still = [n for n, p in run["after5"].items() if torch.equal(p, run["start"][n])]
    need(not still, f"unchanged after {MOVED_AFTER} steps: {still}")
    return f"every weight tensor has moved after {MOVED_AFTER} steps"


CHECKS = [
    (1, "init sizes", check_init_sizes),
    (2, "residual size at step 0", check_residual_size),
    (3, "every weight in one optimizer", check_one_optimizer_each),
    (4, "batch shapes", check_batch_shapes),
    (5, "targets are next inputs", check_targets_are_next_input),
    (22, "no padding in the loss", check_no_padding_counted),
    (6, "no repeated rows", check_no_repeated_rows),
    (7, "logit shape", check_logit_shape),
    (8, "same logits twice", check_same_logits_twice),
    (9, "no peeking at later tokens", check_no_peeking),
    (10, "order matters", check_order_matters),
    (11, "first loss near ln(vocab)", check_first_loss_size),
    (12, "loss matches own calculation", check_loss_matches_own),
    (13, "first loss independent of lr, clip, micro-batch", check_first_loss_is_independent),
    (14, "fp16 matches fp32", check_fp16_matches_fp32),
    (15, "norm and gradients match plain backward", check_norm_and_grads_match_plain),
    (16, "gradients finite and bounded", check_gradients_are_sane),
    (17, "clipping", check_clip),
    (18, "update size <= lr", check_update_size),
    (19, "lr schedule", check_schedule),
    (20, "step size stable", check_step_size_stable),
    (21, "no weight stands still", check_all_weights_move),
]


def run_checks(s: Setup, out=print) -> dict:
    """Runs every check, prints one line each. Returns {number: 'PASS' | 'FAIL' | 'SKIP'}."""
    results = {}
    for number, name, check in CHECKS:
        start = time.perf_counter()
        try:
            status, message = "PASS", check(s)
        except Fail as e:
            status, message = "FAIL", str(e)
        except Skip as e:
            status, message = "SKIP", str(e)
        except Exception as e:  # a check that cannot run is a failed check
            status, message = "FAIL", f"{type(e).__name__}: {e}"
        results[number] = status
        out(f"{status}  {number:2d} {name}: {message}  [{time.perf_counter() - start:.1f}s]")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Checks to run before a train.py run; same choices as train.py")
    parser.add_argument("--model", choices=["hybrid", "vanilla"], required=True)
    parser.add_argument("--data", choices=["tinystories", "fineweb", "both"], required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--peak-lr", type=float, default=1e-3)
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--micro-batch", type=int, default=None)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kda-chunk", type=int, default=None)
    parser.add_argument("--kda-impl", choices=IMPLS, default="plain")
    parser.add_argument("--local-data", default=None)
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--schedule", choices=["cosine", "wsd"], default="cosine")
    parser.add_argument("--decay-frac", type=float, default=T.TrainConfig.decay_frac)
    parser.add_argument("--warmup-frac", type=float, default=T.TrainConfig.warmup_frac)
    args = parser.parse_args()

    started = time.perf_counter()
    config = T.TrainConfig(total_steps=args.steps, peak_lr=args.peak_lr, optimizer=args.optimizer,
                           micro_batch=args.micro_batch, fp16=args.fp16, schedule=args.schedule, decay_frac=args.decay_frac, warmup_frac=args.warmup_frac)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = MyTokenizer.load(HERE / args.tokenizer)
    model_config = replace(HYBRID if args.model == "hybrid" else VANILLA, context_length=args.context, vocab_size=len(tokenizer.vocab))
    if args.kda_chunk is not None:
        model_config = replace(model_config, kda_chunk=args.kda_chunk)
    set_kda_impl(args.kda_impl)
    torch.manual_seed(args.seed)
    train_loader, val_batches, _ = T.build_data(args.data, tokenizer, args.batch, args.context, args.seed, args.local_data)
    first = list(itertools.islice(train_loader.batches(), BATCHES))
    print(f"preflight: {args.model}, {args.data}, {args.steps} steps, batch {args.batch}, context {args.context}, "
          f"peak lr {args.peak_lr:g}, {config.optimizer}, fp16 {args.fp16}, {device}; stepping checks use "
          f"{min(args.batch, STEP_ROWS)} x {min(args.context, STEP_CONTEXT)}", flush=True)
    results = run_checks(Setup(model_config, config, device, args.seed, args.batch, args.context, first, val_batches),
                         out=lambda line: print(line, flush=True))
    counts = {k: sum(v == k for v in results.values()) for k in ("PASS", "FAIL", "SKIP")}
    print(f"{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped in {time.perf_counter() - started:.0f}s")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
