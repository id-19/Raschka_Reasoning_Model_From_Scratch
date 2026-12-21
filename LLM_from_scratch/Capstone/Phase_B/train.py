"""Training loop for the Phase B models: Muon for the block matrices, AdamW for the rest.

Run from Phase_B: uv run --no-sync python train.py --model hybrid --data fineweb --steps 60
Add --resume to carry on from out_dir/latest.pt. Checks: uv run --no-sync python -m tests.test_train
"""
import argparse
import hashlib
import json
import math
import os
import signal
import sys
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import FrameType

import torch
import torch.nn.functional as F

from data_loader import DataLoader, prefetch
from kda_kernels import IMPLS, set_kda_impl
from model import HYBRID, VANILLA, ModelConstructor
from text_loader import BUILDERS, TextLoader
from tokenizer import MyTokenizer

HERE = Path(__file__).resolve().parent
FINEWEB = "datasets--HuggingFaceFW--fineweb-edu/snapshots/*/sample/10BT/000_00000.parquet"
VAL_EVERY, MAX_CHARS, VAL_BATCHES = 100, 10**12, 16
VAL_ROWS = 8  # rows per validation batch, whatever the training batch: every run is judged on the same text


@dataclass
class TrainConfig:
    total_steps: int
    peak_lr: float = 1e-3
    min_lr_frac: float = 0.05
    warmup_frac: float = 0.05
    schedule: str = "cosine"  # "cosine", or "wsd": warmup, stable at peak, then decay
    decay_frac: float = 0.2  # wsd only: the last share of the steps spent decaying
    max_norm: float = 1.0
    weight_decay: float = 0.1
    micro_batch: int | None = None  # rows per forward pass; None = the whole batch
    optimizer: str = "muon"  # "muon" or "adamw"
    fp16: bool = False
    eval_every: int = 200
    log_every: int = 20
    save_every: int = 200

    def __post_init__(self) -> None:
        if self.optimizer not in ("muon", "adamw"):
            raise ValueError(f"optimizer must be 'muon' or 'adamw', got {self.optimizer!r}")
        if self.total_steps < 2:
            raise ValueError(f"total_steps must be at least 2, got {self.total_steps}")
        if self.schedule not in ("cosine", "wsd"):
            raise ValueError(f"schedule must be 'cosine' or 'wsd', got {self.schedule!r}")
        if not 0 < self.decay_frac <= 1:
            raise ValueError(f"decay_frac must be in (0, 1], got {self.decay_frac}")
        if not 0 <= self.warmup_frac < 1:
            raise ValueError(f"warmup_frac must be in [0, 1), got {self.warmup_frac}")
        if not 0 <= self.min_lr_frac <= 1:
            raise ValueError(f"min_lr_frac must be in [0, 1], got {self.min_lr_frac}")
        if self.peak_lr <= 0 or self.max_norm <= 0 or self.weight_decay < 0:
            raise ValueError("peak_lr and max_norm must be positive, weight_decay not negative")
        if self.micro_batch is not None and self.micro_batch < 1:
            raise ValueError(f"micro_batch must be at least 1, got {self.micro_batch}")
        if min(self.eval_every, self.log_every, self.save_every) < 1:
            raise ValueError("eval_every, log_every and save_every must be at least 1")


def lr_factor(step: int, config: TrainConfig) -> float:
    """Multiplier on peak_lr for step 1..total_steps: linear warmup, then half-cosine down to min_lr_frac.

    schedule "wsd": the same warmup, then constant at peak, then a linear decay to min_lr_frac over the last decay_frac of the steps.
    """
    warmup = max(1, int(config.warmup_frac * config.total_steps))
    if step <= warmup:
        return step / warmup
    if config.schedule == "wsd":
        decay_start = max(warmup, config.total_steps - max(1, int(config.decay_frac * config.total_steps)))
        if step <= decay_start:
            return 1.0
        progress = (step - decay_start) / (config.total_steps - decay_start)
        return 1 - (1 - config.min_lr_frac) * progress  # linear; a 1 - sqrt(progress) decay is the common alternative
    progress = (step - warmup) / (config.total_steps - warmup)
    return config.min_lr_frac + (1 - config.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * progress))


def make_optimizers(model: ModelConstructor, config: TrainConfig) -> list[torch.optim.Optimizer]:
    """Matrices (2-D weights inside model.blocks) get weight decay, and Muon if asked. All else: AdamW, no decay."""
    in_blocks = {id(p) for p in model.blocks.parameters() if p.ndim == 2}
    matrices = [p for p in model.parameters() if id(p) in in_blocks]  # parameters() lists a tied weight once
    others = [p for p in model.parameters() if id(p) not in in_blocks]
    adam = dict(lr=config.peak_lr, betas=(0.9, 0.95))
    if config.optimizer == "muon":
        muon = torch.optim.Muon(matrices, lr=config.peak_lr, weight_decay=config.weight_decay,
                                momentum=0.95, adjust_lr_fn="match_rms_adamw")
        return [muon, torch.optim.AdamW(others, weight_decay=0.0, **adam)]
    groups = [{"params": matrices, "weight_decay": config.weight_decay}, {"params": others, "weight_decay": 0.0}]
    return [torch.optim.AdamW(groups, **adam)]


def train_step(model: ModelConstructor, optimizers: list[torch.optim.Optimizer], scaler: torch.amp.GradScaler, inputs: torch.Tensor, targets: torch.Tensor, config: TrainConfig, lr: float) -> tuple[float, float, bool]:
    """One optimizer step on one batch, run as one or more micro-batches.

    Returns (loss, grad norm before clipping, skipped):
      loss     float, mean cross-entropy over every target in the batch
      norm     float, size of the true gradient of that mean loss, before clipping
      skipped  bool, True if the step was abandoned and no weight changed
    In fp32 a non-finite gradient raises FloatingPointError instead of being skipped.
    """
    for optimizer in optimizers:
        optimizer.zero_grad()
        for group in optimizer.param_groups:
            group["lr"] = lr

    # Gradients of each piece add up in .grad. Dividing by the whole batch's target count makes them the full-batch ones.
    rows = config.micro_batch or len(inputs)
    loss = torch.zeros((), device=inputs.device)
    for x, y in zip(inputs.split(rows), targets.split(rows)):
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=config.fp16):
            logits = model(x)
        piece = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="sum") / targets.numel()
        scaler.scale(piece).backward()
        loss += piece.detach()

    # One norm over every weight decides for both optimizers: a single NaN or inf gradient makes it NaN or inf.
    for optimizer in optimizers:
        scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_norm).item()
    skipped = not math.isfinite(norm)
    if skipped and not config.fp16:
        raise FloatingPointError(f"the gradient norm is {norm} in fp32")
    if not skipped:
        for optimizer in optimizers:
            scaler.step(optimizer)
    scaler.update()  # also after a skip: this lowers the scale
    return loss.item(), norm, skipped


@torch.no_grad()
def evaluate(model: ModelConstructor, val_batches: list[tuple[torch.Tensor, torch.Tensor]], fp16: bool) -> float:
    """Mean loss per token over a fixed list of (inputs, targets) batches."""
    device = next(model.parameters()).device
    total, count = torch.zeros((), device=device), 0
    model.eval()
    try:
        for inputs, targets in val_batches:
            inputs, targets = inputs.to(device), targets.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=fp16):
                logits = model(inputs)
            total += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
            count += targets.numel()
    finally:
        model.train()
    return float(total) / count


def device_rng_state(device: torch.device) -> torch.Tensor | None:
    if device.type == "cuda":
        return torch.cuda.get_rng_state(device)
    return torch.mps.get_rng_state() if device.type == "mps" else None


def set_device_rng_state(device: torch.device, state: torch.Tensor | None) -> None:
    if state is None:
        return
    if device.type == "cuda":
        torch.cuda.set_rng_state(state, device)
    elif device.type == "mps":
        torch.mps.set_rng_state(state)


def save_checkpoint(path: str | Path, model: ModelConstructor, optimizers: list[torch.optim.Optimizer], scaler: torch.amp.GradScaler, step: int, config: TrainConfig, data_settings: dict, window: dict | None = None) -> None:
    """Write to a temporary file, then replace: a crash never leaves half a checkpoint."""
    device = next(model.parameters()).device
    state = {
        "model": model.state_dict(), "optimizers": [o.state_dict() for o in optimizers],
        "scaler": scaler.state_dict(), "step": step, "window": window,
        "rng_cpu": torch.get_rng_state(), "rng_device": device_rng_state(device),
        "model_config": asdict(model.config), "train_config": asdict(config), "data": dict(data_settings),
    }
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_checkpoint(path: str | Path, model: ModelConstructor, optimizers: list[torch.optim.Optimizer], scaler: torch.amp.GradScaler, config: TrainConfig, data_settings: dict, may_differ: tuple[str, ...] = ()) -> tuple[int, dict]:
    """Restore everything. Returns (step, window). Raises if the settings are not the saved ones.

    may_differ: train settings allowed to differ (only learning_dynamics/branch_decay.py uses it); the others must match.
    """
    saved = torch.load(path, map_location="cpu", weights_only=True)
    differing = []
    missing_is_false = {"tinystories_local": False}  # checkpoints from before --local-data do not have it
    old_schedule = {"schedule": "cosine", "decay_frac": TrainConfig.decay_frac}  # checkpoints from before the wsd schedule do not have these
    for label, old, new in [("model", saved["model_config"], asdict(model.config)),
                            ("train", {**old_schedule, **saved["train_config"]}, asdict(config)), ("data", {**missing_is_false, **saved["data"]}, {**missing_is_false, **data_settings})]:
        differing += [f"{label} setting {k}: saved {old.get(k)!r}, now {new.get(k)!r}"
                      for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k) and not (label == "train" and k in may_differ)]
    if differing:
        raise ValueError("cannot resume, settings differ:\n  " + "\n  ".join(differing))
    model.load_state_dict(saved["model"])
    for optimizer, state in zip(optimizers, saved["optimizers"]):
        optimizer.load_state_dict(state)
    scaler.load_state_dict(saved["scaler"])
    torch.set_rng_state(saved["rng_cpu"])
    set_device_rng_state(next(model.parameters()).device, saved["rng_device"])
    return saved["step"], saved["window"]


def grad_norms_by_part(model: ModelConstructor, norm: float, max_norm: float) -> dict[str, float]:
    """Gradient size of each part of the model, for the log: "embed", "0.attn", "0.ffn", ..., "final_norm".

    Call it after train_step, with the norm it returned. The gradients are already clipped by then, so the clip is undone.
    Squared and added up, the parts give norm squared. Only these few numbers are made: no gradient is copied.
    """
    names, grads = [], []
    for name, p in model.named_parameters():
        if p.grad is not None:
            words = name.split(".")
            if words[0] == "blocks":
                part = f"{words[1]}.{'attn' if words[2] in ('norm1', 'attn') else 'ffn'}"
            else:
                part = "embed" if words[0] == "tok_emb" else words[0]
            names.append(part)
            grads.append(p.grad)
    squares = {name: 0.0 for name in names}
    for name, size in zip(names, torch.stack(torch._foreach_norm(grads)).tolist()):  # one trip to the GPU
        squares[name] += size**2
    undo = max(1.0, norm / max_norm)
    return {name: float(f"{undo * math.sqrt(x):.4g}") for name, x in squares.items()}


def new_window() -> dict:
    """Sums over the steps since the last log line."""
    return dict(n=0, loss=0.0, loss_n=0, norm=0.0, norm_n=0, clipped=0, skipped=0, wait=0.0, work=0.0)


def finite(x: float | None) -> float | None:
    return x if x is not None and math.isfinite(x) else None


def show(x: float | None, spec: str) -> str:
    return "-" if x is None else format(x, spec)


def train(model: ModelConstructor, train_loader: DataLoader, val_batches: list[tuple[torch.Tensor, torch.Tensor]], config: TrainConfig, out_dir: str | Path, data_settings: dict, resume: bool = False, keep_every: int | None = None, keep_steps: set[int] | None = None, resume_from: str | Path | None = None, may_differ: tuple[str, ...] = ()) -> int:
    """Train until config.total_steps batches are consumed, skipped ones included. Returns the step reached.

    resume_from, may_differ: only for a branch (learning_dynamics/branch_decay.py): resume from this checkpoint instead of
    out_dir/latest.pt, with these train settings allowed to differ. out_dir/log.jsonl must already exist.

    keep_every: also keep a copy of the checkpoint as step_000200.pt, step_000400.pt, ... next to latest.pt.
    keep_steps: also keep a copy at each of these step numbers (for checkpoints on a log scale).
    """
    device = next(model.parameters()).device
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest, log_path = out_dir / "latest.pt", out_dir / "log.jsonl"
    optimizers = make_optimizers(model, config)
    scaler = torch.amp.GradScaler(device.type, enabled=config.fp16)
    step, window = 0, new_window()
    if resume:
        step, window = load_checkpoint(resume_from or latest, model, optimizers, scaler, config, data_settings, may_differ)
        kept = [line for line in log_path.read_text().splitlines(keepends=True) if json.loads(line)["step"] <= step]
        log_path.write_text("".join(kept))  # lines after the checkpoint will be written again
    elif latest.exists():
        raise FileExistsError(f"{latest} exists: pass resume=True to carry on, or use another out_dir")
    else:
        log_path.write_text("")
    model.train()
    tokens_per_batch = train_loader.batch_size * train_loader.context_length

    def report(step: int, lr: float | None = None, val_loss: float | None = None,
               grad_parts: dict[str, float] | None = None) -> None:
        w, n = window, window["n"]
        row = {"step": step}
        if n:
            row.update(
                train_loss=finite(w["loss"] / w["loss_n"]) if w["loss_n"] else None, lr=lr,
                grad_norm=w["norm"] / w["norm_n"] if w["norm_n"] else None, clipped=w["clipped"] / n,
                loss_scale=scaler.get_scale(), skipped=w["skipped"], wait_ms=1000 * w["wait"] / n,
                train_ms=1000 * w["work"] / n, tokens_per_s=n * tokens_per_batch / (w["wait"] + w["work"]),
                tokens_seen=step * tokens_per_batch)
        if val_loss is not None:
            row["val_loss"] = val_loss
        if grad_parts is not None:
            row["grad_parts"] = grad_parts  # from this one step, unlike grad_norm, which is a mean over the window
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"step {step}/{config.total_steps} | loss {show(row.get('train_loss'), '.3f')} | "
              f"val {show(row.get('val_loss'), '.3f')} | lr {show(lr, '.2e')} | gnorm {show(row.get('grad_norm'), '.2f')} | "
              f"clipped {show(row.get('clipped'), '.0%')} | scale {show(row.get('loss_scale'), 'g')} | "
              f"skipped {row.get('skipped', '-')} | wait {show(row.get('wait_ms'), '.0f')} ms | "
              f"step {show(row.get('train_ms'), '.0f')} ms | {show(row.get('tokens_per_s'), ',.0f')} tok/s | "
              f"{show(row.get('tokens_seen'), ',')} tokens", flush=True)
        window.clear()
        window.update(new_window())

    def save(path: Path = latest) -> None:
        save_checkpoint(path, model, optimizers, scaler, step, config, data_settings, window)

    stop, in_step = [], False

    def on_interrupt(signum: int, frame: FrameType | None) -> None:  # finish the step, save, exit; a second Ctrl-C raises as usual
        stop.append(True)
        signal.signal(signal.SIGINT, signal.default_int_handler)

    previous = signal.signal(signal.SIGINT, on_interrupt) if threading.current_thread() is threading.main_thread() else None
    batches = prefetch(train_loader.batches(start_batch=step))
    try:
        if not resume:
            report(0, val_loss=evaluate(model, val_batches, config.fp16))
        while step < config.total_steps and not stop:
            start = time.perf_counter()
            try:
                inputs, targets = next(batches)
            except StopIteration:
                save()
                raise RuntimeError(f"the data ended at step {step} of {config.total_steps}; checkpoint saved") from None
            inputs, targets = inputs.to(device), targets.to(device)
            got = time.perf_counter()
            lr = config.peak_lr * lr_factor(step + 1, config)
            in_step = True
            loss, norm, skipped = train_step(model, optimizers, scaler, inputs, targets, config, lr)
            in_step = False
            done = time.perf_counter()
            step += 1
            window["n"] += 1
            window["wait"] += got - start
            window["work"] += done - got
            if math.isfinite(loss):
                window["loss"] += loss
                window["loss_n"] += 1
            if skipped:
                window["skipped"] += 1
            else:
                window["norm"] += norm
                window["norm_n"] += 1
                window["clipped"] += norm > config.max_norm
            if step % config.log_every == 0 or step % config.eval_every == 0 or step == config.total_steps:
                parts = None if skipped else grad_norms_by_part(model, norm, config.max_norm)
                val = evaluate(model, val_batches, config.fp16) if step % config.eval_every == 0 or step == config.total_steps else None
                report(step, lr, val, parts)
            if step % config.save_every == 0:
                save()
            if (keep_every and step % keep_every == 0) or (keep_steps and step in keep_steps):
                save(out_dir / f"step_{step:06d}.pt")
        save()
        if stop:
            print(f"interrupted at step {step}: checkpoint saved, run again with --resume", flush=True)
    except KeyboardInterrupt:
        if in_step:  # the weights may be half updated: keep the last good checkpoint
            print(f"interrupted inside step {step + 1}: latest.pt is from the last save", flush=True)
        else:
            save()
            print(f"interrupted at step {step}: checkpoint saved, run again with --resume", flush=True)
    finally:
        batches.close()
        if previous is not None:
            signal.signal(signal.SIGINT, previous)
    return step


def split_sources(sources: list[tuple[str, float]]) -> tuple[list, list[str], list[float]]:
    """A list of (source, weight) into (dataset names, file paths, weights), in the order TextLoader keeps them.

    A source with a file extension we can read ("data/*.parquet") is a file glob; anything else is a
    Hugging Face dataset name, with an optional config after a colon ("HuggingFaceFW/fineweb-edu:sample-10BT").
    """
    names, paths, name_weights, path_weights = [], [], [], []
    for source, weight in sources:
        if Path(source).suffix.lower() in BUILDERS:
            paths.append(source)
            path_weights.append(weight)
        else:
            names.append(tuple(source.split(":", 1)) if ":" in source else source)
            name_weights.append(weight)
    return names, paths, name_weights + path_weights


def build_data(data: str | list[tuple[str, float]], tokenizer: MyTokenizer, batch: int, context: int, seed: int, local_data: str | None = None, cache_dir: str | Path | None = None, skip=None, data_seed: int | None = None, transform=None) -> tuple[DataLoader, list[tuple[torch.Tensor, torch.Tensor]], dict]:
    """Returns (train loader, validation batches, data settings).

    data is "tinystories", "fineweb" or "both", or a list of (source, weight) to mix; the weights set each
    source's share of the text. cache_dir is where the validation batches are kept (default: runs/).
    skip: optional function text -> bool; training documents it returns True for are left out (validation is not affected).
    data_seed: optional, the seed of the training data order; default: seed. seed alone is then both, as before.
    transform: optional function text -> text, applied to every document before skip and tokenising, in train and validation.
    """
    local = next((Path.home() / ".cache/huggingface/hub").glob(FINEWEB), None)
    remote_fineweb = ("HuggingFaceFW/fineweb-edu", "sample-10BT")
    names = ["roneneldan/TinyStories"] if data != "fineweb" and not local_data else []
    if data != "tinystories" and local is None:
        names.append(remote_fineweb)
    paths = [str(local)] if data != "tinystories" and local is not None else []
    if local_data and data != "fineweb":  # TinyStories from parquet files in this folder, as one dataset
        if not list(Path(local_data).glob("train-*.parquet")):
            raise SystemExit(f"no train-*.parquet files in {local_data}")
        paths.append(str(Path(local_data) / "train-*.parquet"))
    weights = None
    if not isinstance(data, str):  # a mix replaces the choices above
        names, paths, weights = split_sources(data)
    text_loader = TextLoader(names, paths)
    per_piece = 20 if data == "fineweb" and local is not None else 200
    # A retrained tokenizer gives the same text other ids, so old batches and checkpoints must not be reused.
    tokenizer_hash = hashlib.sha256(json.dumps(tokenizer.vocab).encode()).hexdigest()[:8]
    settings = dict(data=data, tokenizer=tokenizer_hash, batch=batch, context=context, per_piece=per_piece, seed=seed, val_every=VAL_EVERY,
                    shuffle_blocks=1000, max_chars=MAX_CHARS, fineweb_local=data != "tinystories" and local is not None,
                    tinystories_local=bool(local_data) and data != "fineweb")
    if data_seed is not None:
        settings["data_seed"] = data_seed  # saved, so a resume with another data order is refused
    if skip is not None:
        settings["skip"] = getattr(skip, "__name__", "skip")  # saved, so a resume with another rule is refused
    label = data
    if transform is not None:
        settings["transform"] = getattr(transform, "__name__", "transform")  # saved, so a resume with another cleaning is refused
    if weights is not None:  # sources and weights are part of the saved settings, so a resume with other ones is refused
        label = "mix" + hashlib.sha256(json.dumps(data).encode()).hexdigest()[:8]
        settings.update(data="mix", sources=[[source, weight] for source, weight in data], fineweb_local=False, tinystories_local=False)
    train_loader = DataLoader(text_loader, tokenizer, batch, context, MAX_CHARS, split="train", val_every=VAL_EVERY,
                              shuffle_blocks=1000, per_piece=per_piece, weights=weights, seed=seed if data_seed is None else data_seed, skip=skip, transform=transform)
    if transform is not None:
        label += "_" + settings["transform"]  # cleaning changes the val set, so it gets its own cache
    cache = Path(cache_dir or HERE / "runs") / f"val_{label}_{VAL_ROWS}x{context}_{tokenizer_hash}.pt"  # the same for every model, batch size and resume
    if cache.exists():
        val_batches = torch.load(cache, weights_only=True)
    else:
        val_loader = DataLoader(text_loader, tokenizer, VAL_ROWS, context, MAX_CHARS, split="val", val_every=VAL_EVERY,
                                shuffle_blocks=1, per_piece=1000, weights=weights, seed=1, transform=transform)  # only 1 document in 100 is val
        val_batches = []
        for pair in val_loader.batches():
            val_batches.append(pair)
            if len(val_batches) == VAL_BATCHES:
                break
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(val_batches, cache)
    return train_loader, val_batches, settings


def try_step() -> None:
    """`python train.py` with no arguments: one train_step on a tiny model and a random batch, on the CPU."""
    torch.manual_seed(0)
    model = ModelConstructor(replace(VANILLA, vocab_size=50, context_length=16, num_blocks=2, embed_dim=32, qkv_dim=32,
                                     n_heads=4, n_heads_kv=2, d_ff=48))
    inputs, targets = torch.randint(0, 50, (6, 16)), torch.randint(0, 50, (6, 16))
    print(f"inputs {tuple(inputs.shape)}, targets {tuple(targets.shape)}, model(inputs) {tuple(model(inputs).shape)}")
    config = TrainConfig(total_steps=10)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    loss, norm, skipped = train_step(model, make_optimizers(model, config), scaler, inputs, targets, config, lr=1e-3)
    print(f"loss {loss!r}, norm {norm!r}, skipped {skipped!r}")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        try_step()
        raise SystemExit
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["hybrid", "vanilla"], required=True)
    parser.add_argument("--data", choices=["tinystories", "fineweb", "both"], required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--peak-lr", type=float, default=1e-3)
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--schedule", choices=["cosine", "wsd"], default="cosine")
    parser.add_argument("--decay-frac", type=float, default=TrainConfig.decay_frac, help="wsd only: the last share of the steps spent decaying")
    parser.add_argument("--micro-batch", type=int, default=None)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--kda-chunk", type=int, default=None, help="KDA chunk size, a power of two; speed and memory only")
    parser.add_argument("--kda-impl", choices=IMPLS, default="plain", help="how the KDA kernel runs; speed and rounding only, not saved in checkpoints")
    parser.add_argument("--local-data", default=None, help="folder with TinyStories train-*.parquet files, read instead of streaming")
    parser.add_argument("--save-every", type=int, default=TrainConfig.save_every)
    parser.add_argument("--eval-every", type=int, default=TrainConfig.eval_every)
    parser.add_argument("--keep-every", type=int, default=None, help="also keep step_NNNNNN.pt every this many steps")
    parser.add_argument("--tokenizer", default="tokenizer.json")
    args = parser.parse_args()

    out = Path(args.out) if args.out else HERE / "runs" / f"{args.model}_{args.data}_s{args.seed}"
    if (out / "latest.pt").exists() and not args.resume:
        raise SystemExit(f"{out / 'latest.pt'} exists: add --resume to carry on, or choose another --out")
    config = TrainConfig(total_steps=args.steps, peak_lr=args.peak_lr, optimizer=args.optimizer,
                         micro_batch=args.micro_batch, schedule=args.schedule, decay_frac=args.decay_frac, fp16=args.fp16, save_every=args.save_every, eval_every=args.eval_every)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = MyTokenizer.load(HERE / args.tokenizer)
    model_config = replace(HYBRID if args.model == "hybrid" else VANILLA, context_length=args.context, vocab_size=len(tokenizer.vocab))
    if args.kda_chunk is not None:
        model_config = replace(model_config, kda_chunk=args.kda_chunk)  # checks that it is a power of two
    set_kda_impl(args.kda_impl)  # "fla" stops here with a clear message if there is no CUDA GPU or no library
    torch.manual_seed(args.seed)
    model = ModelConstructor(model_config).to(device)
    train_loader, val_batches, settings = build_data(args.data, tokenizer, args.batch, args.context, args.seed, args.local_data)
    print(f"{args.model}, {args.data}, {model.num_params():,} parameters, {device}, {config.optimizer}", flush=True)
    train(model, train_loader, val_batches, config, out, settings, resume=args.resume, keep_every=args.keep_every)
