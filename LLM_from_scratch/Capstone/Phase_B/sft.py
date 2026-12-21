"""Instruction fine-tune (SFT) of a pretrained Phase B model on TinyStoriesInstruct.

The dataset is streamed, one row per line; a row "<|endoftext|>" ends an example. An example holds the
fields Words / Summary / Features / Random sentence in any order, plus "Story:" and the story lines.
Rule: the prompt is every field line, then "Story:". Field lines found after the story are moved in front
of "Story:" (counted, not dropped). The response is "\\n\\n" + story, then the end-of-document id.
Dropped, and counted: no "Story:" line, more than one, an empty story, or more than context+1 tokens.

Chat mode (--chats file.jsonl, needs a tokenizer with the chat tokens): one chat per line,
{"turns": [{"role": "mitr", "text": "..."}, {"role": "turing", "text": "..."}, ...]}. A chat is
<|mitr|> text <|end_of_turn|> <|turing|> text <|end_of_turn|> and so on. Only Turing's text and the
<|end_of_turn|> that closes each Turing turn are trained on. Padding is <|pad|>, masked by position.
Dropped, and counted: a bad role or empty chat, no Turing turn, or more than context+1 tokens.

Run from Phase_B:
  uv run --no-sync python sft.py --checkpoint runs/xxx/latest.pt --out runs/xxx_sft --steps 1000
  uv run --no-sync python sft.py --checkpoint runs/xxx/latest.pt --out runs/xxx_chat --steps 300 \\
      --chats chats.jsonl --tokenizer tokenizer_chat.json
Chat mode saves out/sft_latest.pt every --save-every steps and on Ctrl-C; add --resume to carry on from it.
The input checkpoint is only read. Checks: uv run --no-sync python -m tests.test_sft
"""
import argparse
import hashlib
import json
import math
import random
import re
import signal
import sys
import threading
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from itertools import chain
from pathlib import Path
from types import FrameType

import torch
import torch.nn.functional as F

from generate import decode, generate, load_checkpoint
from kda_kernels import IMPLS, set_kda_impl
from model import ModelConstructor
from tokenizer import END_OF_DOC_ID, MyTokenizer
from train import TrainConfig, build_data, lr_factor, make_optimizers, save_checkpoint
from train import load_checkpoint as load_state
from train import evaluate as pretrain_evaluate

HERE = Path(__file__).resolve().parent
DATASET, SEPARATOR, IGNORE = "roneneldan/TinyStoriesInstruct", "<|endoftext|>", -100
FIELD = re.compile(r"(Words|Summary|Features|Random sentence):")
ROLES = ("mitr", "turing")


def stream_rows(split: str) -> Iterator[str]:
    from datasets import load_dataset
    for row in load_dataset(DATASET, split=split, streaming=True):
        yield row["text"]


def parse_example(lines: list[str], stats: Counter) -> tuple[str, str] | None:
    """(prompt, response) text of one example, or None if it is dropped."""
    where = [i for i, line in enumerate(lines) if line.startswith("Story:")]
    if len(where) != 1:
        stats["drop_story_marker"] += 1
        return None
    i = where[0]
    after = [lines[i][len("Story:"):]] + lines[i + 1:]
    cut = next((j for j, line in enumerate(after) if FIELD.match(line)), len(after))
    story = "\n".join(after[:cut]).strip()
    if not story:
        stats["drop_empty_story"] += 1
        return None
    stats["moved_trailing_fields"] += cut < len(after)
    prompt = "\n".join(line.rstrip() for line in lines[:i] + after[cut:] if line.strip()) + "\nStory:"
    return prompt.lstrip("\n"), "\n\n" + story


def examples(rows: Iterable[str], stats: Counter) -> Iterator[tuple[str, str]]:
    lines: list[str] = []
    for row in chain(rows, [SEPARATOR]):
        if row.strip() != SEPARATOR:
            lines.append(row)
            continue
        if lines:
            stats["examples"] += 1
            if (pair := parse_example(lines, stats)) is not None:
                yield pair
        lines = []


def encode(tokenizer: MyTokenizer, prompt: str, response: str) -> tuple[list[int], int]:
    """(ids, prompt length): prompt ids, then response ids ending with the end-of-document id."""
    p = tokenizer.tokenize(prompt)
    return p + tokenizer.tokenize(response, end_of_doc=True), len(p)


def collate(batch: list[tuple[list[int], int]], pad_id: int = END_OF_DOC_ID) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-padded (inputs, targets). Targets are inputs shifted by one; prompt tokens and padding are IGNORE."""
    width = max(len(ids) for ids, _ in batch) - 1
    inputs = torch.full((len(batch), width), pad_id)
    targets = torch.full((len(batch), width), IGNORE)
    for r, (ids, n_prompt) in enumerate(batch):
        t = torch.tensor(ids)
        inputs[r, : len(ids) - 1] = t[:-1]
        targets[r, n_prompt - 1 : len(ids) - 1] = t[n_prompt:]  # target j is ids[j + 1]; the first response token is ids[n_prompt]
    return inputs, targets


def masked_loss(logits: torch.Tensor, targets: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """Cross-entropy in fp32 over the targets that are not IGNORE; "mean" averages over those only."""
    return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=IGNORE, reduction=reduction)


def train_batches(tokenizer: MyTokenizer, stats: Counter, batch: int, context: int, seed: int, buffer: int = 2000) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Stream, shuffle with a buffer of examples, drop the ones over context+1 tokens, yield padded batches."""
    rng, pool, rows = random.Random(seed), [], []
    for pair in examples(stream_rows("train"), stats):
        pool.append(pair)
        if len(pool) < buffer:
            continue
        prompt, response = pool.pop(rng.randrange(len(pool)))
        ids, n = encode(tokenizer, prompt, response)
        if len(ids) > context + 1:
            stats["drop_too_long"] += 1
            continue
        stats["kept"] += 1
        rows.append((ids, n))
        if len(rows) == batch:
            yield collate(rows)
            rows = []
    raise RuntimeError("the dataset ended before the steps were done")


def validation_set(tokenizer: MyTokenizer, n: int, batch: int, context: int, stats: Counter) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[str, str]]]:
    """The first n fitting validation examples as batches, and the first few of them as (prompt, reference story)."""
    kept = []
    for prompt, response in examples(stream_rows("validation"), stats):
        ids, n_prompt = encode(tokenizer, prompt, response)
        if len(ids) <= context + 1:
            kept.append((ids, n_prompt, prompt, response))
        if len(kept) == n:
            break
    batches = [collate([(ids, p) for ids, p, _, _ in kept[i : i + batch]]) for i in range(0, len(kept), batch)]
    return batches, [(prompt, response) for _, _, prompt, response in kept[:3]]


@torch.no_grad()
def evaluate(model: ModelConstructor, batches: list[tuple[torch.Tensor, torch.Tensor]], fp16: bool = False) -> float:
    """Mean loss per response token (every unmasked target counts once, whatever its row)."""
    device = next(model.parameters()).device
    total, count = 0.0, 0
    model.eval()
    try:
        for inputs, targets in batches:
            inputs, targets = inputs.to(device), targets.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=fp16):
                logits = model(inputs)
            total += float(masked_loss(logits, targets, "sum"))
            count += int((targets != IGNORE).sum())
    finally:
        model.train()
    return total / count


def sft_step(model: ModelConstructor, optimizers: list[torch.optim.Optimizer], scaler: torch.amp.GradScaler, inputs: torch.Tensor, targets: torch.Tensor, config: TrainConfig, lr: float) -> tuple[float, float]:
    """One optimizer step on one batch. Returns (mean loss over unmasked targets, grad norm before clipping)."""
    for optimizer in optimizers:
        optimizer.zero_grad()
        for group in optimizer.param_groups:
            group["lr"] = lr
    with torch.autocast(inputs.device.type, dtype=torch.float16, enabled=config.fp16):
        logits = model(inputs)
    loss = masked_loss(logits, targets)
    scaler.scale(loss).backward()
    for optimizer in optimizers:
        scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_norm).item()
    if math.isfinite(norm):
        for optimizer in optimizers:
            scaler.step(optimizer)
    elif not config.fp16:
        raise FloatingPointError(f"the gradient norm is {norm} in fp32")
    scaler.update()
    return loss.item(), norm


def show_samples(model: ModelConstructor, tokenizer: MyTokenizer, prompts: list[tuple[str, str]], label: str, max_new: int) -> list[str]:
    out = []
    for prompt, _ in prompts:
        new = generate(model, tokenizer.tokenize(prompt), max_new, temperature=0)  # greedy, stops at end-of-document
        out.append(decode(tokenizer, new))
        print(f"--- {label} ---\n{prompt}{out[-1]}\n", flush=True)
    return out


def save(path: Path, model: ModelConstructor, step: int, args: dict, tokenizer_hash: str) -> None:
    state = {"model": model.state_dict(), "model_config": asdict(model.config), "step": step, "sft": args, "data": {"tokenizer": tokenizer_hash}}
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


# ---- chat mode ----

def chat_ids(tokenizer: MyTokenizer, turns: list[dict]) -> tuple[list[int], list[bool]]:
    """(ids, counted) of a chat: each turn is its role token, its text, <|end_of_turn|>.

    counted[j] says whether ids[j] is trained on: Turing's text and the <|end_of_turn|> closing it, nothing else.
    """
    end = tokenizer.special_id("<|end_of_turn|>")
    ids, counted = [], []
    for turn in turns:
        if turn["role"] not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {turn['role']!r}")
        text = tokenizer.tokenize(turn["text"])  # never gives a special id
        mine = turn["role"] == "turing"
        ids += [tokenizer.special_id(f"<|{turn['role']}|>")] + text + [end]
        counted += [False] + [mine] * (len(text) + 1)
    return ids, counted


def collate_chat(batch: list[tuple], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-padded (inputs, targets) from (ids, counted, ...) rows. Targets are IGNORE except at counted positions.

    Padding is masked by position (each row's real length), never by looking at the token.
    """
    width = max(len(row[0]) for row in batch) - 1
    inputs = torch.full((len(batch), width), pad_id)
    targets = torch.full((len(batch), width), IGNORE)
    for r, (ids, counted, *_) in enumerate(batch):
        t = torch.tensor(ids)
        inputs[r, : len(ids) - 1] = t[:-1]
        targets[r, : len(ids) - 1] = torch.where(torch.tensor(counted[1:]), t[1:], IGNORE)  # target j is ids[j + 1]
    return inputs, targets


def load_chats(path: str | Path, tokenizer: MyTokenizer, context: int, stats: Counter) -> list[tuple[list[int], list[bool], list[dict]]]:
    """Every fitting chat of a JSONL file as (ids, counted, turns). Dropped ones are counted in stats."""
    chats = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        stats["chats"] += 1
        try:
            turns = json.loads(line)["turns"]
            ids, counted = chat_ids(tokenizer, turns)
        except (ValueError, KeyError, TypeError):
            stats["drop_bad_chat"] += 1
            continue
        if not any(counted):
            stats["drop_no_turing_turn"] += 1
        elif len(ids) > context + 1:
            stats["drop_too_long"] += 1
        else:
            stats["kept"] += 1
            chats.append((ids, counted, turns))
    return chats


def chat_batches(chats: list, batch: int, seed: int, pad_id: int, skip: int = 0) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Endless padded batches: the chats in a new random order each pass. The first skip batches are not made, only passed."""
    rng, rows, count = random.Random(seed), [], 0
    while True:
        order = list(range(len(chats)))
        rng.shuffle(order)
        for i in order:
            rows.append(chats[i])
            if len(rows) == batch:
                count += 1
                if count > skip:
                    yield collate_chat(rows, pad_id)
                rows = []


def chat_prompt(tokenizer: MyTokenizer, turns: list[dict], context: int, max_new: int) -> list[int]:
    """The history as ids, then <|turing|>. While it leaves no room for max_new tokens, the oldest exchange goes.

    turns start with Mitr and alternate; the last is Mitr's. The newest turn is never dropped.
    """
    turns = list(turns)
    while True:
        ids = chat_ids(tokenizer, turns)[0] + [tokenizer.special_id("<|turing|>")]
        if len(ids) + max_new <= context or len(turns) < 3:
            return ids
        turns = turns[2:]


def chat_reply(model: ModelConstructor, tokenizer: MyTokenizer, turns: list[dict], max_new: int, temperature: float = 0, top_k: int | None = None, generator: torch.Generator | None = None) -> str:
    """Turing's next turn: generated until <|end_of_turn|>, end-of-document or max_new tokens."""
    prompt = chat_prompt(tokenizer, turns, model.config.context_length, max_new)
    stops = (tokenizer.special_id("<|end_of_turn|>"), END_OF_DOC_ID)
    return decode(tokenizer, generate(model, prompt, max_new, temperature, top_k, end_id=stops, generator=generator))


def show_chat_samples(model: ModelConstructor, tokenizer: MyTokenizer, questions: list[str], label: str, max_new: int) -> list[str]:
    out = []
    for question in questions:
        out.append(chat_reply(model, tokenizer, [{"role": "mitr", "text": question}], max_new))  # greedy
        print(f"--- {label} ---\nMitr: {question}\nTuring: {out[-1]}\n", flush=True)
    return out


def chat_sft(model: ModelConstructor, tokenizer: MyTokenizer, chats_path: str | Path, out: Path, config: TrainConfig, batch: int, seed: int,
             pretrain_val: list | None = None, eval_every: int = 200, log_every: int = 20, max_new: int = 100, settings: dict | None = None,
             resume: bool = False, stop_at: int | None = None) -> int:
    """Fine-tune on chats and write out/sft.pt and out/log.jsonl. config sets the steps, lr, warmup, schedule and save_every.
    Returns the step reached.

    Every config.save_every steps, and on Ctrl-C, out/sft_latest.pt is written. resume=True carries on from it,
    the same run as one that never stopped; it refuses settings that changed. stop_at=N acts like Ctrl-C after step N.

    Logs the SFT loss on held-out chats and, if pretrain_val is given, the plain pretraining validation loss
    before and after, to see what was forgotten. Greedy samples are printed before and after.
    """
    device = next(model.parameters()).device
    pad_id = tokenizer.special_id("<|pad|>")
    stats: Counter = Counter()
    chats = load_chats(chats_path, tokenizer, model.config.context_length, stats)
    if not chats:
        raise SystemExit(f"no usable chats in {chats_path}: {dict(stats)}")
    random.Random(seed).shuffle(chats)
    n_val = max(1, len(chats) // 10) if len(chats) > 1 else 0  # one chat alone is used for both
    val, train = chats[: n_val or 1], chats[n_val:] or chats
    val_batches = [collate_chat(val[i : i + 8], pad_id) for i in range(0, len(val), 8)]
    questions = [turns[0]["text"] for _, _, turns in chats[:3]]
    out.mkdir(parents=True, exist_ok=True)
    log_path, latest = out / "log.jsonl", out / "sft_latest.pt"
    hash_ = hashlib.sha256(json.dumps(tokenizer.vocab).encode()).hexdigest()[:8]
    data_settings = dict(chats=hashlib.sha256(Path(chats_path).read_bytes()).hexdigest()[:8], tokenizer=hash_, batch=batch, seed=seed,
                         eval_every=eval_every, log_every=log_every, max_new=max_new)

    def log(row: dict) -> None:
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    optimizers = make_optimizers(model, config)
    scaler = torch.amp.GradScaler(device.type, enabled=config.fp16)
    step, window, tokens = 0, [], 0
    if resume:
        step, saved = load_state(latest, model, optimizers, scaler, config, data_settings)
        window, tokens = saved["rows"], saved["tokens"]
        kept = [line for line in log_path.read_text().splitlines(keepends=True) if json.loads(line)["step"] <= step]
        log_path.write_text("".join(kept))  # lines after the checkpoint will be written again
        before, plain_before = json.loads(kept[0])["val_loss"], json.loads(kept[0])["pretrain_val_loss"]  # the first line is step 0
    else:
        if latest.exists():
            raise FileExistsError(f"{latest} exists: pass resume=True to carry on, or use another out")
        log_path.write_text("")
        before = evaluate(model, val_batches, config.fp16)
        plain_before = pretrain_evaluate(model, pretrain_val, config.fp16) if pretrain_val else None
        print(f"chats {dict(stats)}; SFT validation loss before {before:.4f}; pretraining validation loss before {show(plain_before)}", flush=True)
        log({"step": 0, "val_loss": before, "pretrain_val_loss": plain_before, "samples": show_chat_samples(model, tokenizer, questions, "before", max_new), "data": dict(stats)})

    def save_latest() -> None:
        save_checkpoint(latest, model, optimizers, scaler, step, config, data_settings, {"rows": window, "tokens": tokens})

    stop, in_step = [], False

    def on_interrupt(signum: int, frame: FrameType | None) -> None:  # finish the step, save, exit; a second Ctrl-C raises as usual
        stop.append(True)
        signal.signal(signal.SIGINT, signal.default_int_handler)

    previous = signal.signal(signal.SIGINT, on_interrupt) if threading.current_thread() is threading.main_thread() else None
    batches = chat_batches(train, batch, seed, pad_id, skip=step)
    model.train()
    try:
        while step < config.total_steps and not stop:
            inputs, targets = (t.to(device) for t in next(batches))
            lr = config.peak_lr * lr_factor(step + 1, config)
            in_step = True
            loss, norm = sft_step(model, optimizers, scaler, inputs, targets, config, lr)
            in_step = False
            step += 1
            tokens += int((targets != IGNORE).sum())
            window.append((loss, norm))
            if step % log_every == 0 or step == config.total_steps:
                row = {"step": step, "train_loss": sum(w[0] for w in window) / len(window), "grad_norm": sum(w[1] for w in window) / len(window), "lr": lr, "response_tokens": tokens}
                window = []
                if step % eval_every == 0 or step == config.total_steps:
                    row["val_loss"] = evaluate(model, val_batches, config.fp16)
                log(row)
                print(f"step {step}/{config.total_steps} | loss {row['train_loss']:.3f} | val {row.get('val_loss', float('nan')):.3f} | gnorm {row['grad_norm']:.2f} | lr {lr:.2e}", flush=True)
            if step % config.save_every == 0:
                save_latest()
            if step == stop_at and step < config.total_steps:
                stop.append(True)
        save_latest()
        if stop:
            print(f"interrupted at step {step}: checkpoint saved, run again with resume", flush=True)
    except KeyboardInterrupt:
        if in_step:  # the weights may be half updated: keep the last good checkpoint
            print(f"interrupted inside step {step + 1}: sft_latest.pt is from the last save", flush=True)
        else:
            save_latest()
            print(f"interrupted at step {step}: checkpoint saved, run again with resume", flush=True)
    finally:
        if previous is not None:
            signal.signal(signal.SIGINT, previous)
    if step < config.total_steps:
        return step
    after = evaluate(model, val_batches, config.fp16)
    plain_after = pretrain_evaluate(model, pretrain_val, config.fp16) if pretrain_val else None
    print(f"SFT validation loss {before:.4f} -> {after:.4f}; pretraining validation loss {show(plain_before)} -> {show(plain_after)}", flush=True)
    log({"step": config.total_steps, "val_loss": after, "pretrain_val_loss": plain_after, "samples": show_chat_samples(model, tokenizer, questions, "after", max_new), "data": dict(stats)})
    save(out / "sft.pt", model, config.total_steps, settings or {}, hash_)
    return step


def show(x: float | None) -> str:
    return "-" if x is None else f"{x:.4f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True, help="pretraining checkpoint, only read")
    p.add_argument("--out", required=True, help="new folder for sft.pt and log.jsonl")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--peak-lr", type=float, default=3e-4)
    p.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-examples", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--max-new", type=int, default=200)
    p.add_argument("--kda-impl", choices=IMPLS, default="plain")
    p.add_argument("--tokenizer", default="tokenizer.json")
    p.add_argument("--chats", default=None, help="a chats JSONL file: chat mode instead of TinyStoriesInstruct")
    p.add_argument("--warmup", type=float, default=TrainConfig.warmup_frac, help="warmup, as a fraction of the steps")
    p.add_argument("--save-every", type=int, default=50, help="chat mode: write out/sft_latest.pt every this many steps")
    p.add_argument("--resume", action="store_true", help="chat mode: carry on from out/sft_latest.pt")
    p.add_argument("--stop-at", type=int, default=None, help="chat mode, for testing: act like Ctrl-C after this step")
    p.add_argument("--val-data", choices=["tinystories", "fineweb", "both"], default=None, help="chat mode: also log the pretraining loss on this data")
    args = p.parse_args()

    checkpoint, out = Path(args.checkpoint).resolve(), Path(args.out).resolve()
    if args.resume and not args.chats:
        raise SystemExit("--resume works in chat mode only (--chats)")
    if args.resume and not (out / "sft_latest.pt").exists():
        raise SystemExit(f"--resume: {out / 'sft_latest.pt'} does not exist")
    if out == checkpoint.parent or (out / "sft.pt").exists():
        raise SystemExit(f"--out {out} is the checkpoint's folder or already holds sft.pt: choose a new folder")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    set_kda_impl(args.kda_impl)
    tokenizer = MyTokenizer.load(str(HERE / args.tokenizer))
    tokenizer_hash = hashlib.sha256(json.dumps(tokenizer.vocab).encode()).hexdigest()[:8]
    saved, model = load_checkpoint(checkpoint, device)
    if (saved.get("data") or {}).get("tokenizer") not in (None, tokenizer_hash):
        raise SystemExit("the checkpoint was trained with another tokenizer")
    del saved
    torch.manual_seed(args.seed)
    context = model.config.context_length
    config = TrainConfig(total_steps=args.steps, peak_lr=args.peak_lr, warmup_frac=args.warmup, optimizer=args.optimizer, fp16=args.fp16, save_every=args.save_every)
    if args.chats:
        pretrain_val = build_data(args.val_data, tokenizer, 1, context, args.seed)[1] if args.val_data else None
        chat_sft(model, tokenizer, args.chats, out, config, args.batch, args.seed, pretrain_val, args.eval_every, args.log_every, args.max_new, vars(args), args.resume, args.stop_at)
        return
    optimizers = make_optimizers(model, config)
    scaler = torch.amp.GradScaler(device.type, enabled=args.fp16)

    val_stats: Counter = Counter()
    val_batches, prompts = validation_set(tokenizer, args.val_examples, 8, context, val_stats)
    log_path = out / "log.jsonl"

    def log(row: dict) -> None:
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    before = evaluate(model, val_batches, args.fp16)
    print(f"{model.num_params():,} parameters, {device}, validation loss before {before:.4f}", flush=True)
    samples_before = show_samples(model, tokenizer, prompts, "before", args.max_new)
    log({"step": 0, "val_loss": before, "samples": samples_before, "val_stats": dict(val_stats)})

    stats: Counter = Counter()
    batches = train_batches(tokenizer, stats, args.batch, context, args.seed)
    model.train()
    window, tokens = [], 0
    for step in range(1, args.steps + 1):
        inputs, targets = (t.to(device) for t in next(batches))
        loss, norm = sft_step(model, optimizers, scaler, inputs, targets, config, config.peak_lr * lr_factor(step, config))
        tokens += int((targets != IGNORE).sum())
        window.append((loss, norm))
        if step % args.log_every == 0 or step == args.steps:
            row = {"step": step, "train_loss": sum(w[0] for w in window) / len(window), "grad_norm": sum(w[1] for w in window) / len(window),
                   "lr": config.peak_lr * lr_factor(step, config), "response_tokens": tokens, "data": dict(stats)}
            window = []
            if step % args.eval_every == 0 or step == args.steps:
                row["val_loss"] = evaluate(model, val_batches, args.fp16)
            log(row)
            print(f"step {step}/{args.steps} | loss {row['train_loss']:.3f} | val {row.get('val_loss', float('nan')):.3f} | gnorm {row['grad_norm']:.2f} | "
                  f"dropped too long {stats['drop_too_long']}/{stats['drop_too_long'] + stats['kept']}", flush=True)
    after = evaluate(model, val_batches, args.fp16)
    print(f"validation loss {before:.4f} -> {after:.4f}; train data: {dict(stats)}", flush=True)
    log({"step": args.steps, "val_loss": after, "samples": show_samples(model, tokenizer, prompts, "after", args.max_new), "data": dict(stats)})
    save(out / "sft.pt", model, args.steps, vars(args), tokenizer_hash)


if __name__ == "__main__":
    sys.exit(main())
