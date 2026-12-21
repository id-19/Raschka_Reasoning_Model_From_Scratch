"""Order-only seed runs: the SAME training blocks (those data seed 0 gives a run of this length), in 4 different random orders.

Run from Phase_B: uv run --no-sync python sandbox/order_runs.py [--orders 4] [--tokens 6000000] [--runs sandbox/runs]
Everything else is core.run_one: model seed 0, same model and TrainConfig, same torch.manual_seed placement, validation cache,
device and measures. Results: <runs>/order/o0 .. o3 (resumable), and <runs>/order/summary.jsonl.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from core import BATCH, CONTEXT, HERE, PEAK_LR, TOKENIZER, TOKENS, ZORRO_PER, default_local_data, model_config, pick_device
import train as T
from learning_dynamics.measures import Prepared, copying, pair_accuracy
from model import ModelConstructor
from tokenizer import MyTokenizer

MODEL_SEED, BLOCK_DATA_SEED = 0, 0


class PermutedBlocks:
    """The interface train.train uses: batch_size, context_length and batches(start_batch). Rows of blocks (n, context+1), in the order perm."""

    def __init__(self, blocks: torch.Tensor, perm: torch.Tensor, batch_size: int):
        self.blocks, self.perm, self.batch_size, self.context_length = blocks, perm, batch_size, blocks.shape[1] - 1

    def batches(self, start_batch: int = 0):
        for i in range(start_batch, len(self.perm) // self.batch_size):
            rows = self.blocks[self.perm[i * self.batch_size:(i + 1) * self.batch_size]]
            yield rows[:, :-1].contiguous(), rows[:, 1:].contiguous()


def collect_blocks(loader, steps: int) -> torch.Tensor:
    """The first `steps` batches of the loader as one (steps * batch, context + 1) tensor of blocks."""
    rows = []
    for i, (x, y) in enumerate(loader.batches()):
        rows.append(torch.cat([x, y[:, -1:]], dim=1))
        if i + 1 == steps:
            break
    if len(rows) < steps:
        raise RuntimeError(f"the loader gave only {len(rows)} of {steps} batches")
    return torch.cat(rows)


def check_blocks(blocks: torch.Tensor, loader, steps: int) -> None:
    """Identity order reproduces m0_d0's batches (whole run, and from a resume point); a permuted order is the same multiset."""
    ident = PermutedBlocks(blocks, torch.arange(len(blocks)), loader.batch_size)
    count = 0
    for (a, b), (c, d) in zip(ident.batches(), loader.batches()):
        assert torch.equal(a, c) and torch.equal(b, d), f"identity order differs from the loader at batch {count}"
        count += 1
    assert count == steps, f"compared {count} batches, expected {steps}"
    resume = steps // 2
    assert torch.equal(next(ident.batches(start_batch=resume))[0], next(loader.batches(start_batch=resume))[0]), "resume point differs"
    key = lambda t: sorted(map(tuple, t.tolist()))
    base = key(blocks)
    for seed in range(4):
        perm = torch.randperm(len(blocks), generator=torch.Generator().manual_seed(seed))
        assert not torch.equal(perm, torch.arange(len(blocks))) and key(blocks[perm]) == base, "not a permutation of the same blocks"
    print(f"check ok: {steps} identity batches equal the data-seed-0 loader's; permutations are the same multiset of {len(blocks)} blocks", flush=True)


def run_order(order_seed: int, blocks: torch.Tensor, out: Path, tokens: int, cache: Path, device: str | None = None, zorro_per: int = ZORRO_PER) -> dict:
    out = Path(out)
    if (out / "result.json").exists():
        return json.loads((out / "result.json").read_text())
    dev = pick_device(device)
    tok = MyTokenizer.load(str(TOKENIZER))
    steps = max(10, tokens // (BATCH * CONTEXT))
    config = T.TrainConfig(total_steps=steps, peak_lr=PEAK_LR, optimizer="muon", fp16=False, eval_every=max(1, steps // 10),
                           log_every=max(1, steps // 20), save_every=max(50, steps // 4))
    _, val, settings = T.build_data("tinystories", tok, BATCH, CONTEXT, MODEL_SEED, local_data=default_local_data(),
                                    cache_dir=cache, data_seed=BLOCK_DATA_SEED)
    settings["order_seed"] = order_seed  # saved with the checkpoint, so a resume with another order is refused
    perm = torch.randperm(len(blocks), generator=torch.Generator().manual_seed(order_seed))
    loader = PermutedBlocks(blocks, perm, BATCH)
    torch.manual_seed(MODEL_SEED)
    model = ModelConstructor(model_config(len(tok.vocab), CONTEXT)).to(dev)
    n_params = model.num_params()
    resume = (out / "latest.pt").exists()
    start = time.perf_counter()
    reached = T.train(model, loader, val, config, out, settings, resume=resume)
    minutes = (time.perf_counter() - start) / 60
    if reached < steps:
        raise RuntimeError(f"stopped at step {reached} of {steps}")
    prepared = Prepared(tok, val, [1] * len(tok.vocab), pairs_per=zorro_per)
    zorro = pair_accuracy(model, *prepared.zorro)["overall"]
    copy = copying(model, prepared.copy_sequences)
    curve = [(r["step"], r["val_loss"]) for r in map(json.loads, (out / "log.jsonl").read_text().splitlines()) if "val_loss" in r]
    row = dict(model_seed=MODEL_SEED, data_seed=BLOCK_DATA_SEED, order_seed=order_seed, params=n_params, steps=steps, tokens=steps * BATCH * CONTEXT,
               final_val_loss=curve[-1][1], copy_first=copy["first_copy"], copy_loss=copy["second_copy"], zorro=zorro,
               val_curve=curve, train_minutes=minutes, device=str(dev))
    (out / "result.json").write_text(json.dumps(row))
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=TOKENS)
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    runs = Path(args.runs)
    order_dir = runs / "order"
    order_dir.mkdir(parents=True, exist_ok=True)
    steps = max(10, args.tokens // (BATCH * CONTEXT))
    blocks_path = order_dir / f"blocks_d{BLOCK_DATA_SEED}_{steps}.pt"
    tok = MyTokenizer.load(str(TOKENIZER))
    loader, _, _ = T.build_data("tinystories", tok, BATCH, CONTEXT, MODEL_SEED, local_data=default_local_data(),
                                cache_dir=runs / "cache", data_seed=BLOCK_DATA_SEED)
    if blocks_path.exists():
        blocks = torch.load(blocks_path, weights_only=True)
    else:
        blocks = collect_blocks(loader, steps)
        torch.save(blocks, blocks_path)
    check_blocks(blocks, loader, steps)
    rows = []
    for o in range(args.orders):
        t = time.perf_counter()
        row = run_order(o, blocks, order_dir / f"o{o}", args.tokens, runs / "cache", args.device)
        rows.append(row)
        (order_dir / "summary.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"== order seed {o}: val {row['final_val_loss']:.4f}, copy {row['copy_loss']:.3f}, zorro {row['zorro']:.3f} ({time.perf_counter() - t:.0f} s)", flush=True)
