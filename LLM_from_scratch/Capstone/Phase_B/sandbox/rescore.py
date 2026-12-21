"""Score the final checkpoint of all 20 runs (16 grid + 4 order) on larger test sets, the same for every run.

Run from Phase_B, after the training runs: uv run --no-sync python sandbox/rescore.py [--runs sandbox/runs]
Larger sets (the training-time ones are in each result.json):
  validation loss: 160 batches of 8 x 256 (10x the 16 used in training), same held-out rule (train.is_val: 1 document in 100), its own seed (2);
  Zorro: every pair in data/zorro.jsonl (training-time: 200 per phenomenon);
  copying: 3000 random sequences of 50 tokens, seed 1 (training-time: 300, seed 0).
Zorro and copying do not read the validation text at all, so "large" means a larger pair / sequence set.
Writes <runs>/rescore.json: {run name: {...}}.
"""
import argparse
import json
from pathlib import Path

import torch

from core import CONTEXT, HERE, TOKENIZER, default_local_data, model_config, pick_device
import train as T
from data_loader import DataLoader
from learning_dynamics.measures import Prepared, copying, pair_accuracy
from model import ModelConstructor
from text_loader import TextLoader
from tokenizer import MyTokenizer

BIG_BATCHES, BIG_SEED, COPY_N, COPY_SEED = 160, 2, 3000, 1


def big_val(tok: MyTokenizer, cache: Path, local_data: str):
    path = cache / f"val_big_tinystories_{BIG_BATCHES}x8x{CONTEXT}_seed{BIG_SEED}.pt"
    if path.exists():
        return torch.load(path, weights_only=True)
    loader = DataLoader(TextLoader([], [str(Path(local_data) / "train-*.parquet")]), tok, T.VAL_ROWS, CONTEXT, T.MAX_CHARS, split="val",
                        val_every=T.VAL_EVERY, shuffle_blocks=1, per_piece=1000, seed=BIG_SEED)
    batches = []
    for pair in loader.batches():
        batches.append(pair)
        if len(batches) == BIG_BATCHES:
            break
    assert len(batches) == BIG_BATCHES
    torch.save(batches, path)
    return batches


def load_final(run: Path, vocab: int, dev):
    saved = torch.load(run / "latest.pt", map_location="cpu", weights_only=True)
    config = T.TrainConfig(**saved["train_config"])
    model = ModelConstructor(model_config(vocab, CONTEXT)).to(dev)
    optimizers = T.make_optimizers(model, config)
    step, _ = T.load_checkpoint(run / "latest.pt", model, optimizers, torch.amp.GradScaler(dev.type, enabled=False), config, saved["data"])
    assert step == config.total_steps, f"{run} is at step {step}, not the end"
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    runs = Path(args.runs)
    dev = pick_device(args.device)
    tok = MyTokenizer.load(str(TOKENIZER))
    small = torch.load(next((runs / "cache").glob("val_tinystories_8x256_*.pt")), weights_only=True)
    big = big_val(tok, runs / "cache", default_local_data())
    key = lambda batches: {tuple(row) for x, _ in batches for row in x.tolist()}
    print(f"big validation set: {len(big)} batches, {sum(x.numel() for x, _ in big):,} tokens; blocks shared with the small set: {len(key(big) & key(small))}", flush=True)
    prepared = Prepared(tok, big, [1] * len(tok.vocab), pairs_per=None)
    zorro_pairs, zorro_encoded = prepared.zorro
    base_vocab = len(tok.vocab) - len(tok.special)
    copy_sequences = torch.randint(2, base_vocab, (COPY_N, 50), generator=torch.Generator().manual_seed(COPY_SEED))
    names = [f"m{m}_d{d}" for m in range(4) for d in range(4)] + [f"order/o{o}" for o in range(4)]
    out = {}
    for name in names:
        run = runs / name
        model = load_final(run, len(tok.vocab), dev)
        small_row = json.loads((run / "result.json").read_text())
        z = pair_accuracy(model, zorro_pairs, zorro_encoded)["overall"]
        c = copying(model, copy_sequences)
        out[name] = dict(val_small=small_row["final_val_loss"], val_big=T.evaluate(model, big, False), val_small_recomputed=T.evaluate(model, small, False),
                         zorro_small=small_row["zorro"], zorro_big=z, copy_small=small_row["copy_loss"], copy_big=c["second_copy"],
                         copy_first_small=small_row["copy_first"], copy_first_big=c["first_copy"],
                         model_seed=small_row["model_seed"], data_seed=small_row["data_seed"], order_seed=small_row.get("order_seed"))
        print(name, {k: round(v, 4) for k, v in out[name].items() if isinstance(v, float)}, flush=True)
    (runs / "rescore.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {runs / 'rescore.json'}; {len(zorro_pairs)} zorro pairs, {COPY_N} copy sequences")
