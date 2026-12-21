"""Validation loss of several checkpoints on ONE common validation set: the held-out stories, cleaned and deduplicated.
Raw-trained and cleaned-trained models are then scored on the same text. Run from Phase_B:

uv run --no-sync python -m ablations.eval_on_clean --checkpoints runs/*/pretrain/latest.pt --data "/content/tinystories/data/train-*.parquet"

Held out = data_loader.is_val on the RAW text, as in training. Each is cleaned (clean_story), dropped if keep_story rejects it,
and dropped if an earlier one is the same. All checkpoints need the same tokenizer and context length.
"""
import argparse
import glob
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch

from data_check.clean import clean_story, dedup, keep_story
from data_loader import is_val
from generate import load_checkpoint
from tokenizer import MyTokenizer
from train import VAL_EVERY, VAL_ROWS, evaluate


def tokenizer_hash(tokenizer: MyTokenizer) -> str:
    return hashlib.sha256(json.dumps(tokenizer.vocab).encode()).hexdigest()[:8]  # as in train.build_data


def held_out(files: list[str], limit: int):
    """Up to limit held-out raw stories, in file order."""
    count = 0
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=5000):
            for text in batch.column("text").to_pylist():
                if text and is_val(text, VAL_EVERY):
                    yield text
                    count += 1
                    if count == limit:
                        return


def common_batches(stories, tokenizer: MyTokenizer, context: int, batches: int):
    """(inputs, targets) batches of VAL_ROWS blocks, cut from the cleaned, deduplicated stories as in data_loader."""
    cleaned = (c for c in map(clean_story, stories) if keep_story(c))
    ids, blocks = [], []
    for text in dedup(cleaned):
        ids += tokenizer.tokenize(text, end_of_doc=True)
        while len(ids) >= context + 1 and len(blocks) < batches * VAL_ROWS:
            blocks.append(ids[: context + 1])
            del ids[:context]
        if len(blocks) == batches * VAL_ROWS:
            break
    rows = [blocks[i : i + VAL_ROWS] for i in range(0, len(blocks) - VAL_ROWS + 1, VAL_ROWS)]
    return [(torch.tensor([b[:-1] for b in r]), torch.tensor([b[1:] for b in r])) for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--data", required=True, help='glob of TinyStories train parquet files, e.g. "/content/tinystories/data/train-*.parquet"')
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--batches", type=int, default=100, help=f"batches of {VAL_ROWS} blocks (training validation uses 16)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default=None, help="also write the results as JSON")
    args = parser.parse_args()

    tokenizer = MyTokenizer.load(args.tokenizer)
    loaded = [(Path(p), *load_checkpoint(p, args.device)) for p in args.checkpoints]
    for path, saved, _ in loaded:
        data = saved["data"]
        if data["tokenizer"] != tokenizer_hash(tokenizer):
            raise SystemExit(f"{path}: trained with another tokenizer than {args.tokenizer}")
        if data["context"] != loaded[0][1]["data"]["context"]:
            raise SystemExit(f"{path}: another context length than {loaded[0][0]}")
    context = loaded[0][1]["data"]["context"]
    files = sorted(glob.glob(args.data))
    if not files:
        raise SystemExit(f"no files match {args.data}")
    batches = common_batches(held_out(files, limit=args.batches * VAL_ROWS * 4), tokenizer, context, args.batches)
    if not batches:
        raise SystemExit("not enough held-out stories for one batch")
    print(f"{len(batches)} batches of {VAL_ROWS} x {context} tokens, cleaned and deduplicated held-out stories")
    results = []
    for path, saved, model in loaded:
        loss = evaluate(model, batches, fp16=False)
        results.append(dict(checkpoint=str(path), step=saved["step"], val_loss=loss))
        print(f"{loss:.4f}  step {saved['step']:>6}  {path}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
