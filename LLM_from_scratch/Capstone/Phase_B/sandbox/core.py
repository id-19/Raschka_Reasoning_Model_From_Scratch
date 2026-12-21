"""One sandbox run: a ~300k-parameter vanilla model on 1,024-token TinyStories, with its own model seed and data seed."""
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import train as T
from learning_dynamics.measures import Prepared, copying
from model import VANILLA, ModelConstructor
from tokenizer import MyTokenizer


def default_local_data() -> str:
    """The folder of TinyStories parquet files: $TINYSTORIES_LOCAL, else the Hugging Face cache copy (found through huggingface_hub)."""
    if os.environ.get("TINYSTORIES_LOCAL"):
        return os.environ["TINYSTORIES_LOCAL"]
    from huggingface_hub import snapshot_download
    return str(Path(snapshot_download("roneneldan/TinyStories", repo_type="dataset", local_files_only=True, allow_patterns=["data/train-*.parquet"])) / "data")


TOKENIZER = HERE / "tokenizer_1k.json"
CONTEXT, BATCH, PEAK_LR = 256, 32, 2e-3
TOKENS = 6_000_000
ZORRO_PER = 200  # pairs per phenomenon (23 phenomena)


def model_config(vocab: int, context: int = CONTEXT):
    # embed 64, 4 blocks, 4 heads of width 16, 2 kv heads, tied embeddings; d_ff picked to land near 300k
    return replace(VANILLA, vocab_size=vocab, context_length=context, num_blocks=4, embed_dim=64, qkv_dim=64,
                   n_heads=4, n_heads_kv=2, d_ff=232)


def pick_device(name: str | None = None) -> torch.device:
    return torch.device(name or "cpu")  # at batch 32 cpu beats mps


def run_one(model_seed: int, data_seed: int, out: Path, tokens: int = TOKENS, batch: int = BATCH, context: int = CONTEXT,
            device: str | None = None, zorro_per: int = ZORRO_PER, cache: Path | None = None, local_data: str | None = None) -> dict:
    """Train (resumable) and measure. Returns the summary row; also written to out/result.json."""
    out = Path(out)
    result_path = out / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    dev = pick_device(device)
    tok = MyTokenizer.load(str(TOKENIZER))
    steps = max(10, tokens // (batch * context))
    config = T.TrainConfig(total_steps=steps, peak_lr=PEAK_LR, optimizer="muon", fp16=False, eval_every=max(1, steps // 10),
                           log_every=max(1, steps // 20), save_every=max(50, steps // 4))
    loader, val, settings = T.build_data("tinystories", tok, batch, context, model_seed, local_data=local_data or default_local_data(),
                                         cache_dir=cache or HERE / "runs" / "cache", data_seed=data_seed)
    torch.manual_seed(model_seed)
    model = ModelConstructor(model_config(len(tok.vocab), context)).to(dev)
    n_params = model.num_params()
    resume = (out / "latest.pt").exists()
    start = time.perf_counter()
    reached = T.train(model, loader, val, config, out, settings, resume=resume)
    minutes = (time.perf_counter() - start) / 60
    if reached < steps:
        raise RuntimeError(f"stopped at step {reached} of {steps}")
    prepared = Prepared(tok, val, [1] * len(tok.vocab), pairs_per=zorro_per)
    from learning_dynamics.measures import pair_accuracy
    zorro = pair_accuracy(model, *prepared.zorro)["overall"]
    copy = copying(model, prepared.copy_sequences)
    curve = [(r["step"], r["val_loss"]) for r in map(json.loads, (out / "log.jsonl").read_text().splitlines()) if "val_loss" in r]
    row = dict(model_seed=model_seed, data_seed=data_seed, params=n_params, steps=steps, tokens=steps * batch * context,
               final_val_loss=curve[-1][1], copy_first=copy["first_copy"], copy_loss=copy["second_copy"], zorro=zorro,
               val_curve=curve, train_minutes=minutes, device=str(dev))
    result_path.write_text(json.dumps(row))
    return row
