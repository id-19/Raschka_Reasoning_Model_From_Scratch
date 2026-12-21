"""Which batch size and KDA chunk give the most tokens per second? Random token ids, no data loading.

On a T4:    python speed_sweep.py
Try on CPU: python speed_sweep.py --device cpu --quick

It uses the real make_optimizers and train_step. For every model, batch (and chunk, hybrid only) it builds the
model fresh, runs warm-up steps, times the next steps, then times the optimizers alone in a few more steps.
Prints one line per combination as it goes, and one JSON line at the end.
"""
import argparse
import gc
import json
import time
from dataclasses import replace

import torch

from kda_kernels import IMPLS, set_kda_impl
from model import HYBRID, VANILLA, ModelConfig, ModelConstructor
from train import TrainConfig, make_optimizers, train_step

TINY = ModelConfig(vocab_size=50, context_length=32, num_blocks=4, embed_dim=32, qkv_dim=32, n_heads=4, n_heads_kv=2, d_ff=48)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(model_config: ModelConfig, batch: int, device: torch.device, warmup: int, steps: int, opt_steps: int) -> dict:
    """Returns tokens_per_s, ms_per_step, peak_gb, optimizer_share and skipped for one combination."""
    fp16 = device.type == "cuda"
    config = TrainConfig(total_steps=1000, fp16=fp16)
    context = model_config.context_length
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(0)
    model = ModelConstructor(model_config).to(device)
    optimizers = make_optimizers(model, config)
    scaler = torch.amp.GradScaler(device.type, init_scale=1024.0, enabled=fp16)  # a low start: no skipped steps while timing
    inputs = torch.randint(0, model_config.vocab_size, (batch, context), device=device)
    targets = torch.randint(0, model_config.vocab_size, (batch, context), device=device)
    lr = 1e-4

    def step() -> bool:
        return train_step(model, optimizers, scaler, inputs, targets, config, lr)[2]

    for _ in range(warmup):
        step()
    sync(device)
    start, skipped = time.perf_counter(), 0
    for _ in range(steps):
        skipped += step()
    sync(device)
    seconds = (time.perf_counter() - start) / steps
    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0

    # Separate steps: the hooks wait for the GPU before each clock read, which slows the step a little.
    inside = [0.0, 0.0]  # time spent in optimizer.step, time of the pre-hook

    def before(optimizer, args, kwargs) -> None:
        sync(device)
        inside[1] = time.perf_counter()

    def after(optimizer, args, kwargs) -> None:
        sync(device)
        inside[0] += time.perf_counter() - inside[1]

    for optimizer in optimizers:
        optimizer.register_step_pre_hook(before)
        optimizer.register_step_post_hook(after)
    sync(device)
    start = time.perf_counter()
    for _ in range(opt_steps):
        step()
    sync(device)
    share = inside[0] / (time.perf_counter() - start)
    return dict(tokens_per_s=batch * context / seconds, ms_per_step=1000 * seconds, peak_gb=peak_gb,
                optimizer_share=share, skipped=skipped)


def free(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="hybrid,vanilla", help="comma separated: hybrid, vanilla")
    parser.add_argument("--batches", default="8,16,32,64,128")
    parser.add_argument("--chunks", default="32,64,128,256", help="hybrid only")
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--steps", type=int, default=10, help="timed steps, at least 10 on a real run")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--opt-steps", type=int, default=3, help="extra steps that time the optimizers alone")
    parser.add_argument("--max-minutes", type=float, default=7.0, help="stop starting new combinations after this long")
    parser.add_argument("--kda-impl", choices=IMPLS, default="plain", help="how the KDA kernel runs (hybrid only)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--quick", action="store_true", help="tiny model, small batches, few steps: to try the script on a CPU")
    args = parser.parse_args()

    device = torch.device(args.device)
    set_kda_impl(args.kda_impl)
    if args.quick:
        args.batches, args.chunks, args.context, args.steps, args.warmup, args.opt_steps = "2,4", "8,16", 32, 3, 1, 2
    batches = [int(x) for x in args.batches.split(",")]
    chunks = [int(x) for x in args.chunks.split(",")]
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    print(f"{gpu} | torch {torch.__version__} | context {args.context} | {args.steps} timed steps | kda {args.kda_impl}", flush=True)

    plan = []  # (model name, chunk, batch)
    for name in args.models.split(","):
        for chunk in (chunks if name == "hybrid" else [None]):
            plan += [(name, chunk, batch) for batch in batches]
    results, failed, begin = [], set(), time.perf_counter()
    for name, chunk, batch in plan:
        label = f"{name:7s} chunk {chunk or '-':>3} batch {batch:>3}"
        if (name, chunk) in failed:
            print(f"{label}: skipped, a smaller batch ran out of memory", flush=True)
            continue
        if time.perf_counter() - begin > 60 * args.max_minutes:
            print(f"{label}: skipped, over --max-minutes", flush=True)
            continue
        base = TINY if args.quick else HYBRID if name == "hybrid" else VANILLA
        if name == "vanilla" and args.quick:
            base = replace(base, layout="G")
        model_config = replace(base, context_length=args.context, **({"kda_chunk": chunk} if chunk else {}))
        row = dict(model=name, chunk=chunk, batch=batch)
        try:
            row.update(measure(model_config, batch, device, args.warmup, args.steps, args.opt_steps))
        except torch.OutOfMemoryError:
            failed.add((name, chunk))
            row["error"] = "out of memory"
            print(f"{label}: OUT OF MEMORY", flush=True)
        else:
            print(f"{label}: {row['tokens_per_s']:>8,.0f} tok/s | {row['ms_per_step']:>7.1f} ms/step | peak {row['peak_gb']:.2f} GB | "
                  f"optimizer {row['optimizer_share']:.0%} of the step | skipped {row['skipped']}", flush=True)
        results.append(row)
        free(device)  # after the except block, so the traceback no longer holds the model
    print(json.dumps(dict(gpu=gpu, torch=torch.__version__, context=args.context, results=results)))


if __name__ == "__main__":
    main()
