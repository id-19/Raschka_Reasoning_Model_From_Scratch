"""Which KDA path is fastest on this GPU, and is it accurate enough? Measured, not guessed. About 6 minutes on a T4.

On a T4:    python kda_kernel_test.py        (the notebook colab/kda_kernel_test.ipynb installs the library first)
Try on CPU: python kda_kernel_test.py --quick        (skips the library paths, which need CUDA)

The paths (see kda_kernels/kda_impls.py): plain (today's), split (P matmuls in fp16), fla (the library's Triton kernel,
q, k, v in fp16) and fla-fp32 (the same, in fp32).
Part 1, accuracy: identical random inputs at the model's shapes. For each path, the largest absolute difference of the output
  and of the gradients wrt q, k, v, g, beta, against plain in fp32, and against plain in fp64 (the reference).
Part 2, speed: full training steps of the hybrid (the real make_optimizers and train_step, fp16 autocast) at batch 32 and 128,
  after warm-up steps (the library autotunes on its first calls), with the vanilla model as the ruler.
A path that fails prints its error and the rest goes on. One JSON line at the end.
"""
import argparse
import importlib.metadata
import json
import math
import time
import traceback
from dataclasses import replace

import torch
import torch.nn.functional as F

from kda_kernels import IMPLS, chunk_kda, set_kda_impl
from kda_kernels.kda_impls import chunk_kda_fla, chunk_kda_split
from model import HYBRID, VANILLA
from speed_sweep import TINY, free, measure

GRADS = ("q", "k", "v", "g", "beta")
ACCURATE_OUT, ACCURATE_GRAD = 1e-2, 5e-2  # a path is "accurate enough" if every error vs fp64 is under this fraction of the reference's largest value


def describe_environment(device: torch.device) -> bool:
    """Prints versions. Returns True if the library paths can be tried."""
    print(f"torch {torch.__version__} | cuda {torch.version.cuda} | device {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU {torch.cuda.get_device_name(device)} | capability {torch.cuda.get_device_capability(device)}", flush=True)
    for name in ("triton", "flash-linear-attention", "fla-core", "transformers", "einops"):
        try:
            print(f"  {name} {importlib.metadata.version(name)}", flush=True)
        except importlib.metadata.PackageNotFoundError:
            print(f"  {name} not installed", flush=True)
    return device.type == "cuda"


def make_inputs(B: int, H: int, T: int, D: int, fast_decay: bool, seed: int = 0) -> tuple[list[torch.Tensor], torch.Tensor]:
    """fp64 q, k, v, g, beta like the model's (q, k unit length; g = log of a decay in (0, 1)), and a weight for the loss."""
    gen = torch.Generator().manual_seed(seed)
    randn = lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float64)
    q, k = F.normalize(randn(B, H, T, D), dim=-1), F.normalize(randn(B, H, T, D), dim=-1)
    v = randn(B, H, T, D)
    if fast_decay:  # decays near 0.3 to 0.9: the state forgets within a few tokens
        logits = randn(B, H, T, D) * 2
    else:  # the model's start: 1 - decay log-uniform in [0.001, 0.1], plus a little input-dependent noise
        gap = torch.exp(torch.rand(H, 1, D, generator=gen, dtype=torch.float64) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        logits = torch.log((1 - gap) / gap) + 0.5 * randn(B, H, T, D)
    g = F.logsigmoid(logits)
    beta = torch.sigmoid(randn(B, H, T))
    return [q, k, v, g, beta], randn(B, H, T, D)


def run_path(fn, inputs: list[torch.Tensor], weight: torch.Tensor, dtype: torch.dtype, device: torch.device):
    """Output and gradients (fp64, on the CPU) of loss = sum(o * weight)."""
    leaves = [x.detach().to(device=device, dtype=dtype).requires_grad_() for x in inputs]
    o = fn(*leaves)
    (o.double() * weight.to(device)).sum().backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return o.detach().double().cpu(), [x.grad.double().cpu() for x in leaves]


def accuracy(args: argparse.Namespace, device: torch.device, fla_ok: bool) -> dict[str, bool]:
    """Prints the accuracy tables. Returns {path name: accurate enough} for the paths that ran."""
    B, H, T, D, C = (2, 4, 32, 8, 8) if args.quick else (8, 4, 256, 64, 32)
    paths = {  # name -> (function of (q, k, v, g, beta), input dtype, library path?)
        "plain fp32": (lambda *a: chunk_kda(*a, scale=1.0, chunk_size=C)[0], torch.float32, False),
        "split (P in fp16)": (lambda *a: chunk_kda_split(*a, scale=1.0, chunk_size=C, lowp=torch.float16)[0], torch.float32, False),
        "fla fp16 chunk 32": (lambda *a: chunk_kda_fla(*a, 1.0, 32, torch.float16), torch.float32, True),
        "fla fp16 chunk 64": (lambda *a: chunk_kda_fla(*a, 1.0, 64, torch.float16), torch.float32, True),
        "fla fp32 chunk 32": (lambda *a: chunk_kda_fla(*a, 1.0, 32, torch.float32), torch.float32, True),
        "fla fp32 chunk 64": (lambda *a: chunk_kda_fla(*a, 1.0, 64, torch.float32), torch.float32, True),
    }
    verdict: dict[str, bool] = {}
    for case, fast in (("init-like decay", False), ("fast decay", True)):
        inputs, weight = make_inputs(B, H, T, D, fast)
        ref_o, ref_g = run_path(lambda *a: chunk_kda(*a, scale=1.0, chunk_size=C)[0], inputs, weight, torch.float64, device)
        results = {}
        for name, (fn, dtype, needs_library) in paths.items():
            if needs_library and not fla_ok:
                continue
            try:
                results[name] = run_path(fn, inputs, weight, dtype, device)
            except Exception:
                print(f"  {name} FAILED:\n{traceback.format_exc()}", flush=True)
        if "plain fp32" not in results:
            continue
        scale_o, scale_g = ref_o.abs().max().item(), [g.abs().max().item() for g in ref_g]
        print(f"\n{case}: B={B} H={H} T={T} D={D}; reference = plain in fp64; largest |value|: output {scale_o:.3g}, "
              + ", ".join(f"d{n} {s:.3g}" for n, s in zip(GRADS, scale_g)), flush=True)
        for title, base_o, base_g in (("max abs difference against plain fp32", *results["plain fp32"]),
                                       ("max abs difference against plain fp64 (the reference)", ref_o, ref_g)):
            print(f"  {title}\n  {'path':20s} {'output':>10s} " + " ".join(f"{'d' + n:>10s}" for n in GRADS), flush=True)
            for name, (o, grads) in results.items():
                diffs = [(o - base_o).abs().max().item()] + [(a - b).abs().max().item() for a, b in zip(grads, base_g)]
                print(f"  {name:20s} " + " ".join(f"{d:>10.2e}" for d in diffs), flush=True)
        for name, (o, grads) in results.items():
            ok = (o - ref_o).abs().max().item() <= ACCURATE_OUT * scale_o and torch.isfinite(o).all().item() and all(
                (a - b).abs().max().item() <= ACCURATE_GRAD * s for a, b, s in zip(grads, ref_g, scale_g))
            verdict[name] = verdict.get(name, True) and bool(ok)
    return verdict


def timing(args: argparse.Namespace, device: torch.device, fla_ok: bool, begin: float) -> list[dict]:
    batches = [int(x) for x in args.batches.split(",")]
    base = TINY if args.quick else HYBRID
    base = replace(base, context_length=args.context)
    # (label, kda impl, chunk): the plain chunk 32 row is the one to beat
    paths = [("plain", "plain", 32), ("split", "split", 32)]
    if fla_ok:
        paths += [("fla", "fla", 32), ("fla", "fla", 64), ("fla-fp32", "fla-fp32", 32), ("fla-fp32", "fla-fp32", 64)]
    if args.quick:
        paths = [(label, impl, chunk // 4) for label, impl, chunk in paths]  # chunks 8 and 16 for the tiny model
    plan = [(batch, "hybrid", label, impl, chunk) for batch in batches for label, impl, chunk in paths]
    plan += [(batch, "vanilla", "vanilla", "plain", None) for batch in batches]
    results, failed = [], set()
    for batch, model_name, label, impl, chunk in plan:
        name = f"{model_name:7s} {label:8s} chunk {chunk or '-':>3} batch {batch:>3}"
        if (label, chunk) in failed:
            print(f"{name}: skipped, it failed at a smaller batch", flush=True)
            continue
        if time.perf_counter() - begin > 60 * args.max_minutes:
            print(f"{name}: skipped, over --max-minutes", flush=True)
            continue
        if model_name == "vanilla":  # the quick run's tiny vanilla is the tiny hybrid with every block GQA
            config = replace(base, layout="G") if args.quick else replace(VANILLA, context_length=args.context)
        else:
            config = replace(base, kda_chunk=chunk)
        row = dict(model=model_name, path=label, chunk=chunk, batch=batch)
        try:
            set_kda_impl(impl)
            row.update(measure(config, batch, device, args.warmup, args.steps, 0))
        except torch.OutOfMemoryError:
            failed.add((label, chunk))
            row["error"] = "out of memory"
            print(f"{name}: OUT OF MEMORY", flush=True)
        except Exception as error:
            failed.add((label, chunk))
            row["error"] = f"{type(error).__name__}: {error}"
            print(f"{name}: FAILED\n{traceback.format_exc()}", flush=True)
        else:
            print(f"{name}: {row['tokens_per_s']:>8,.0f} tok/s | {row['ms_per_step']:>7.1f} ms/step | peak {row['peak_gb']:.2f} GB | "
                  f"skipped steps {row['skipped']}", flush=True)
        finally:
            set_kda_impl("plain")
        results.append(row)
        free(device)  # after the except block, so the traceback no longer holds the model
    return results


def summary(results: list[dict], verdict: dict[str, bool]) -> None:
    accurate = {"plain": verdict.get("plain fp32", True), "split": verdict.get("split (P in fp16)", True),
                "fla": verdict.get("fla fp16 chunk 32", True) and verdict.get("fla fp16 chunk 64", True),
                "fla-fp32": verdict.get("fla fp32 chunk 32", True) and verdict.get("fla fp32 chunk 64", True)}
    print("\nSummary (tokens per second; x = against plain chunk 32 at the same batch)", flush=True)
    for batch in sorted({r["batch"] for r in results}):
        rows = [r for r in results if r["batch"] == batch and "tokens_per_s" in r]
        plain = next((r for r in rows if r["path"] == "plain"), None)
        for r in sorted(rows, key=lambda r: -r["tokens_per_s"]):
            ratio = f"{r['tokens_per_s'] / plain['tokens_per_s']:.2f}x" if plain and r["model"] == "hybrid" else "   -"
            flag = "" if r["model"] == "vanilla" or accurate.get(r["path"], True) else "  (accuracy outside the limit, see part 1)"
            print(f"  batch {batch:>3}  {r['model']:7s} {r['path']:8s} chunk {r['chunk'] or '-':>3}  {r['tokens_per_s']:>8,.0f} tok/s  "
                  f"{r['ms_per_step']:>7.1f} ms  {r['peak_gb']:.2f} GB  {ratio}{flag}", flush=True)
        hybrid = [r for r in rows if r["model"] == "hybrid" and accurate.get(r["path"], True)]
        if hybrid:
            best = max(hybrid, key=lambda r: r["tokens_per_s"])
            print(f"  -> batch {batch}: fastest accurate hybrid path is {best['path']} chunk {best['chunk']} "
                  f"({best['tokens_per_s']:,.0f} tok/s)", flush=True)
    print(f"(accuracy limits: output error vs fp64 under {ACCURATE_OUT:.0%} and gradient errors under {ACCURATE_GRAD:.0%} of the largest "
          "reference value, in both decay cases; a rule of thumb, read the tables)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", default="32,128")
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--steps", type=int, default=6, help="timed steps")
    parser.add_argument("--warmup", type=int, default=4, help="steps before timing: the library autotunes in the first ones")
    parser.add_argument("--max-minutes", type=float, default=7.0, help="stop starting new combinations after this long")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--quick", action="store_true", help="tiny model and shapes, CPU, no library paths: to try the script away from a GPU")
    args = parser.parse_args()
    begin = time.perf_counter()

    device = torch.device(args.device)
    if args.quick:
        args.batches, args.context, args.steps, args.warmup = "2,4", 32, 2, 1
    fla_ok = describe_environment(device) and not args.quick
    if not fla_ok:
        print("library paths (fla, fla-fp32) skipped: " + ("--quick" if args.quick else "no CUDA GPU"), flush=True)
    else:
        try:  # fail now, with the reason, rather than once per row
            set_kda_impl("fla")
        except RuntimeError as error:
            print(f"library paths skipped: {error}", flush=True)
            fla_ok = False
        finally:
            set_kda_impl("plain")

    print("\n=== Part 1: accuracy ===", flush=True)
    verdict = accuracy(args, device, fla_ok)
    print("\n=== Part 2: speed, full training steps ===", flush=True)
    results = timing(args, device, fla_ok, begin)
    summary(results, verdict)
    print(f"\ntotal {time.perf_counter() - begin:.0f} s")
    print(json.dumps(dict(torch=torch.__version__, device=str(device), accurate=verdict, results=results)))


if __name__ == "__main__":
    main()
