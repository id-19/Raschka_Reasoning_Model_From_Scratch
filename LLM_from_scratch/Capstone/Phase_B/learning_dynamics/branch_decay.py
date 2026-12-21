"""Branch a kept checkpoint (taken mid-run, at peak learning rate) and decay it, so it can stand as a finished model.

Run from Phase_B:
uv run --no-sync python -m learning_dynamics.branch_decay --settings learning_dynamics/study_i0_d0.json --checkpoint runs/dynamics_i0_d0/pretrain/step_000977.pt --out runs/dynamics_i0_d0_branch_8M

Loads the model, optimizers, scaler, random state and data position from the checkpoint, then goes on over the SAME data with a
linear decay from the peak learning rate down to min_lr_frac x peak. The extra steps are 25% of the steps so far, so the decay is
20% of the branch's total steps (a WSD run of the same length). The checkpoint is only read. Writes OUT/latest.pt and OUT/log.jsonl.
--settings is the run's own settings file (it names the data, the tokenizer, skip and transform; the data must be the same).
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

import run as run_module
import train as T
from model import ModelConfig, ModelConstructor
from tokenizer import MyTokenizer

EXTRA_FRACTION = 0.25
DECAY_FRACTION = 0.2  # of the branch's total steps: 0.25 / 1.25


def branch_config(config: T.TrainConfig, step: int) -> T.TrainConfig:
    """The saved config with more steps, and a WSD decay that starts exactly at `step`."""
    extra = max(2, round(EXTRA_FRACTION * step))
    total = step + extra
    # lr_factor takes int(decay_frac * total) steps for the decay: the + 0.5 keeps that equal to extra, whatever the rounding
    branch = replace(config, total_steps=total, schedule="wsd", decay_frac=(extra + 0.5) / total)
    assert T.lr_factor(step, branch) == 1.0 and T.lr_factor(step + 1, branch) < 1.0 and abs(T.lr_factor(total, branch) - config.min_lr_frac) < 1e-12
    return branch


def branch(settings: dict, checkpoint: Path, out: Path, device: torch.device) -> int:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    step = saved["step"]
    p = settings["pretrain"]
    tokenizer = MyTokenizer.load(str(run_module.here(settings["tokenizer"])))
    config = branch_config(T.TrainConfig(**saved["train_config"]), step)
    train_loader, val_batches, data_settings = T.build_data(
        run_module.sources_of(settings), tokenizer, p["batch"], p["context"], p.get("seed", 0), cache_dir=run_module.here(settings["out"]) / "cache",
        skip=run_module.skip_rule(settings), data_seed=p.get("data_seed"), transform=run_module.transform_rule(settings))
    model = ModelConstructor(ModelConfig(**saved["model_config"])).to(device)
    out.mkdir(parents=True, exist_ok=True)
    kept = [line for line in (checkpoint.parent / "log.jsonl").read_text().splitlines(keepends=True) if json.loads(line)["step"] <= step]
    (out / "log.jsonl").write_text("".join(kept))  # the run's history up to the branch point, then the branch
    tokenizer.save(str(out / "tokenizer.json"))
    reached = T.train(model, train_loader, val_batches, config, out, data_settings, resume=True, resume_from=checkpoint,
                      may_differ=("total_steps", "schedule", "decay_frac"))
    tokens = config.total_steps * p["batch"] * p["context"]
    print(f"branch from step {step}: {config.total_steps - step} extra steps, {config.total_steps} in all = {tokens:,} tokens", flush=True)
    return reached


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--settings", required=True, help="the run's settings file")
    parser.add_argument("--checkpoint", required=True, help="a kept step_N.pt")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    branch(json.loads(run_module.here(args.settings).read_text()), Path(args.checkpoint), Path(args.out), torch.device(args.device))


if __name__ == "__main__":
    main()
