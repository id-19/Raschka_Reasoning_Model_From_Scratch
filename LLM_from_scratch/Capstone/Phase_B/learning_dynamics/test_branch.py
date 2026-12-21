"""Check for branch_decay.py. Run from Phase_B: uv run --no-sync python -m learning_dynamics.test_branch

A tiny WSD run keeps a checkpoint at step 12 (peak lr); branching it must: leave the checkpoint untouched, keep the lr
continuous, decay linearly to min_lr_frac x peak over 25% extra steps, and feed the same batches as the original data stream.
"""
import hashlib
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

import run as run_module
import train as T
from learning_dynamics import branch_decay
from ablations.test_ablations import FIXTURE, HERE, TINY
from tokenizer import MyTokenizer

STEP = 12


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def branch_continues_the_run():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        s = json.loads((HERE / "ablations/lr_2e-3_wu10.json").read_text())
        s.update(out=str(tmp / "run"), device="cpu")
        s["model"]["overrides"] = TINY
        s["data"] = [{"source": str(FIXTURE), "weight": 1.0}]
        s["pretrain"].update(steps=20, batch=4, context=32, fp16=False, eval_every=5, save_every=10, log_every=1, keep_tokens=[STEP * 4 * 32], seed=1, data_seed=2)
        (tmp / "s.json").write_text(json.dumps(s))
        done = subprocess.run([sys.executable, "run.py", "--settings", str(tmp / "s.json")], cwd=HERE, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
        source = tmp / "run/pretrain" / f"step_{STEP:06d}.pt"
        before = digest(source)

        seen = []
        real = T.train_step
        T.train_step = lambda model, opt, scaler, inputs, targets, config, lr: (seen.append(inputs.clone()), real(model, opt, scaler, inputs, targets, config, lr))[1]
        try:
            reached = branch_decay.branch(s, source, tmp / "branch", torch.device("cpu"))
        finally:
            T.train_step = real
        extra = round(0.25 * STEP)
        assert reached == STEP + extra and len(seen) == extra
        assert digest(source) == before  # only read
        assert torch.load(tmp / "branch/latest.pt", weights_only=True)["step"] == STEP + extra

        rows = [json.loads(l) for l in (tmp / "branch/log.jsonl").read_text().splitlines()]
        lr = {r["step"]: r["lr"] for r in rows if r.get("lr")}
        peak = s["pretrain"]["peak_lr"]
        assert abs(lr[STEP] - peak) < 1e-12 and [r["step"] for r in rows if r["step"] <= STEP] == list(range(0, STEP + 1))  # history kept
        steps = [lr[STEP + i] for i in range(extra + 1)]
        assert all(a > b for a, b in zip(steps, steps[1:])) and abs(steps[-1] - 0.05 * peak) < 1e-12, steps  # continuous, then linear to min
        deltas = [a - b for a, b in zip(steps[1:], steps[2:])]
        assert max(deltas) - min(deltas) < 1e-12

        tokenizer = MyTokenizer.load(str(run_module.here(s["tokenizer"])))
        p = s["pretrain"]
        loader, _, _ = T.build_data(run_module.sources_of(s), tokenizer, p["batch"], p["context"], p["seed"], cache_dir=tmp / "run/cache", data_seed=p["data_seed"])
        expected = [x for x, _ in itertools.islice(loader.batches(start_batch=STEP), extra)]
        assert all(torch.equal(a, b) for a, b in zip(seen, expected)) and len(expected) == extra  # the same stream, from the right batch


def lr_schedule_for_the_real_sizes():
    base = T.TrainConfig(total_steps=19532, warmup_frac=0.02, schedule="wsd", decay_frac=0.2)
    for step, total in [(977, 1221), (3906, 4882)]:  # about 8M and 32M tokens at 8,192 tokens a step
        c = branch_decay.branch_config(base, step)
        assert c.total_steps == total and T.lr_factor(step, c) == 1.0
        print(f"  step {step}: {total} steps, {total * 8192:,} tokens")


CHECKS = [branch_continues_the_run, lr_schedule_for_the_real_sizes]

if __name__ == "__main__":
    passed = 0
    for check in CHECKS:
        try:
            check()
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"FAIL  {check.__name__}: {type(e).__name__} {e}")
        else:
            passed += 1
            print(f"ok    {check.__name__}")
    print(f"{passed}/{len(CHECKS)} passed")
