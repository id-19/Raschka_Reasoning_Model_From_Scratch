"""Check for followups.py and eval_on_clean.py. Run from Phase_B:

uv run --no-sync python -m ablations.test_followups

A winner file is expanded into the two follow-up files (five with the optional cleaned runs); a cleaned one is scaled down to a tiny model and 10 steps and run
through run.py (clean transform, drop_bad skip); then eval_on_clean scores its checkpoint and a raw run's on one common set.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ablations import followups
from ablations.test_ablations import FIXTURE, HERE, TINY

WINNER = "lr_2e-3_wu10"


def five_files_differ_only_in_seeds_and_data():
    winner = json.loads((HERE / "ablations" / f"{WINNER}.json").read_text())
    assert sorted(followups.followups(winner, WINNER)) == [f"{WINNER}_s1", f"{WINNER}_s2"]  # the default: raw data only
    files = followups.followups(winner, WINNER, clean_too=True)
    assert sorted(files) == [f"{WINNER}_{x}" for x in ["clean_s0", "clean_s1", "clean_s2", "s1", "s2"]]
    assert winner["pretrain"]["seed"] == 0 and "transform" not in winner  # the winner is not changed
    for label, s in files.items():
        seed = int(label[-1])
        assert s["pretrain"]["seed"] == seed and s["pretrain"]["data_seed"] == seed
        assert s["out"] == f"runs/followup_{label}"
        same = {k: v for k, v in s["pretrain"].items() if k not in ("seed", "data_seed")}
        assert same == {k: v for k, v in winner["pretrain"].items() if k not in ("seed", "data_seed")}  # tokens, schedule, lr
        assert s["model"] == winner["model"] and s["tokenizer"] == winner["tokenizer"]
        if "clean" in label:
            assert s["transform"] == "data_check.hooks:clean" and s["skip"] == "data_check.hooks:drop_bad"
            assert s["data"] == [{"source": followups.DEDUP, "weight": 1.0}]
        else:
            assert "transform" not in s and "skip" not in s and s["data"] == winner["data"]


def cli_writes_the_files():
    with tempfile.TemporaryDirectory() as tmp:
        done = subprocess.run([sys.executable, "-m", "ablations.followups", "--from", f"ablations/{WINNER}.json", "--out-dir", tmp, "--clean"], cwd=HERE, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-1500:]
        assert len(list(Path(tmp).glob("*.json"))) == 5
        done = subprocess.run([sys.executable, "-m", "ablations.followups", "--from", f"ablations/{WINNER}.json", "--out-dir", tmp + "/plain"], cwd=HERE, capture_output=True, text=True)
        assert len(list(Path(tmp, "plain").glob("*.json"))) == 2


def clean_run_then_eval_on_one_set():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        stories = [json.loads(line)["text"] for line in FIXTURE.read_text().splitlines()]
        pq.write_table(pa.table({"text": [f"Mia number {i} went out. {stories[i % len(stories)]}" for i in range(4000)]}), tmp / "train-0.parquet")
        winner = json.loads((HERE / "ablations" / f"{WINNER}.json").read_text())
        checkpoints = []
        for label, s in followups.followups(winner, WINNER, clean_too=True).items():
            if label not in (f"{WINNER}_s1", f"{WINNER}_clean_s1"):
                continue
            s.update(out=str(tmp / label), device="cpu")
            s["model"]["overrides"] = TINY
            s["data"] = [{"source": str(FIXTURE), "weight": 1.0}]
            s["pretrain"].update(steps=10, batch=4, context=32, fp16=False, eval_every=5, save_every=10)
            (tmp / f"{label}.json").write_text(json.dumps(s))
            done = subprocess.run([sys.executable, "run.py", "--settings", str(tmp / f"{label}.json")], cwd=HERE, capture_output=True, text=True)
            assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
            checkpoints.append(str(tmp / label / "pretrain" / "latest.pt"))
        assert "data_check.hooks:clean" in (tmp / f"{WINNER}_clean_s1.json").read_text()
        done = subprocess.run([sys.executable, "-m", "ablations.eval_on_clean", "--checkpoints", *checkpoints, "--data", str(tmp / "train-*.parquet"),
                               "--batches", "1", "--device", "cpu", "--out", str(tmp / "r.json")], cwd=HERE, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
        results = json.loads((tmp / "r.json").read_text())
        assert len(results) == 2 and all(r["step"] == 10 and 0 < r["val_loss"] < 20 for r in results), results
        assert "1 batches" in done.stdout


CHECKS = [five_files_differ_only_in_seeds_and_data, cli_writes_the_files, clean_run_then_eval_on_one_set]

if __name__ == "__main__":
    passed = 0
    for check in CHECKS:
        try:
            check()
        except Exception as e:
            print(f"FAIL  {check.__name__}: {type(e).__name__} {e}")
        else:
            passed += 1
            print(f"ok    {check.__name__}")
    print(f"{passed}/{len(CHECKS)} passed")
