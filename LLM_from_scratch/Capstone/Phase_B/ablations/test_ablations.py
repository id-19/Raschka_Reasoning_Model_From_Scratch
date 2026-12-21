"""Check for the sweep. Run from Phase_B:

uv run --no-sync python -m ablations.test_ablations

Two sweep settings (one Muon, one AdamW) scaled down to a tiny model and 20 steps run through run.py, then compare.py reads them.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
FIXTURE = HERE / "tests/fixtures/smoke_text.jsonl"
TINY = {"num_blocks": 2, "embed_dim": 32, "qkv_dim": 32, "n_heads": 4, "n_heads_kv": 2, "d_ff": 48}


def tiny(name: str, tmp: Path) -> Path:
    s = json.loads((HERE / "ablations" / f"{name}.json").read_text())
    s.update(out=str(tmp / f"ablation_{name}"), device="cpu")
    s["model"]["overrides"] = TINY
    s["data"] = [{"source": str(FIXTURE), "weight": 1.0}]
    s["pretrain"].update(steps=20, batch=4, context=32, fp16=False, eval_every=5, save_every=10)
    path = tmp / f"{name}.json"
    path.write_text(json.dumps(s))
    return path


def main() -> None:
    names = ["lr_2e-3_wu10", "adamw_lr_1e-3"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name in names:
            done = subprocess.run([sys.executable, "run.py", "--settings", str(tiny(name, tmp))], cwd=HERE, capture_output=True, text=True)
            assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
            assert "wsd" in (tmp / f"ablation_{name}" / "preflight.txt").read_text()  # preflight checked the wsd schedule
            rows = [json.loads(l) for l in (tmp / f"ablation_{name}" / "pretrain" / "log.jsonl").read_text().splitlines()]
            lrs = [r["lr"] for r in rows if r.get("lr")]
            peak = json.loads(tiny(name, tmp).read_text())["pretrain"]["peak_lr"]
            assert abs(max(lrs) - peak) < 1e-12 and lrs[-1] < peak / 5, lrs  # reached the peak, then decayed
            assert [r["step"] for r in rows if "val_loss" in r] == [0, 5, 10, 15, 20]
        done = subprocess.run([sys.executable, "-m", "ablations.compare", "--runs", *[str(tmp / f"ablation_{n}") for n in names], "--out", str(tmp / "plots")],
                              cwd=HERE, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
        assert all(n in done.stdout for n in names) and "best lr for muon" in done.stdout and "best lr for adamw" in done.stdout, done.stdout
        assert (tmp / "plots" / "val_curves.png").stat().st_size > 0 and (tmp / "plots" / "final_vs_lr.png").stat().st_size > 0
        print(done.stdout)
    print("1/1 passed")


if __name__ == "__main__":
    main()
