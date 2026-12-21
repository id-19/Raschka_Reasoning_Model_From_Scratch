"""Tiny CPU test of the eval pipeline. Run (from Phase_B): uv run --no-sync python evals/test_evals.py"""

import json
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import blind
import complete
import unblind
from model import ModelConfig, ModelConstructor
from tokenizer import MyTokenizer


def test_pipeline():
    tok = MyTokenizer.load(str(HERE.parent / "tokenizer.json"))
    prompts = json.loads((HERE / "prompts.json").read_text())
    assert len(prompts) == 50
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        ckpts = []
        for name, seed in (("alpha", 0), ("beta", 1)):
            torch.manual_seed(seed)
            cfg = ModelConfig(vocab_size=len(tok.vocab), context_length=64, layout="G", num_blocks=1,
                              embed_dim=32, qkv_dim=32, n_heads=2, n_heads_kv=1, d_ff=64)
            path = t / f"{name}.pt"
            torch.save({"model_config": cfg.__dict__, "model": ModelConstructor(cfg).state_dict()}, path)
            ckpts.append(str(path))
        sys.argv = ["complete", "--checkpoints", *ckpts, "--out", str(t / "out"), "--limit", "3", "--max-new", "8", "--device", "cpu"]
        complete.main()
        comp = t / "out" / "completions.jsonl"
        rows = [json.loads(x) for x in comp.read_text().splitlines()]
        assert len(rows) == 6
        sys.argv = ["blind", "--completions", str(comp), "--per-batch", "3"]
        blind.main()
        bdir = t / "out" / "blind"
        key = json.loads((bdir / "key.json").read_text())
        assert len(key) == 6
        for f in bdir.glob("batch_*.txt"):
            text = f.read_text()
            assert "alpha" not in text and "beta" not in text and "key.json" not in text and ".pt" not in text
        assert (bdir / "RUBRIC.md").exists() and len(list(bdir.glob("batch_*.txt"))) == 2
        # fake grades: alpha items score 8, beta items score 4; one alpha item graded twice
        lines, second = [], []
        for i, (item, v) in enumerate(key.items()):
            s = 8 if v["checkpoint"].endswith("alpha.pt") else 4
            g = {"id": item, "grammar": s, "consistency": s, "plot": s, "creativity": s, "flag": "degenerate" if s == 4 else "", "note": ""}
            lines.append(json.dumps(g))
            if i == 0:
                second.append(json.dumps({**g, "grammar": s + 2}))
        (t / "g1.jsonl").write_text("\n".join(lines))
        (t / "g2.jsonl").write_text("\n".join(second))
        sys.argv = ["unblind", "--dir", str(t / "out"), "--grades", str(t / "g1.jsonl"), str(t / "g2.jsonl")]
        unblind.main()
        s = json.loads((t / "out" / "grades_summary.json").read_text())
        by = {k.split("/")[-1]: v for k, v in s["checkpoints"].items()}
        first_ckpt = key[next(iter(key))]["checkpoint"].split("/")[-1]
        assert by["beta.pt"]["n_graded"] == 3 and by["alpha.pt"]["n_graded"] == 3
        assert by["beta.pt"]["plot"]["mean"] == 4 and by["beta.pt"]["flag_rate"] == 1.0
        assert by["alpha.pt"]["flag_rate"] == 0.0 and by["alpha.pt"]["plot"]["mean"] == 8
        expect = 8 + (2 / 3 if first_ckpt == "alpha.pt" else 0)  # doubled item's grammar averaged
        got = by["alpha.pt"]["grammar"]["mean"] if first_ckpt == "alpha.pt" else by["beta.pt"]["grammar"]["mean"]
        assert abs(got - ((8 if first_ckpt == "alpha.pt" else 4) + 1 / 3)) < 1e-9, got
        assert s["agreement"]["n_double_graded"] == 1 and s["agreement"]["grammar"] == 2
    print("all tests passed")


if __name__ == "__main__":
    test_pipeline()
