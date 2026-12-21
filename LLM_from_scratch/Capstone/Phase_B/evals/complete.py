"""Complete the fixed story beginnings with each checkpoint; save DIR/completions.jsonl.

Run (from Phase_B): uv run --no-sync python evals/complete.py --checkpoints a.pt b.pt --out evals/out/run1
Temperature 0.8, top-k 50, seed = prompt id, up to 200 new tokens, stops at end of document.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PHASE_B = HERE.parent
sys.path.insert(0, str(PHASE_B))

from generate import decode, generate, load_checkpoint  # noqa: E402
from tokenizer import END_OF_DOC_ID, MyTokenizer  # noqa: E402


def complete_all(model, tokenizer, prompts, max_new=200, temperature=0.8, top_k=50, device="cpu"):
    for item in prompts:
        ids = tokenizer.tokenize(item["prompt"], end_of_doc=False) or [END_OF_DOC_ID]
        gen = torch.Generator(device="cpu").manual_seed(int(item["id"]))
        new = generate(model, ids, max_new, temperature, top_k, generator=gen)
        yield item["id"], decode(tokenizer, new)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prompts", default=str(HERE / "prompts.json"))
    p.add_argument("--tokenizer", default=str(PHASE_B / "tokenizer.json"))
    p.add_argument("--max-new", type=int, default=200)
    p.add_argument("--limit", type=int, default=None, help="only the first N prompts (for tests)")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    prompts = json.loads(Path(args.prompts).read_text())[: args.limit]
    tokenizer = MyTokenizer.load(args.tokenizer)
    have = hashlib.sha256(json.dumps(tokenizer.vocab).encode()).hexdigest()[:8]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "completions.jsonl", "w") as f:
        for ckpt in args.checkpoints:
            saved, model = load_checkpoint(ckpt, device)
            want = (saved.get("data") or {}).get("tokenizer")
            if want is not None and want != have:
                raise SystemExit(f"{ckpt} was trained with tokenizer {want}, but {args.tokenizer} is {have}")
            for pid, text in complete_all(model, tokenizer, prompts, args.max_new, device=device):
                f.write(json.dumps({"checkpoint": ckpt, "prompt_id": pid, "completion": text}, ensure_ascii=False) + "\n")
                f.flush()
            print(f"{ckpt}: {len(prompts)} completions")


if __name__ == "__main__":
    main()
