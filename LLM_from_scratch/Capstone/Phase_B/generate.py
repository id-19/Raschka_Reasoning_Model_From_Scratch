"""Generate text from a training checkpoint.

Loads the model and tokenizer, continues a prompt token by token, and prints each sample.
Run: uv run --no-sync python generate.py --checkpoint runs/xxx/latest.pt --prompt "Once upon a time"
     --max-new 200 --temperature 0.8 --top-k 50 --seed 0 --samples 3
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from model import ModelConfig, ModelConstructor
from tokenizer import END_OF_DOC_ID, MyTokenizer

HERE = Path(__file__).resolve().parent


def decode(tokenizer, ids) -> str:
    """Join the text each id stands for. Reserved ids (end of document, unknown) are skipped."""
    return "".join(tokenizer.vocab[i] for i in ids if i > 1)


@torch.no_grad()
def generate(model, ids, max_new_tokens, temperature=1.0, top_k=None, end_id=END_OF_DOC_ID, generator=None) -> list[int]:
    """Continue the prompt ids; return only the new ids (the end id is not included). end_id may be a tuple of ids."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    seq = list(ids)
    new = []
    ends = end_id if isinstance(end_id, (tuple, list, set)) else (end_id,)  # one id, or several that all stop it
    for _ in range(max_new_tokens):
        # No KV cache: every step recomputes the whole window.
        window = seq[-model.config.context_length :]
        logits = model(torch.tensor([window], device=device))[0, -1].float()
        if temperature == 0:
            next_id = int(logits.argmax())
        else:
            logits = logits / temperature
            if top_k:
                kth = logits.topk(min(top_k, logits.numel())).values[-1]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs.cpu(), 1, generator=generator))  # the generator lives on the CPU
        if next_id in ends:
            break
        seq.append(next_id)
        new.append(next_id)
    model.train(was_training)
    return new


def load_checkpoint(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = ModelConstructor(ModelConfig(**saved["model_config"]))
    model.load_state_dict(saved["model"])
    return saved, model.float().to(device).eval()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--prompt", default="")
    p.add_argument("--max-new", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--device", default=None)
    p.add_argument("--tokenizer", default="tokenizer.json")
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = MyTokenizer.load(str(HERE / args.tokenizer))
    saved, model = load_checkpoint(args.checkpoint, device)
    want = (saved.get("data") or {}).get("tokenizer")
    have = hashlib.sha256(json.dumps(tokenizer.vocab).encode()).hexdigest()[:8]
    if want is not None and want != have:
        raise SystemExit(f"checkpoint was trained with tokenizer {want}, but {args.tokenizer} is {have}")

    prompt_ids = tokenizer.tokenize(args.prompt, end_of_doc=False) or [END_OF_DOC_ID]  # empty prompt: start as a new document
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    for n in range(args.samples):
        new = generate(model, prompt_ids, args.max_new, args.temperature, args.top_k, generator=generator)
        print(f"--- sample {n + 1} ---")
        print(args.prompt + decode(tokenizer, new))


if __name__ == "__main__":
    main()
