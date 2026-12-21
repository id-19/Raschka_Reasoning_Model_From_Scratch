"""Talk to a chat-tuned checkpoint (sft.pt, or any checkpoint that knows the chat tokens).

Each line you type becomes <|mitr|> text <|end_of_turn|>; <|turing|> is added and the model writes until it
says <|end_of_turn|> (or end-of-document, or --max-new tokens). When the history no longer fits the
context, the oldest exchanges are dropped. Empty line or Ctrl-D ends the chat.
Run: uv run --no-sync python chat.py --checkpoint runs/xxx_chat/sft.pt --tokenizer tokenizer_chat.json
     --script lines.txt  (one Mitr line per line, no typing, for tests)
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from generate import load_checkpoint
from model import ModelConstructor
from sft import chat_reply
from tokenizer import MyTokenizer

HERE = Path(__file__).resolve().parent


def talk(model: ModelConstructor, tokenizer: MyTokenizer, lines, max_new: int = 100, temperature: float = 0.8, top_k: int | None = None, generator: torch.Generator | None = None, echo: bool = True) -> list[dict]:
    """Answer each line in turn, keeping the history. Returns all the turns."""
    turns = []
    for line in lines:
        turns.append({"role": "mitr", "text": line})
        turns.append({"role": "turing", "text": chat_reply(model, tokenizer, turns, max_new, temperature, top_k, generator)})
        if echo:
            print(f"Turing: {turns[-1]['text']}", flush=True)
    return turns


def typed_lines():
    while True:
        try:
            line = input("Mitr: ")
        except EOFError:
            return
        if not line.strip():
            return
        yield line


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", default="tokenizer.json")
    p.add_argument("--script", default=None, help="file with one Mitr line per line, instead of typing")
    p.add_argument("--max-new", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = MyTokenizer.load(str(HERE / args.tokenizer))
    saved, model = load_checkpoint(args.checkpoint, device)
    want = (saved.get("data") or {}).get("tokenizer")
    have = hashlib.sha256(json.dumps(tokenizer.vocab).encode()).hexdigest()[:8]
    if want is not None and want != have:
        raise SystemExit(f"checkpoint was trained with tokenizer {want}, but {args.tokenizer} is {have}")
    lines = [l for l in Path(args.script).read_text().splitlines() if l.strip()] if args.script else typed_lines()
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    if args.script:  # show what is said, since nobody types it
        lines = (print(f"Mitr: {l}") or l for l in lines)
    talk(model, tokenizer, lines, args.max_new, args.temperature, args.top_k, generator)


if __name__ == "__main__":
    main()
