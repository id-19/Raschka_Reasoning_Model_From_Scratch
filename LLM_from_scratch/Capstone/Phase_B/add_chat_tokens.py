"""Write tokenizer_chat.json: tokenizer.json plus the four chat tokens, appended after the vocabulary.

Run from Phase_B: uv run --no-sync python add_chat_tokens.py [--source tokenizer.json] [--out tokenizer_chat.json]
Old ids stay the same; the new ones are 4096-4099 for the current tokenizer.
"""
import argparse
from pathlib import Path

from tokenizer import CHAT_TOKENS, MyTokenizer

HERE = Path(__file__).resolve().parent


def add_chat_tokens(source: str | Path, out: str | Path) -> MyTokenizer:
    tokenizer = MyTokenizer.load(str(source))
    tokenizer.add_special(CHAT_TOKENS)
    tokenizer.save(str(out))
    return tokenizer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="tokenizer.json")
    parser.add_argument("--out", default="tokenizer_chat.json")
    args = parser.parse_args()
    tokenizer = add_chat_tokens(HERE / args.source, HERE / args.out)
    print(f"wrote {HERE / args.out}: {len(tokenizer.vocab)} tokens, "
          + ", ".join(f"{name} = {tokenizer.special_id(name)}" for name in CHAT_TOKENS))
