"""Train the 1,024-token sandbox tokenizer on a sample of local TinyStories (ordinary BPE, no wall).

Run from Phase_B: uv run --no-sync python sandbox/make_tokenizer.py [--local-data FOLDER]
FOLDER holds the TinyStories train-*.parquet files (default: $TINYSTORIES_LOCAL, else the Hugging Face cache copy).
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from core import default_local_data
from text_loader import TextLoader
from tokenizer import MyTokenizer
from train_tokenizer import PER_PIECE

VOCAB, SAMPLE_CHARS = 1024, 6_000_000  # about 8,000 stories

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-data", default=None)
    args = ap.parse_args()
    loader = TextLoader([], [str(Path(args.local_data or default_local_data()) / "train-*.parquet")])
    tok = MyTokenizer()
    tok.train(loader, VOCAB, VOCAB, SAMPLE_CHARS, SAMPLE_CHARS, per_piece=PER_PIECE)
    tok.save(str(HERE / "tokenizer_1k.json"))
    text = "Once upon a time, there was a little girl named Lily. She loved her red ball."
    print(len(tok.vocab), "tokens;", len(text) / len(tok.tokenize(text)), "chars per token on a sample sentence")
