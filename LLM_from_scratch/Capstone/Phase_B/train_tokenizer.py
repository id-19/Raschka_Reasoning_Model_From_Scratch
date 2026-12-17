"""Train the tokenizer on an even mix of TinyStories and FineWeb-Edu, and save it.

Run from Phase_B: uv run --no-sync python train_tokenizer.py
The current tokenizer.json came from an earlier version of this script, which drew slightly different
documents. Running this again changes the token ids, so old checkpoints and results no longer match.
"""

from collections import Counter
from pathlib import Path

from text_loader import TextLoader
from tokenizer import MyTokenizer

VOCAB_SIZE, WALL_UNTIL = 4096, 3200
SAMPLE_SIZE = 8_000_000  # about 60 x min_count x vocab_size characters
PER_PIECE = 200  # documents per read: 20 mixes better but is about 9 times slower over the network
FINEWEB = "datasets--HuggingFaceFW--fineweb-edu/snapshots/*/sample/10BT/000_00000.parquet"
OUTPUT = Path(__file__).with_name("tokenizer.json")


def report(tok, loader, max_chars=400_000):
    """Print characters per token for each source, on a different random sample from the training one."""
    chars, tokens = Counter(), Counter()

    def count(source, text):
        chars[source] += len(text)
        tokens[source] += len(tok.tokenize(text))

    for _ in loader.random_sample(max_chars, seed=1, per_piece=PER_PIECE, on_document=count):
        pass  # count does the work
    for source in chars:
        print(f"{Path(source).name}: {chars[source] / tokens[source]:.2f} characters per token")


if __name__ == "__main__":
    fineweb = next((Path.home() / ".cache/huggingface/hub").glob(FINEWEB))
    loader = TextLoader(["roneneldan/TinyStories"], [str(fineweb)])
    tok = MyTokenizer()
    tok.train(loader, VOCAB_SIZE, WALL_UNTIL, SAMPLE_SIZE, SAMPLE_SIZE, per_piece=PER_PIECE)
    tok.save(OUTPUT)
    report(tok, loader)
