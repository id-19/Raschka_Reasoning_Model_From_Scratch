"""Word counts of the local TinyStories copy, counted once and saved as data/tinystories_words.json.

Words are letters with an optional apostrophe part, counted as written (Delhi and delhi are separate entries).
Used to check that the unseen names never occur in TinyStories.

Run from Phase_B: uv run --no-sync python -m learning_dynamics.words      (a few minutes, one core)
"""
import json
import re
from collections import Counter
from pathlib import Path

from learning_dynamics.split import stories

DATA = Path(__file__).resolve().parent / "data"
WORDS_FILE = DATA / "tinystories_words.json"
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def words_in(text: str) -> list[str]:
    return WORD.findall(text)


def count_words() -> Counter:
    counts = Counter()
    for text in stories():
        counts.update(words_in(text))
    return counts


def load_counts() -> dict[str, int]:
    return json.loads(WORDS_FILE.read_text())


def lowercase_counts(counts: dict[str, int]) -> Counter:
    lower = Counter()
    for word, n in counts.items():
        lower[word.lower()] += n
    return lower


def main() -> None:
    counts = count_words()
    DATA.mkdir(exist_ok=True)
    WORDS_FILE.write_text(json.dumps(dict(counts.most_common()), separators=(",", ":")))
    print(f"{len(counts):,} distinct words, {sum(counts.values()):,} in all, saved to {WORDS_FILE}")


if __name__ == "__main__":
    main()
