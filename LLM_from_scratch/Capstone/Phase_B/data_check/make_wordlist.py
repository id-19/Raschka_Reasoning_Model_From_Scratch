"""Build words.txt: lowercase words seen >= 30 times in the first 300k stories of train file 0.

Used by clean.py to decide whether a glued word like "andMaria" can be split ("and" is a word).
    uv run --no-sync python data_check/make_wordlist.py
"""
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

import scan

counts = Counter()
for text in pq.read_table(scan.FILES[0], columns=["text"]).column("text").to_pylist()[:300000]:
    if text.isascii():
        counts.update(re.findall(r"\b[a-z]+\b", text))
words = sorted(w for w, n in counts.items() if n >= 30 and len(w) >= 2)
(Path(__file__).parent / "words.txt").write_text("\n".join(words) + "\n")
print(len(words), "words")
