"""Checks for tokenizer.py. Run: uv run --no-sync python -m tests.test_tokenizer"""

import contextlib
import io
import os
import random
import tempfile
from collections import Counter

from tokenizer import MyTokenizer, PairTable, merge


class ListLoader:
    """Stands in for TextLoader: gives the texts in order, up to max_chars."""

    def __init__(self, texts):
        self.texts = texts

    def random_sample(self, max_chars, weights=None, seed=0, per_piece=20):
        total = 0
        for text in self.texts:
            if total >= max_chars:
                return
            total += len(text)
            yield text


def trained(texts, vocab_size, wall_until=None, start=10**9, maximum=10**9, min_count=1):
    tok = MyTokenizer()
    with contextlib.redirect_stdout(io.StringIO()):
        tok.train(ListLoader(texts), vocab_size, wall_until or vocab_size, start, maximum, min_count)
    return tok


def pieces(tok, text):
    return [tok.vocab[i] for i in tok.tokenize(text)]


def random_texts(seed, documents=12, words=40):
    rng = random.Random(seed)
    vocabulary = ["the", "then", "a", "time", "tide", "of", "off", "banana", "aaaa", "end."]
    return [
        "".join(rng.choice(vocabulary) + rng.choice([" ", " ", " ", "  ", "\n"]) for _ in range(words))
        for _ in range(documents)
    ]


def merge_works():
    ids = [5, 6, 7, 5, 6]
    assert merge(ids, (5, 6), 9) == [9, 7, 9] and ids == [5, 6, 7, 5, 6]
    assert merge([5, 5, 5], (5, 5), 9) == [9, 5]
    assert merge([5, 6, 7], (5, 6), 9) == [9, 7]
    assert merge([], (5, 6), 9) == [] and merge([5], (5, 6), 9) == [5]


def merges_apply_in_learned_order():
    tok = trained(["bc bc bc ab ab"], 8)
    assert pieces(tok, "abc") == ["a", "bc"]


def wall_up_never_crosses_a_space():
    tok = trained(random_texts(0), 60)
    assert not any(c.isspace() for token in tok.vocab[2:] if len(token) > 1 for c in token)


def wall_down_crosses_spaces():
    tok = trained(["by the way " * 20], 30, wall_until=14)
    assert any(" " in token.strip() for token in tok.vocab[2:])
    assert len(tok.tokenize("by the way by the way")) < 6


def every_merge_was_the_most_common_pair():
    """Replays training with a plain recount before every merge."""
    for seed in range(5):
        texts = random_texts(seed)
        tok = trained(texts, 70, wall_until=35)
        docs = [[tok.char_to_id[c] for c in text] for text in texts]
        for stage, merges in (("word", tok.word_merges), ("super", tok.super_merges)):
            assert merges
            for pair, new_id in merges.items():
                counts = Counter()
                for ids in docs:
                    for p in zip(ids, ids[1:]):
                        text = tok.vocab[p[0]] + tok.vocab[p[1]]
                        if stage == "super" or not any(c.isspace() for c in text):
                            counts[p] += 1
                assert counts[pair] == max(counts.values())
                docs = [merge(ids, pair, new_id) for ids in docs]


def tokenize_matches_applying_merges_one_by_one():
    for seed in range(5):
        tok = trained(random_texts(seed), 70, wall_until=35)
        for text in random_texts(seed + 100, documents=5):
            ids = [tok.char_to_id[c] for c in text]
            for pair, new_id in [*tok.word_merges.items(), *tok.super_merges.items()]:
                ids = merge(ids, pair, new_id)
            assert tok.tokenize(text) == ids


def text_survives_tokenizing():
    tok = trained(random_texts(1), 70, wall_until=35)
    for text in ["the time", "  then\n\noff ", "", "t", *random_texts(50, documents=3)]:
        assert "".join(pieces(tok, text)) == text


def sample_doubles_when_counts_are_low():
    texts = ["ab ba "] * 64  # each pair appears once per text, each character twice
    stuck = trained(texts, 7, start=240, maximum=240, min_count=50)
    grown = trained(texts, 7, start=240, maximum=10**6, min_count=50)
    assert len(stuck.vocab) == 5, "40 texts give a count of 40, which is too low to merge"
    assert set(grown.vocab[5:]) == {"ab", "ba"}


def stops_at_vocab_size_or_when_nothing_is_left():
    assert len(trained(random_texts(2), 40, wall_until=30).vocab) == 40
    assert len(trained(["ab"], 100).vocab) == 5


def unknown_characters_never_merge():
    tok = trained(["ab ab ab z"], 50, wall_until=6, min_count=2)
    assert "z" not in tok.vocab and tok.tokenize("z") == [1]
    assert not any("<|" in token for token in tok.vocab[2:])


def pair_counts_match_a_recount():
    """After every merge, the running counts equal a recount, and best() is the maximum."""
    for seed in range(200):
        rng = random.Random(seed)
        table = PairTable()
        docs = []

        def add():
            ids, times = [rng.randrange(1, 5) for _ in range(rng.randrange(15))], rng.randrange(1, 4)
            table.add(ids, times)
            docs.append((ids, times))

        for _ in range(6):
            add()
        for new_id in range(5, 20):
            counts = Counter()
            for ids, times in docs:
                for p in zip(ids, ids[1:]):
                    if min(p) >= 2:
                        counts[p] += times
            assert dict(table.counts) == dict(counts)
            pair, count = table.best()
            assert count == max(counts.values(), default=0)
            if pair is None:
                break
            assert counts[pair] == count
            table.merge(pair, new_id)
            docs = [(merge(ids, pair, new_id), times) for ids, times in docs]
            assert table.sequences == docs
            if new_id % 5 == 0:
                add()  # more text part-way through, as when the sample doubles


def save_and_load_give_the_same_tokenizer():
    tok = trained([t + " caf\u00e9" for t in random_texts(3)], 70, wall_until=35)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "tokenizer.json")
        tok.save(path)
        loaded = MyTokenizer.load(path)
    for name in ("vocab", "char_to_id", "word_merges", "super_merges"):
        assert getattr(loaded, name) == getattr(tok, name), name
    for text in random_texts(60, documents=3):
        assert loaded.tokenize(text) == tok.tokenize(text)


def end_of_doc_is_added_only_when_asked():
    tok = trained(random_texts(4), 50, wall_until=35)
    ids = tok.tokenize("the time")
    assert 0 not in ids
    assert tok.tokenize("the time", end_of_doc=True) == ids + [0]
    assert tok.tokenize("the time") == ids and tok.tokenize("", end_of_doc=True) == [0]


CHECKS = [
    merge_works,
    merges_apply_in_learned_order,
    wall_up_never_crosses_a_space,
    wall_down_crosses_spaces,
    every_merge_was_the_most_common_pair,
    tokenize_matches_applying_merges_one_by_one,
    text_survives_tokenizing,
    sample_doubles_when_counts_are_low,
    stops_at_vocab_size_or_when_nothing_is_left,
    unknown_characters_never_merge,
    pair_counts_match_a_recount,
    save_and_load_give_the_same_tokenizer,
    end_of_doc_is_added_only_when_asked,
]

if __name__ == "__main__":
    passed = 0
    for check in CHECKS:
        try:
            check()
        except Exception as e:
            print(f"FAIL  {check.__name__}: {type(e).__name__} {e}")
        else:
            passed += 1
            print(f"ok    {check.__name__}")
    print(f"{passed}/{len(CHECKS)} passed")
