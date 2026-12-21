"""Checks for data_loader.py. Run: uv run --no-sync python -m tests.test_data_loader"""

import contextlib
import io
import random
import threading
import time

import torch

from data_loader import DataLoader, is_val, prefetch
from tokenizer import MyTokenizer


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


def make_documents(count=200, seed=0):
    rng = random.Random(seed)
    words = ["the", "then", "a", "time", "tide", "of", "off", "banana", "end."]
    return [f"doc {i}: " + " ".join(rng.choice(words) for _ in range(rng.randrange(3, 30))) for i in range(count)]


DOCS = make_documents()
TOK = MyTokenizer()
with contextlib.redirect_stdout(io.StringIO()):
    TOK.train(ListLoader(DOCS), 60, 40, 10**9, 10**9, 1)

ALL_TRAIN = 10**9  # val_every so large that no document is held out


def loader(texts=DOCS, batch_size=1, context_length=7, split="train", val_every=ALL_TRAIN, shuffle_blocks=1, **kw):
    return DataLoader(
        ListLoader(texts), TOK, batch_size, context_length, 10**9, split, val_every, shuffle_blocks, **kw
    )


def stream_of(texts):
    return [i for text in texts if text for i in TOK.tokenize(text, end_of_doc=True)]


def read_back(dl):
    """The id stream from batch_size=1 batches in order: the very first id, then every target block."""
    out = []
    for inputs, targets in dl.batches():
        out += [inputs[0, 0].item()] if not out else []
        out += targets[0].tolist()
    return out


def documents_in(ids):
    """Split an id stream at the end-of-document ids and decode each piece."""
    docs, current = [], []
    for i in ids:
        if i == 0:
            docs.append("".join(TOK.vocab[j] for j in current))
            current = []
        else:
            current.append(i)
    return docs


def shapes_and_dtype():
    batches = list(loader(batch_size=4, context_length=9, shuffle_blocks=10).batches())
    assert batches
    for inputs, targets in batches:
        assert inputs.shape == targets.shape == (4, 9)
        assert inputs.dtype == targets.dtype == torch.long


def targets_are_inputs_shifted_by_one():
    for inputs, targets in loader(batch_size=3, shuffle_blocks=5).batches():
        assert torch.equal(inputs[:, 1:], targets[:, :-1])


def blocks_put_back_together_equal_the_stream():
    stream = stream_of(DOCS)
    got = read_back(loader())
    assert got == stream[: len(got)] and len(stream) - len(got) < 7 + 1
    assert stream.count(0) == len(DOCS) and got[:30] == stream[:30]
    assert [i for i, x in enumerate(got) if x == 0] == [i for i, x in enumerate(stream[: len(got)]) if x == 0]


def every_id_after_the_first_is_a_target_once():
    stream = stream_of(DOCS)
    for context_length in (1, 7, 50):
        targets = []
        for _, t in loader(context_length=context_length, shuffle_blocks=1).batches():
            targets += t[0].tolist()
        assert targets == stream[1 : 1 + len(targets)]
        assert len(stream) - 1 - len(targets) < context_length  # only a short tail is dropped
    # shuffled: the same targets, in another order
    shuffled = []
    for _, t in loader(shuffle_blocks=20, seed=3).batches():
        shuffled += t[0].tolist()
    assert sorted(shuffled) == sorted(stream[1 : 1 + len(shuffled)])
    assert len(shuffled) == len(stream[1:]) // 7 * 7


def train_and_val_split_the_documents():
    for val_every in (3, 10):
        parts = {}
        for split in ("train", "val"):
            parts[split] = documents_in(read_back(loader(context_length=1, split=split, val_every=val_every)))
        assert parts["train"] and parts["val"]
        assert not set(parts["train"]) & set(parts["val"])
        assert sorted(parts["train"] + parts["val"]) == sorted(DOCS)
        assert len(parts["val"]) < len(parts["train"])
    assert not list(loader(split="train", val_every=1).batches())
    assert len(documents_in(read_back(loader(context_length=1, split="val", val_every=1)))) == len(DOCS)


def split_ignores_seed_and_order():
    def held_out(texts, seed):
        return set(documents_in(read_back(loader(texts, context_length=1, split="val", val_every=4, seed=seed))))

    assert held_out(DOCS, 0) == held_out(DOCS, 5) == held_out(DOCS[::-1], 2)
    twice = held_out(DOCS + DOCS, 0)
    assert twice == held_out(DOCS, 0)


def same_seed_same_batches_other_seed_other_order():
    def run(seed):
        return list(loader(batch_size=2, shuffle_blocks=30, seed=seed).batches())

    a, b, c = run(1), run(1), run(2)
    assert len(a) == len(b) == len(c) and all(torch.equal(x[0], y[0]) for x, y in zip(a, b))
    assert not all(torch.equal(x[0], y[0]) for x, y in zip(a, c))
    rows = lambda batches: sorted(tuple(r) for x, _ in batches for r in x.tolist())
    one, other = (list(loader(shuffle_blocks=30, seed=s).batches()) for s in (1, 2))
    assert rows(one) == rows(other)  # the same blocks, another order (batch_size=1 drops none)


def start_batch_equals_skipping():
    dl = loader(batch_size=3, shuffle_blocks=25, seed=4)
    full = list(dl.batches())
    for n in (0, 1, 5, len(full) - 1, len(full), len(full) + 7):
        rest = list(dl.batches(start_batch=n))
        assert len(rest) == max(len(full) - n, 0), n
        assert all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(rest, full[n:])), n


def decoded_inputs_read_as_the_text():
    inputs, _ = next(loader(context_length=40).batches())
    text = "".join(TOK.vocab[i] for i in inputs[0].tolist() if i != 0)
    assert "".join(DOCS).startswith(text) and text.startswith("doc 0: ")


def a_bad_split_raises():
    for split in ("test", "", "Train"):
        try:
            loader(split=split)
        except ValueError:
            continue
        raise AssertionError(f"{split!r} was accepted")


def one_long_document_works():
    text = " ".join(DOCS[:40]) * 5
    got = read_back(loader([text]))
    stream = stream_of([text])
    assert len(stream) > 1000 and got == stream[: len(got)] and len(stream) - len(got) < 8


def short_text_and_empty_documents():
    assert not list(loader(["the"], context_length=50).batches())
    assert not list(loader([]).batches())
    assert not list(loader([""], context_length=1).batches())
    assert read_back(loader(["", DOCS[0], "", DOCS[1], ""], context_length=1)) == stream_of(DOCS[:2])


def prefetch_changes_nothing_but_the_timing():
    dl = loader(batch_size=2, shuffle_blocks=10)
    plain = list(dl.batches())
    for ahead in (1, 4, 10**4):
        early = list(prefetch(dl.batches(), ahead))
        assert len(early) == len(plain)
        assert all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(early, plain))


def prefetch_loads_ahead_and_stops_when_told():
    made = []

    def numbers():
        for i in range(1000):
            made.append(i)
            yield i

    threads = threading.active_count()
    batches = prefetch(numbers(), ahead=5)
    assert next(batches) == 0
    time.sleep(0.3)
    assert 5 <= len(made) <= 7, "it should fill the queue and then wait"
    batches.close()
    time.sleep(0.3)
    assert threading.active_count() == threads, "the thread should end with the generator"


def prefetch_passes_errors_on():
    def broken():
        yield 1
        raise OSError("network down")

    batches = prefetch(broken())
    assert next(batches) == 1
    try:
        next(batches)
    except OSError:
        return
    raise AssertionError("the error was swallowed")

def incomplete_last_batch_is_dropped():
    for docs_count in [1,4,16,64,128]:
        # print("docs_count:", docs_count)
        docs = make_documents(count=docs_count)
        for batch_size in [1,4,16,64,128]:
            # print("bsize=", batch_size)
            for cl in [1,4,16,64,128]:
                # Test
                ld = loader(texts=docs, batch_size=batch_size, context_length=cl)
                num_batches = 0
                for id, batch in enumerate(ld.batches()):
                    # print(batch[0].shape)
                    num_batches += 1
                    assert batch[0].shape == torch.Size((batch_size,cl)) and batch[1].shape == torch.Size((batch_size,cl)),\
                    f"Got batches of the wrong shape at batch {id}, shape wanted: ({batch_size}, {cl}). Shape we got for inputs: {batch[0].shape}"
                # Get number of tokens
                n_tokens = sum(len(TOK.tokenize(i, end_of_doc=True)) for i in docs)
                n_batches = (n_tokens-1) // (batch_size * cl)
                assert n_batches == num_batches, f"The correct number of batches was not returned! Wanted: {n_batches}, Got: {num_batches}"


def transform_cleans_train_and_val_and_none_changes_nothing():
    clean = lambda text: text.replace("banana", "the")
    for split in ("train", "val"):
        plain = loader(split=split, val_every=3)
        assert read_back(loader(split=split, val_every=3, transform=None)) == read_back(plain)
        got = read_back(loader(split=split, val_every=3, transform=clean))
        held = [d for d in DOCS if is_val(d, 3) == (split == "val")]  # the split is decided on the text as it was
        assert stream_of([clean(d) for d in held])[:len(got)] == got and got != read_back(plain), split  # read_back leaves off the unfinished last block
    assert read_back(loader(transform=lambda text: "")) == []  # a document cleaned to nothing is dropped


def skip_on_raw_sees_the_raw_text():
    """A skip function with on_raw = True gets the text before the transform; otherwise the transformed text."""
    seen_raw, seen_clean = [], []
    def raw_skip(text):
        seen_raw.append(text)
        return False
    raw_skip.on_raw = True
    def clean_skip(text):
        seen_clean.append(text)
        return False
    docs = [d for d in DOCS if not is_val(d, 100)][:20]
    for skip, seen in [(raw_skip, seen_raw), (clean_skip, seen_clean)]:
        loader = DataLoader(ListLoader(docs), TOK, 2, 8, 10**9, split="train", skip=skip, transform=str.upper)
        list(loader.batches())
        assert seen == (docs if skip is raw_skip else [d.upper() for d in docs])


CHECKS = [
    shapes_and_dtype,
    targets_are_inputs_shifted_by_one,
    blocks_put_back_together_equal_the_stream,
    every_id_after_the_first_is_a_target_once,
    train_and_val_split_the_documents,
    split_ignores_seed_and_order,
    same_seed_same_batches_other_seed_other_order,
    start_batch_equals_skipping,
    decoded_inputs_read_as_the_text,
    a_bad_split_raises,
    one_long_document_works,
    short_text_and_empty_documents,
    prefetch_changes_nothing_but_the_timing,
    prefetch_loads_ahead_and_stops_when_told,
    prefetch_passes_errors_on,
    incomplete_last_batch_is_dropped,
    transform_cleans_train_and_val_and_none_changes_nothing,
    skip_on_raw_sees_the_raw_text,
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
