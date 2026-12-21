"""
Pretraining batches from a stream of documents.

Documents are tokenized, joined into one long run of ids with the end-of-document id
between them, and cut into blocks. There is no padding and no masking.
"""

import hashlib
import queue
import random
import threading

import torch


def is_val(text: str, val_every: int) -> bool:
    """A stable choice, the same in every run: about one document in val_every is held out."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % val_every == 0


class DataLoader:
    def __init__(
        self,
        text_loader,
        tokenizer,
        batch_size: int,
        context_length: int,
        max_chars: int,
        split: str = "train",
        val_every: int = 100,
        shuffle_blocks: int = 1000,
        per_piece: int = 200,
        weights: list[float] | None = None,
        seed: int = 0,
        skip=None,
        transform=None,
    ):
        """More shuffle_blocks or a lower per_piece mixes the text better, but is slower to load."""
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', not {split!r}")
        self.text_loader, self.tokenizer = text_loader, tokenizer
        self.batch_size, self.context_length, self.max_chars = batch_size, context_length, max_chars
        self.split, self.val_every, self.shuffle_blocks = split, val_every, shuffle_blocks
        self.per_piece, self.weights, self.seed = per_piece, weights, seed
        self.skip = skip  # optional text -> bool: train documents it accepts are left out; it sees the transformed text, or the raw text if skip.on_raw is True
        self.transform = transform  # optional text -> text: cleans every document, train and val, before skip and tokenising

    def _blocks(self):
        """Blocks of context_length + 1 ids in stream order. Neighbours share one id."""
        ids, start, size = [], 0, self.context_length + 1
        documents = self.text_loader.random_sample(
            self.max_chars, weights=self.weights, seed=self.seed, per_piece=self.per_piece
        )
        for text in documents:
            if not text or is_val(text, self.val_every) != (self.split == "val"):
                continue
            raw = text
            if self.transform is not None:
                text = self.transform(text)
                if not text:
                    continue
            if self.skip is not None and self.split == "train" and self.skip(raw if getattr(self.skip, "on_raw", False) else text):
                continue
            ids += self.tokenizer.tokenize(text, end_of_doc=True)
            while len(ids) - start >= size:
                yield ids[start : start + size]
                start += self.context_length
            del ids[:start]  # once per document, not once per block
            start = 0

    def _shuffled(self):
        """Blocks in random order, using a buffer of shuffle_blocks blocks."""
        rng = random.Random(self.seed)
        buffer = []
        for block in self._blocks():
            if len(buffer) < self.shuffle_blocks:
                buffer.append(block)
            else:
                i = rng.randrange(len(buffer))
                yield buffer[i]
                buffer[i] = block
        rng.shuffle(buffer)
        yield from buffer

    def batches(self, start_batch: int = 0):
        """Yield (inputs, targets), each a long tensor of shape (batch_size, context_length).

        Every call starts again from the beginning and gives the same batches. The first
        start_batch are generated and thrown away, so a run can resume. An incomplete
        last batch is dropped.
        """
        rows, count = [], 0
        for block in self._shuffled():
            rows.append(block)
            if len(rows) < self.batch_size:
                continue
            if count >= start_batch:
                yield (
                    torch.tensor([row[:-1] for row in rows], dtype=torch.long),
                    torch.tensor([row[1:] for row in rows], dtype=torch.long),
                )
            rows, count = [], count + 1


def prefetch(batches, ahead: int = 16):
    """Yield the same batches in the same order, loading up to ahead of them in a background thread."""
    waiting = queue.Queue(maxsize=ahead)  # (batch, error); (None, None) marks the end
    stopped = threading.Event()

    def put(item):
        while not stopped.is_set():
            try:
                return waiting.put(item, timeout=0.1)
            except queue.Full:
                pass  # training is behind: wait, but notice if it has stopped

    def load():
        try:
            for batch in batches:
                put((batch, None))
                if stopped.is_set():
                    return
            put((None, None))
        except Exception as error:
            put((None, error))  # raised again below, where the user can see it

    threading.Thread(target=load, daemon=True).start()
    try:
        while True:
            batch, error = waiting.get()
            if error is not None:
                raise error
            if batch is None:
                return
            yield batch
    finally:
        stopped.set()
