"""
SuperBPE tokenizer.

Stage 1 (wall up):   merge inside words only, using a table of words and their counts.
Stage 2 (wall down): carry on from there on real text, so merges may cross spaces.

Both stages run the same loop: take the most common pair, merge it, repeat. If the
best pair is too rare to trust, double the sample and carry on.
"""

import heapq
import json
import re
from collections import Counter, defaultdict

END_OF_DOC = "<|endofdoc|>"  # id 0, reserved: never part of a merge
UNKNOWN = "<|unknown|>"  # id 1, for characters outside the vocabulary
END_OF_DOC_ID = 0
FIRST_CHAR_ID = 2
CHAT_TOKENS = ["<|pad|>", "<|end_of_turn|>", "<|mitr|>", "<|turing|>"]  # optional, added after the vocabulary by add_chat_tokens.py


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Return a copy of ids in which each occurrence of pair has become new_id.

    One scan, left to right. A symbol can be used in only one pair. This is the plain
    version that the tests compare against; training uses PairTable.merge.
    """
    new_ids = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            new_ids.append(new_id)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids


def apply_merges(ids: list[int], ranks: dict[tuple[int, int], int]) -> list[int]:
    """Apply every merge in ranks (pair -> new_id) to ids, in the order learned.

    Gives the same result as calling merge() once per learned merge, without
    rescanning the text each time: a queue holds the merges that are possible now,
    and a merge only adds the two pairs it creates with its neighbours.
    """
    ids = list(ids)
    end = len(ids)
    before, after = list(range(-1, end - 1)), list(range(1, end + 1))  # neighbours
    # Lowest new_id first (learned first), then leftmost.
    queue = [(ranks[p], i) for i, p in enumerate(zip(ids, ids[1:])) if p in ranks]
    heapq.heapify(queue)
    while queue:
        new_id, i = heapq.heappop(queue)
        j = after[i]
        if ids[i] is None or j == end or ranks.get((ids[i], ids[j])) != new_id:
            continue  # an earlier merge already used one of these symbols
        ids[i], ids[j] = new_id, None
        after[i] = k = after[j]
        if k < end:
            before[k] = i
            if (ids[i], ids[k]) in ranks:
                heapq.heappush(queue, (ranks[ids[i], ids[k]], i))
        h = before[i]
        if h >= 0 and (ids[h], ids[i]) in ranks:
            heapq.heappush(queue, (ranks[ids[h], ids[i]], h))
    return [i for i in ids if i is not None]


def growing_sample(loader, start: int, maximum: int, weights, seed: int, per_piece: int):
    """Yield lists of new documents: start characters, then enough to double the total each time."""
    batch, total, goal = [], 0, start
    for text in loader.random_sample(maximum, weights=weights, seed=seed, per_piece=per_piece):
        batch.append(text)
        total += len(text)
        if total >= goal:
            print(f"  sample is now {total:,} characters")
            yield batch
            batch, goal = [], 2 * total
    if batch:
        print(f"  sample is now {total:,} characters")
        yield batch


class PairTable:
    """Sequences of ids, with a running count of every neighbouring pair in them.

    A sequence is a word in stage 1 and a document in stage 2. A merge only touches
    the sequences that contain the pair, and only the counts next to each match.
    """

    def __init__(self):
        self.sequences: list[tuple[list[int], int]] = []  # (ids, times it appeared)
        self.counts: Counter = Counter()  # pair -> how often it occurs
        self.where = defaultdict(set)  # pair -> positions in self.sequences
        self._heap = None  # (-count, pair), biggest count first; None = rebuild it

    def _change(self, pair: tuple[int, int], by: int, index: int) -> None:
        """Add by to the count of a pair in sequence index. Reserved ids are never counted."""
        if pair[0] < FIRST_CHAR_ID or pair[1] < FIRST_CHAR_ID:
            return
        self.counts[pair] += by
        if by > 0:
            self.where[pair].add(index)
        elif self.counts[pair] == 0:
            del self.counts[pair]
            self.where.pop(pair, None)

    def add(self, ids: list[int], times: int = 1) -> None:
        index = len(self.sequences)
        self.sequences.append((ids, times))
        for p in zip(ids, ids[1:]):
            self._change(p, times, index)
        self._heap = None  # new text raises the counts of old pairs

    def best(self):
        """The most common pair and its count.

        Between calls to add(), an old pair's count can only fall, so a heap entry is
        never too low. One that is too high gets its true count when it reaches the top.
        """
        if self._heap is None:
            self._heap = [(-count, pair) for pair, count in self.counts.items()]
            heapq.heapify(self._heap)
        while self._heap:
            count, pair = self._heap[0]
            true_count = self.counts.get(pair, 0)
            if true_count == -count:
                return pair, true_count
            if true_count:
                heapq.heapreplace(self._heap, (-true_count, pair))
            else:
                heapq.heappop(self._heap)
        return None, 0

    def merge(self, pair: tuple[int, int], new_id: int) -> None:
        """Replace pair with new_id everywhere: x a b y becomes x N y."""
        a, b = pair
        created = set()
        for index in self.where.pop(pair):
            ids, times = self.sequences[index]
            new_ids, copied = [], 0  # ids[:copied] is already in new_ids
            i = self._find(ids, a, 0)
            while i + 1 < len(ids):
                if ids[i + 1] != b:
                    i = self._find(ids, a, i + 1)
                    continue
                new_ids += ids[copied:i]
                copied = i + 2
                self._change(pair, -times, index)
                if new_ids:  # the left neighbour as it is now, maybe an N just made
                    x = new_ids[-1]
                    self._change((x, a), -times, index)
                    self._change((x, new_id), times, index)
                    created.add((x, new_id))
                if copied < len(ids):
                    y = ids[copied]
                    self._change((b, y), -times, index)
                    self._change((new_id, y), times, index)
                    created.add((new_id, y))
                new_ids.append(new_id)
                i = self._find(ids, a, copied)
            self.sequences[index] = (new_ids + ids[copied:], times)
        if self._heap is not None:
            for p in created:
                if p in self.counts:
                    heapq.heappush(self._heap, (-self.counts[p], p))

    @staticmethod
    def _find(ids: list[int], symbol: int, start: int) -> int:
        """Position of the next symbol at or after start, or len(ids) if there is none."""
        try:
            return ids.index(symbol, start)
        except ValueError:
            return len(ids)


class MyTokenizer:
    def __init__(self):
        self.vocab: list[str] = []  # id -> the text that id stands for
        self.char_to_id: dict[str, int] = {}  # starting characters only
        self.special: list[str] = []  # optional special tokens, the last len(special) entries of vocab; text never gives these ids
        self.word_merges: dict[tuple[int, int], int] = {}  # stage 1: pair -> new_id
        self.super_merges: dict[tuple[int, int], int] = {}  # stage 2: pair -> new_id
        self._word_cache: dict[str, list[int]] = {}  # word -> its ids after stage 1

    def train(
        self,
        loader,
        vocab_size: int,
        wall_until: int,
        start_sample_size: int,
        max_sample_size: int,
        min_count: int = 30,
        weights: list[float] | None = None,
        seed: int = 0,
        per_piece: int = 20,
    ) -> None:
        """Learn the merges from loader.random_sample().

        The wall is up until the vocabulary reaches wall_until (t), then down until it
        reaches vocab_size (T). wall_until == vocab_size is ordinary BPE. Sample sizes
        are in characters. Pairs and characters seen fewer than min_count times are
        not learned. per_piece goes to random_sample: higher is faster but mixes less.
        """
        if wall_until > vocab_size:
            raise ValueError("wall_until must not be larger than vocab_size")
        self.__init__()

        print("stage 1: merging inside words")
        sample = growing_sample(loader, start_sample_size, max_sample_size, weights, seed, per_piece)
        first_batch = next(sample, [])
        char_counts = Counter()
        for text in first_batch:
            char_counts.update(text)
        chars = sorted(c for c, n in char_counts.items() if n >= min_count)
        self.vocab = [END_OF_DOC, UNKNOWN] + chars
        self.char_to_id = {c: i for i, c in enumerate(self.vocab) if i >= FIRST_CHAR_ID}

        def add_words(table, texts):
            word_counts = Counter()
            for text in texts:
                word_counts.update(re.findall(r"\S+", text))
            for word, times in word_counts.items():
                table.add(apply_merges(self._to_chars(word), self.word_merges), times)

        table = PairTable()
        add_words(table, first_batch)
        self._learn(table, self.word_merges, wall_until, sample, add_words, min_count)

        if wall_until < vocab_size:
            print("stage 2: merging across spaces")

            def add_documents(table, texts):
                for text in texts:
                    table.add(self.tokenize(text))

            sample = growing_sample(loader, start_sample_size, max_sample_size, weights, seed, per_piece)
            table = PairTable()
            add_documents(table, next(sample, []))
            self._learn(table, self.super_merges, vocab_size, sample, add_documents, min_count)

    def _learn(self, table, merges, target_size, sample, add, min_count) -> None:
        """Add merges until the vocabulary reaches target_size or the text runs out."""
        while len(self.vocab) < target_size:
            pair, count = table.best()
            if count < min_count:
                texts = next(sample, None)
                if texts is None:
                    print(
                        f"  stopped at {len(self.vocab):,} tokens: no more text to sample, "
                        f"and every pair left was seen fewer than {min_count} times"
                    )
                    return
                add(table, texts)  # new text gets the merges learned so far
                continue
            new_id = len(self.vocab)
            self.vocab.append(self.vocab[pair[0]] + self.vocab[pair[1]])
            merges[pair] = new_id
            table.merge(pair, new_id)
        print(f"  reached {len(self.vocab):,} tokens")

    def _to_chars(self, text: str) -> list[int]:
        return [self.char_to_id.get(c, 1) for c in text]

    def tokenize(self, text: str, end_of_doc: bool = False) -> list[int]:
        """Turn text into ids. Stage 1 merges come first, so they can run word by word.

        end_of_doc=True adds the end-of-document id, for when text is a whole document.
        """
        ids = []
        for piece in re.findall(r"\s|\S+", text):
            if piece not in self._word_cache:
                self._word_cache[piece] = apply_merges(self._to_chars(piece), self.word_merges)
            ids += self._word_cache[piece]
        ids = apply_merges(ids, self.super_merges)
        return ids + [END_OF_DOC_ID] if end_of_doc else ids

    def add_special(self, names: list[str]) -> None:
        """Append special tokens after the vocabulary: every old id stays the same."""
        for name in names:
            if name in self.vocab:
                raise ValueError(f"{name} is already in the vocabulary")
            self.vocab.append(name)
            self.special.append(name)

    def special_id(self, name: str) -> int:
        """Id of a special token, e.g. special_id("<|pad|>")."""
        if name not in self.special:
            raise ValueError(f"{name} is not a special token of this tokenizer")
        return self.vocab.index(name)

    def save(self, path: str) -> None:
        """Write the trained tokenizer to a JSON file."""
        data = {
            "vocab": self.vocab[: len(self.vocab) - len(self.special)],  # the special tokens are stored apart
            "word_merges": [[*pair, new_id] for pair, new_id in self.word_merges.items()],
            "super_merges": [[*pair, new_id] for pair, new_id in self.super_merges.items()],
        }
        if self.special:
            data["special"] = self.special
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str) -> "MyTokenizer":
        """Read back a tokenizer written by save()."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        tok = cls()
        tok.vocab = data["vocab"]
        tok.word_merges = {(a, b): new_id for a, b, new_id in data["word_merges"]}
        tok.super_merges = {(a, b): new_id for a, b, new_id in data["super_merges"]}
        merged = len(tok.word_merges) + len(tok.super_merges)
        chars = tok.vocab[: len(tok.vocab) - merged]  # merged tokens come after these
        tok.char_to_id = {c: i for i, c in enumerate(chars) if i >= FIRST_CHAR_ID}
        tok.add_special(data.get("special", []))  # after char_to_id: they are not starting characters
        return tok
