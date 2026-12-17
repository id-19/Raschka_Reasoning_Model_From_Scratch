import random
from pathlib import Path

from datasets import load_dataset

SPLIT = "train"
TEXT_COLUMN = "text"
PER_PIECE = 20  # random documents taken from a piece per visit, unless told otherwise
SHUFFLE_BUFFER = 1000
BUILDERS = {".parquet": "parquet", ".json": "json", ".jsonl": "json", ".csv": "csv", ".txt": "text"}


class TextLoader:
    def __init__(self, dataset_names: list, dataset_paths: list[str]):
        # One cursor per dataset: its row iterator and the chars it has returned so far.
        self.cursors = []
        self.datasets = []  # the same datasets, kept whole for random_sample
        self.sources = [str(entry) for entry in [*dataset_names, *dataset_paths]]  # their names, same order
        for entry in dataset_names:
            if isinstance(entry, tuple):
                name, config = entry
                rows = load_dataset(name, config, split=SPLIT, streaming=True)
            else:
                rows = load_dataset(entry, split=SPLIT, streaming=True)
            self.datasets.append(rows)
            self.cursors.append({"source": str(entry), "rows": iter(rows), "count": 0})
        for path in dataset_paths:
            suffix = Path(path).suffix.lower()
            if suffix not in BUILDERS:
                raise ValueError(f"unsupported file extension for {path}")
            extra = {"sample_by": "document"} if suffix == ".txt" else {}
            rows = load_dataset(BUILDERS[suffix], data_files=path, split=SPLIT, streaming=True, **extra)
            self.datasets.append(rows)
            self.cursors.append({"source": path, "rows": iter(rows), "count": 0})
        # Extra chars read but not yet returned; emptied first on each request.
        self.buffer = ""

    def _read_row(self):
        # Take one row from the least sampled live dataset; drop any that have ended.
        while self.cursors:
            cursor = min(self.cursors, key=lambda c: c["count"])  # ties: list order
            try:
                text = next(cursor["rows"])[TEXT_COLUMN]
            except StopIteration:
                self.cursors.remove(cursor)
                continue
            return cursor, "" if text is None else text
        return None, None

    def next(self, num_chars: int | None = None) -> str:
        if num_chars is None:
            if self.buffer:
                leftover, self.buffer = self.buffer, ""
                if leftover.endswith("\n"):
                    leftover = leftover[:-1]  # the separator this loader added
                if leftover:
                    return leftover
            cursor, text = self._read_row()
            if cursor is None:
                raise StopIteration
            cursor["count"] += len(text)
            return text
        out = self.buffer[:num_chars]
        self.buffer = self.buffer[len(out):]
        while len(out) < num_chars:
            cursor, text = self._read_row()
            if cursor is None:
                break  # every dataset has run out; return the short result
            chunk = text + "\n"
            cursor["count"] += len(chunk)
            need = num_chars - len(out)
            out += chunk[:need]
            self.buffer += chunk[need:]
        if out == "":
            raise StopIteration
        return out

    def __iter__(self):
        return self

    def __next__(self) -> str:
        return self.next()

    @staticmethod
    def _pick(rows, used: set, rng: random.Random, per_piece: int):
        # Reservoir-sample per_piece unused rows of one piece, holding only those in memory.
        picks, seen = [], 0
        for index, row in enumerate(rows):
            if index in used:
                continue
            seen += 1
            if len(picks) < per_piece:
                picks.append((index, row[TEXT_COLUMN]))
            elif (j := rng.randrange(seen)) < per_piece:
                picks[j] = (index, row[TEXT_COLUMN])
        return picks, seen

    @staticmethod
    def _spread(dataset, rng: random.Random, per_piece: int):
        # Yield each document of one dataset at most once, spread across the whole dataset.
        pieces = dataset.reshard()  # Parquet: one piece per row group; other formats: per file
        count = pieces.num_shards
        if not count or count == 1:
            yield from (r[TEXT_COLUMN] for r in dataset.shuffle(seed=rng.randrange(2**31), buffer_size=SHUFFLE_BUFFER))
            return
        used = [set() for _ in range(count)]
        live = list(range(count))
        while live:  # each round visits every live piece once, in random order
            rng.shuffle(live)
            remaining = []
            for i in live:
                picks, seen = TextLoader._pick(pieces.shard(num_shards=count, index=i), used[i], rng, per_piece)
                used[i].update(index for index, _ in picks)
                if seen > per_piece:
                    remaining.append(i)  # unused documents are left in this piece
                rng.shuffle(picks)
                yield from (text for _, text in picks)
            live = remaining

    def random_sample(
        self,
        max_chars: int,
        weights: list[float] | None = None,
        seed: int = 0,
        per_piece: int = PER_PIECE,
        on_document=None,
    ):
        # Yield whole documents drawn from across every dataset until max_chars have been yielded.
        # A higher per_piece is faster, above all over the network, but mixes the text less.
        # on_document(source, text), if given, is called with each document just before it is yielded.
        # Independent of next(): it uses its own readers and leaves the cursors alone.
        if weights is None:
            weights = [1.0] * len(self.datasets)
        if len(weights) != len(self.datasets) or any(w <= 0 for w in weights):
            raise ValueError(f"need {len(self.datasets)} positive weights, got {weights}")
        sources = [self._spread(d, random.Random(f"{seed}:{k}"), per_piece) for k, d in enumerate(self.datasets)]
        sampled = [0] * len(sources)
        live = list(range(len(sources)))
        total = 0
        while live and total < max_chars:
            k = min(live, key=lambda k: sampled[k] / weights[k])  # ties: list order
            try:
                text = next(sources[k])
            except StopIteration:
                live.remove(k)
                continue
            text = "" if text is None else text
            sampled[k] += len(text)
            total += len(text)
            if on_document is not None:
                on_document(self.sources[k], text)
            yield text
