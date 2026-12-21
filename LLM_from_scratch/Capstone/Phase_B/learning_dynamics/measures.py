"""The measures that score.py runs on each checkpoint. Each is a small function: (model, prepared data) -> result dict.

Every sentence is scored as the model sees a story: the end-of-document id first, then the sentence's ids.
"Log-probability of a sentence" below means the sum over its tokens of log P(token | tokens before it).
"""
import json
import random
from functools import cached_property
from pathlib import Path

import torch
import torch.nn.functional as F

from generate import decode, generate
from learning_dynamics import names
from tokenizer import END_OF_DOC_ID, MyTokenizer

DATA = Path(__file__).resolve().parent / "data"
BAND_SHARES = (0.80, 0.95)  # common tokens make up the first 80% of training tokens, medium the next 15%, rare the last 5%
BANDS = ("common", "medium", "rare")
COPY_LENGTH, COPY_COUNT, COPY_SEED = 50, 300, 0
OPENINGS = ["Once upon a time, there was a little girl named Lily.", "Tom and his dog went to the park.",
            "The sun was shining and the birds were singing.", "One day, a boy named Ben found a big red ball.",
            "Mia was sad because she lost her toy."]
NEW_TOKENS, SAMPLE_TEMPERATURE = 80, 0.8


@torch.no_grad()
def token_logprobs(model, sequences: list[list[int]], batch: int = 128) -> list[torch.Tensor]:
    """For each id sequence, log P(id | ids before) for every id after the first, as a 1-D float tensor."""
    device = next(model.parameters()).device
    model.eval()
    out = [None] * len(sequences)
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))  # similar lengths together: little padding
    for start in range(0, len(order), batch):
        chunk = order[start:start + batch]
        longest = max(len(sequences[i]) for i in chunk)
        ids = torch.tensor([sequences[i] + [END_OF_DOC_ID] * (longest - len(sequences[i])) for i in chunk], device=device)  # padding sits after the real ids, so it changes nothing before it
        logp = F.log_softmax(model(ids[:, :-1]).float(), dim=-1).gather(-1, ids[:, 1:, None])[..., 0].cpu()
        for row, i in enumerate(chunk):
            out[i] = logp[row, :len(sequences[i]) - 1]
    return out


def sentence_logprobs(model, encoded: list[list[int]]) -> list[float]:
    return [float(x.sum()) for x in token_logprobs(model, encoded)]


def pair_accuracy(model, pairs: list[dict], encoded: list[tuple[list[int], list[int]]]) -> dict:
    """Share of pairs where the good sentence has the higher log-probability, per phenomenon ("uid") and overall (mean of the phenomena)."""
    scores = sentence_logprobs(model, [good for good, _ in encoded] + [bad for _, bad in encoded])
    n = len(pairs)
    right = {}
    for pair, good, bad in zip(pairs, scores[:n], scores[n:]):
        right.setdefault(pair["uid"], []).append(good > bad)
    per = {uid: sum(r) / len(r) for uid, r in right.items()}
    return {"overall": sum(per.values()) / len(per), "per_phenomenon": per, "pairs": {uid: len(r) for uid, r in right.items()},
            "terms": {p["uid"]: p["term"] for p in pairs}}


def frequency_loss(model, val_batches, band_of: torch.Tensor) -> dict:
    """Mean loss per validation token, overall and for the common / medium / rare tokens (the token being predicted)."""
    device = next(model.parameters()).device
    model.eval()
    sums, counts = torch.zeros(3), torch.zeros(3)
    with torch.no_grad():
        for inputs, targets in val_batches:
            logits = model(inputs.to(device)).float()
            loss = F.cross_entropy(logits.flatten(0, 1), targets.to(device).flatten(), reduction="none").cpu()
            band = band_of[targets.flatten()]
            sums += torch.bincount(band, weights=loss, minlength=3)
            counts += torch.bincount(band, minlength=3)
    result = {name: float(sums[i] / counts[i]) if counts[i] else None for i, name in enumerate(BANDS)}
    result["all"] = float(sums.sum() / counts.sum())
    return result


def copying(model, sequences: torch.Tensor) -> dict:
    """Loss on random token sequences shown twice in a row: first copy (nothing to copy from) and second copy."""
    device = next(model.parameters()).device
    model.eval()
    n = min(sequences.shape[1], model.config.context_length // 2)  # both copies must fit in the context
    sequences = sequences[:, :n]
    ids = torch.cat([torch.full((len(sequences), 1), END_OF_DOC_ID), sequences, sequences], dim=1).to(device)
    with torch.no_grad():
        logits = model(ids[:, :-1]).float()
    loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten(), reduction="none").view(len(sequences), -1).cpu()
    return {"first_copy": float(loss[:, :n].mean()), "second_copy": float(loss[:, n:].mean())}


def pronouns(model, items: list[tuple[int, list[int], list[int]]]) -> dict:
    """items: (distance, ids with the right pronoun, ids with the wrong one). Accuracy per distance (sentences between name and pronoun)."""
    scores = sentence_logprobs(model, [right for _, right, _ in items] + [wrong for _, _, wrong in items])
    n = len(items)
    hits = {}
    for (distance, _, _), right, wrong in zip(items, scores[:n], scores[n:]):
        hits.setdefault(str(distance), []).append(right > wrong)
    return {d: sum(h) / len(h) for d, h in hits.items()}


def capitals(model, items: list[tuple[str, str, list[int], list[int]]]) -> dict:
    """items: (group, cue, ids with the right spelling, ids with the wrong one). Accuracy per group and per group+cue."""
    scores = sentence_logprobs(model, [right for _, _, right, _ in items] + [wrong for _, _, _, wrong in items])
    n = len(items)
    hits = {}
    for (group, cue, _, _), right, wrong in zip(items, scores[:n], scores[n:]):
        for key in (group, f"{group}/{cue}"):
            hits.setdefault(key, []).append(right > wrong)
    return {k: sum(h) / len(h) for k, h in hits.items()}


def samples(model, tokenizer: MyTokenizer) -> dict:
    """The fixed openings continued by NEW_TOKENS tokens: greedy, and sampled at SAMPLE_TEMPERATURE with a fixed seed."""
    result = {"greedy": [], "sampled": []}
    generator = torch.Generator().manual_seed(0)
    for opening in OPENINGS:
        prompt = [END_OF_DOC_ID] + tokenizer.tokenize(opening)
        for kind, temperature in (("greedy", 0), ("sampled", SAMPLE_TEMPERATURE)):
            new = generate(model, prompt, NEW_TOKENS, temperature, generator=generator)
            result[kind].append(opening + decode(tokenizer, new))
    return result


def read_pairs(name: str, per: int | None = None) -> list[dict]:
    """The pairs of data/zorro.jsonl. per: keep this many from each phenomenon, evenly spread."""
    rows = [json.loads(line) for line in (DATA / f"{name}.jsonl").read_text().splitlines()]
    if per is None:
        return rows
    by_uid = {}
    for row in rows:
        by_uid.setdefault(row["uid"], []).append(row)
    return [r for group in by_uid.values() for r in group[::max(1, len(group) // per)][:per]]


def pronoun_items() -> list[tuple[int, str, str]]:
    """(distance, text with the right pronoun, text with the wrong one): name, intro, `distance` neutral sentences, then She / He."""
    items = []
    for girl, group in ((True, names.GIRLS), (False, names.BOYS)):
        for name in group:
            for i, intro in enumerate(names.INTROS):
                for distance in range(names.MAX_DISTANCE + 1):
                    fillers = [names.FILLERS[(i + j) % len(names.FILLERS)] for j in range(distance)]
                    prefix = " ".join([intro.format(x=name), *fillers])
                    right, wrong = ("She", "He") if girl else ("He", "She")
                    items.append((distance, f"{prefix} {right}", f"{prefix} {wrong}"))
    return items


def capital_items() -> list[tuple[str, str, str, str]]:
    """(group, cue, text with the right spelling, text with the wrong one). Names should be capitalised, common nouns not."""
    items = []
    for group, (words, templates) in names.GROUPS.items():
        for cue, texts in templates.items():
            for template in texts:
                for word in words:
                    upper, lower = word[0].upper() + word[1:], word[0].lower() + word[1:]
                    right, wrong = (lower, upper) if group == "common_noun" else (upper, lower)
                    items.append((group, cue, template.format(x=right), template.format(x=wrong)))
    return items


class Prepared:
    """Everything the measures need that does not depend on the checkpoint, built once, the first time it is used."""

    def __init__(self, tokenizer: MyTokenizer, val_batches, token_counts: list[int], pairs_per: int | None = None):
        self.tokenizer, self.val_batches, self.token_counts, self.pairs_per = tokenizer, val_batches, token_counts, pairs_per

    def encode(self, text: str) -> list[int]:
        return [END_OF_DOC_ID] + self.tokenizer.tokenize(text)

    def encoded_pairs(self, pairs):
        return [(self.encode(p["good"]), self.encode(p["bad"])) for p in pairs]

    @cached_property
    def zorro(self):
        pairs = read_pairs("zorro", self.pairs_per)
        return pairs, self.encoded_pairs(pairs)

    @cached_property
    def band_of(self) -> torch.Tensor:
        return bands_from_counts(self.token_counts)

    @cached_property
    def copy_sequences(self) -> torch.Tensor:
        generator = torch.Generator().manual_seed(COPY_SEED)
        base_vocab = len(self.tokenizer.vocab) - len(self.tokenizer.special)  # chat tokens were never in pretraining
        return torch.randint(2, base_vocab, (COPY_COUNT, COPY_LENGTH), generator=generator)  # ids 0 and 1 are reserved

    @cached_property
    def pronoun(self):
        return [(d, self.encode(right), self.encode(wrong)) for d, right, wrong in pronoun_items()]

    @cached_property
    def capital(self):
        return [(g, c, self.encode(right), self.encode(wrong)) for g, c, right, wrong in capital_items()]


def bands_from_counts(counts: list[int]) -> torch.Tensor:
    """Band number (0 common, 1 medium, 2 rare) of each token id, from how often each occurs in training text."""
    total = sum(counts)
    band = torch.full((len(counts),), 2, dtype=torch.long)
    running = 0
    for token in sorted(range(len(counts)), key=lambda t: -counts[t]):
        if counts[token] == 0:
            break
        band[token] = 0 if running < BAND_SHARES[0] * total else 1 if running < BAND_SHARES[1] * total else 2
        running += counts[token]
    return band


MEASURES = {
    "zorro": lambda m, p: pair_accuracy(m, *p.zorro),
    "frequency_loss": lambda m, p: frequency_loss(m, p.val_batches, p.band_of),
    "copying": lambda m, p: copying(m, p.copy_sequences),
    "pronoun": lambda m, p: pronouns(m, p.pronoun),
    "capitals": lambda m, p: capitals(m, p.capital),
    "samples": lambda m, p: samples(m, p.tokenizer),
}
