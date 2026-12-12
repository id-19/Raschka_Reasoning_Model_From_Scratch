"""Item 7 checks: collate (AI-written test file).

Run from the repo root:  uv run python LLM_from_scratch/Instruct/test_collate.py [module]
"""
import copy
import importlib
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

name = sys.argv[1] if len(sys.argv) > 1 else "collate_step1"
collate = importlib.import_module(name).collate

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "GPT2"))
from gpt2_model import GPT_CONFIG_124M as CFG, GPTModel  # type: ignore  # noqa: E402

EOT, IGN = 50256, -100
BATCH = [[0, 1, 2, 3, 4], [5, 6], [7, 8, 9]]
results = []


def check(name, fn):
    try:
        ok, detail = fn()
    except Exception as e:  # a crash counts as a failure
        ok, detail = False, f"{type(e).__name__}: {str(e)[:120]}"
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def same(got, want):
    return got.tolist() == want, f"got {got.tolist()}, want {want}"


def shapes():
    x, y = collate(copy.deepcopy(BATCH))
    ok = x.shape == y.shape == (3, 5) and x.dtype == y.dtype == torch.long
    return ok, f"inputs {tuple(x.shape)} {x.dtype}, targets {tuple(y.shape)} {y.dtype}, want (3, 5) int64"


def inputs_expected():
    x, _ = collate(copy.deepcopy(BATCH))
    return same(x, [[0, 1, 2, 3, 4], [5, 6, EOT, EOT, EOT], [7, 8, 9, EOT, EOT]])


def targets_expected():
    _, y = collate(copy.deepcopy(BATCH))
    return same(y, [[1, 2, 3, 4, EOT], [6, EOT, IGN, IGN, IGN], [8, 9, EOT, IGN, IGN]])


def equal_lengths():
    _, y = collate([[1, 2, 3], [4, 5, 6]])
    return same(y, [[2, 3, EOT], [5, 6, EOT]])


def custom_ids():
    x, y = collate([[1, 2, 3], [4]], pad_token_id=99, ignore_index=-1)
    ok = x.tolist() == [[1, 2, 3], [4, 99, 99]] and y.tolist() == [[2, 3, 99], [99, -1, -1]]
    return ok, f"got {x.tolist()} and {y.tolist()}"


def max_length():
    x, y = collate(copy.deepcopy(BATCH), allowed_max_length=3)
    ok = x.tolist() == [[0, 1, 2], [5, 6, EOT], [7, 8, 9]] and y.tolist() == [[1, 2, 3], [6, EOT, IGN], [8, 9, EOT]]
    x2, y2 = collate(copy.deepcopy(BATCH), allowed_max_length=100)
    ok2 = x2.shape == y2.shape == (3, 5)
    return ok and ok2, f"n=3: {x.tolist()} and {y.tolist()}; n=100: shape {tuple(x2.shape)}, want (3, 5)"


def not_modified():
    batch = copy.deepcopy(BATCH)
    first = collate(batch)
    second = collate(batch)
    ok = batch == BATCH and all(torch.equal(a, b) for a, b in zip(first, second))
    return ok, f"caller's batch is now {batch}"


def loss_ignores_padding():
    """The padded batch's loss equals the per-token average over the examples run one at a time."""
    cfg = type(CFG)({**CFG, "context_length": 16, "emb_dim": 16, "n_heads": 4, "n_layers": 2, "drop_rate": 0.0})
    torch.manual_seed(0)
    model = GPTModel(cfg).eval()
    with torch.no_grad():
        x, y = collate(copy.deepcopy(BATCH))
        got = F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
        total = sum(F.cross_entropy(model(torch.tensor([ids]))[0], torch.tensor(ids[1:] + [EOT]),
                                    reduction="sum").item() for ids in BATCH)
    want = total / sum(len(ids) for ids in BATCH)
    return abs(got - want) < 1e-4, f"got {got:.5f}, want {want:.5f}"


check("shape is (B, longest example), dtype int64", shapes)
check("inputs match a hand-made batch of 3 lengths", inputs_expected)
check("targets match a hand-made batch of 3 lengths", targets_expected)
check("examples of equal length still end with an end-of-text target", equal_lengths)
check("pad_token_id and ignore_index are respected", custom_ids)
check("allowed_max_length", max_length)
check("the caller's lists are unchanged", not_modified)
check("padding does not affect the loss", loss_ignores_padding)
print(f"\n{sum(results)}/{len(results)} passed")
