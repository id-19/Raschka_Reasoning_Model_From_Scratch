"""Item 7 checks: collate (AI-written test file).

Run from the repo root:  uv run python LLM_from_scratch/Instruct/test_collate.py [module]
Default is collate_step1 (8 checks). collate_step2 runs those plus the 6 prompt-masking checks.
"""
import copy
import importlib
import inspect
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

name = sys.argv[1] if len(sys.argv) > 1 else "collate_step1"
module = importlib.import_module(name)
STEP = 2 if hasattr(module, "collate") and "mask_prompt" in inspect.signature(module.collate).parameters else 1
collate = module.collate
if STEP == 2:  # the step 1 checks must still pass with mask_prompt=False
    def collate(batch, **kw):
        return module.collate([(ids, 1) for ids in batch], mask_prompt=False, **kw)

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


def small_model():
    cfg = type(CFG)({**CFG, "context_length": 16, "emb_dim": 16, "n_heads": 4, "n_layers": 2, "drop_rate": 0.0})
    torch.manual_seed(0)
    return GPTModel(cfg).eval()


def loss_ignores_padding():
    """The padded batch's loss equals the per-token average over the examples run one at a time."""
    model = small_model()
    with torch.no_grad():
        x, y = collate(copy.deepcopy(BATCH))
        got = F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
        total = sum(F.cross_entropy(model(torch.tensor([ids]))[0], torch.tensor(ids[1:] + [EOT]),
                                    reduction="sum").item() for ids in BATCH)
    want = total / sum(len(ids) for ids in BATCH)
    return abs(got - want) < 1e-4, f"got {got:.5f}, want {want:.5f}"


# ---------------- step 2: prompt masking ----------------

PAIRS = [([0, 1, 2, 3, 4], 2), ([5, 6], 1), ([7, 8, 9], 2)]


def mask_inputs():
    x, _ = module.collate(copy.deepcopy(PAIRS))
    return same(x, [[0, 1, 2, 3, 4], [5, 6, EOT, EOT, EOT], [7, 8, 9, EOT, EOT]])


def mask_targets():
    _, y = module.collate(copy.deepcopy(PAIRS))
    return same(y, [[IGN, 2, 3, 4, EOT], [6, EOT, IGN, IGN, IGN], [IGN, 9, EOT, IGN, IGN]])


def mask_no_prompt():
    _, y = module.collate([([1, 2, 3], 0), ([4], 0)])
    return same(y, [[2, 3, EOT], [EOT, IGN, IGN]])


def mask_custom_ignore():
    _, y = module.collate([([1, 2, 3, 4], 3), ([5, 6], 1)], pad_token_id=99, ignore_index=-1)
    return same(y, [[-1, -1, 4, 99], [6, 99, -1, -1]])


def mask_max_length():
    x, y = module.collate([([0, 1, 2, 3, 4], 2), ([5, 6, 7, 8], 3)], allowed_max_length=2)
    ok = x.tolist() == [[0, 1], [5, 6]] and y.tolist() == [[IGN, 2], [IGN, IGN]]
    return ok, f"got {x.tolist()} and {y.tolist()}, want [[0, 1], [5, 6]] and [[{IGN}, 2], [{IGN}, {IGN}]]"


def mask_loss():
    """The batch's loss equals the average over response and end-of-text predictions, one example at a time."""
    model = small_model()
    with torch.no_grad():
        x, y = module.collate(copy.deepcopy(PAIRS))
        got = F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
        losses = []
        for ids, prompt_len in PAIRS:
            seq = ids + [EOT]
            logp = F.log_softmax(model(torch.tensor([ids]))[0], dim=-1)
            losses += [-logp[i - 1, seq[i]].item() for i in range(prompt_len, len(seq))]
    want = sum(losses) / len(losses)
    return abs(got - want) < 1e-4, f"got {got:.5f}, want {want:.5f}"


check("shape is (B, longest example), dtype int64", shapes)
check("inputs match a hand-made batch of 3 lengths", inputs_expected)
check("targets match a hand-made batch of 3 lengths", targets_expected)
check("examples of equal length still end with an end-of-text target", equal_lengths)
check("pad_token_id and ignore_index are respected", custom_ids)
check("allowed_max_length", max_length)
check("the caller's lists are unchanged", not_modified)
check("padding does not affect the loss", loss_ignores_padding)
if STEP == 2:
    print("-- prompt masking --")
    check("masked: inputs still contain the prompt", mask_inputs)
    check("masked: targets match a hand-made batch", mask_targets)
    check("masked: prompt_len = 0", mask_no_prompt)
    check("masked: custom ignore_index", mask_custom_ignore)
    check("masked: allowed_max_length, with one cut inside the prompt", mask_max_length)
    check("masked: the loss covers the response and end-of-text only", mask_loss)
print(f"\n{sum(results)}/{len(results)} passed")
