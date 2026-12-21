"""Checks for sft.py. Run from Phase_B: uv run --no-sync python -m tests.test_sft [check_name]"""

import hashlib
import sys
import tempfile
import traceback
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from generate import load_checkpoint
from model import ModelConfig, ModelConstructor
from sft import IGNORE, collate, examples, masked_loss, sft_step
from train import TrainConfig, make_optimizers

SMALL = dict(vocab_size=50, context_length=16, num_blocks=4, embed_dim=32, qkv_dim=32, n_heads=4, n_heads_kv=2, d_ff=48, kda_chunk=8)
LAYOUTS = (ModelConfig(layout="KKKG", **SMALL), ModelConfig(layout="G", **SMALL))
NO_SCALER = torch.amp.GradScaler("cpu", enabled=False)


def make_model(config: ModelConfig, seed: int = 0) -> ModelConstructor:
    torch.manual_seed(seed)
    model = ModelConstructor(config)
    with torch.no_grad():  # larger weights than the training init, so the outputs differ visibly
        for name, p in model.named_parameters():
            if name.split(".")[-1] not in ("a_bias", "scale"):
                p.copy_(torch.randn_like(p) * 0.3)
    return model


# (ids, prompt length). A: prompt 7 8 9, response 5 then end-of-document 0. B: prompt 1 2 3 4 6, response 7 8 then 0.
A, B = ([7, 8, 9, 5, 0], 3), ([1, 2, 3, 4, 6, 7, 8, 0], 5)
LENGTHS = [4, 7]  # real input tokens per row


def shift_and_mask_by_hand() -> None:
    inputs, targets = collate([A, B])
    n = IGNORE
    assert inputs.tolist() == [[7, 8, 9, 5, 0, 0, 0], [1, 2, 3, 4, 6, 7, 8]], inputs
    # Row A targets are 8 9 5 0: the two prompt tokens 8, 9 are masked, 5 (first response token) and 0 are kept.
    # Row B targets are 2 3 4 6 7 8 0: 2 3 4 6 are prompt, 7 8 0 are kept. Padding is masked.
    assert targets.tolist() == [[n, n, 5, 0, n, n, n], [n, n, n, n, 7, 8, 0]], targets


def end_of_document_is_trained_on() -> None:
    _, targets = collate([A, B])
    assert int((targets == 0).sum()) == 2 and targets[0, 3] == 0 and targets[1, 6] == 0
    assert targets[0, 2] == 5 and targets[1, 4] == 7  # first response tokens


def loss_is_mean_over_unmasked_only() -> None:
    logits = torch.randn(2, 7, 50, generator=torch.Generator().manual_seed(0))
    _, targets = collate([A, B])
    keep = targets != IGNORE
    rows, cols = keep.nonzero(as_tuple=True)
    manual = torch.stack([-torch.log_softmax(logits[r, c], -1)[targets[r, c]] for r, c in zip(rows, cols)]).mean()
    assert int(keep.sum()) == 5
    assert torch.allclose(masked_loss(logits, targets), manual, atol=1e-6)
    assert abs(float(masked_loss(logits, targets)) - float(masked_loss(logits, targets, "sum")) / targets.numel()) > 0.1


def padding_does_not_change_loss_or_logits() -> None:
    for config in LAYOUTS:
        model = make_model(config).eval()
        inputs, targets = collate([A, B])
        wide, other = (torch.cat([inputs, torch.randint(1, 50, (2, 4))], 1) for _ in range(2))  # 4 more columns
        for r, n in enumerate(LENGTHS):
            wide[r, :n] = other[r, :n] = inputs[r, :n]
            other[r, n:] = torch.randint(1, 50, (other.shape[1] - n,))  # different junk in the padding
            wide[r, n:] = 0
        wide_targets = torch.cat([targets, torch.full((2, 4), IGNORE)], 1)
        with torch.no_grad():
            base, one, two = model(inputs), model(wide), model(other)
        for r, n in enumerate(LENGTHS):
            assert torch.allclose(base[r, :n], one[r, :n], atol=1e-5), config.layout
            assert torch.allclose(one[r, :n], two[r, :n], atol=1e-5), config.layout
        assert torch.allclose(masked_loss(base, targets), masked_loss(one, wide_targets), atol=1e-5)
        assert torch.allclose(masked_loss(one, wide_targets), masked_loss(two, wide_targets), atol=1e-5)


def few_steps_lower_the_loss() -> None:
    for config in LAYOUTS:
        model = make_model(config).train()
        tc = TrainConfig(total_steps=10, peak_lr=3e-3, optimizer="adamw")
        optimizers = make_optimizers(model, tc)
        inputs, targets = collate([A, B])
        losses = [sft_step(model, optimizers, NO_SCALER, inputs, targets, tc, 3e-3)[0] for _ in range(6)]
        assert losses[-1] < losses[0] - 0.1, losses


def input_checkpoint_is_unchanged() -> None:
    model = make_model(LAYOUTS[0])
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "latest.pt"
        torch.save({"model": model.state_dict(), "model_config": asdict(model.config)}, path)
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        _, loaded = load_checkpoint(path)
        loaded.train()
        tc = TrainConfig(total_steps=10, optimizer="adamw")
        inputs, targets = collate([A, B])
        sft_step(loaded, make_optimizers(loaded, tc), NO_SCALER, inputs, targets, tc, 1e-3)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == before
        assert sorted(p.name for p in Path(d).iterdir()) == ["latest.pt"]


def parsing_rule() -> None:
    rows = ["Words: a, b", "Summary: s", "Story: ", "", "Once.", "Twice.", "Features: Dialogue", "<|endoftext|>",
            "Story: ", "", "Only story.", "<|endoftext|>", "Words: x", "<|endoftext|>", "Words: y", "Story: ", "<|endoftext|>"]
    stats: Counter = Counter()
    got = list(examples(rows, stats))
    assert got[0] == ("Words: a, b\nSummary: s\nFeatures: Dialogue\nStory:", "\n\nOnce.\nTwice."), got[0]
    assert got[1] == ("Story:", "\n\nOnly story."), got[1]
    assert len(got) == 2 and stats["examples"] == 4 and stats["moved_trailing_fields"] == 1
    assert stats["drop_story_marker"] == 1 and stats["drop_empty_story"] == 1


def reads_rows_lazily() -> None:
    read = 0

    def rows():  # an endless stream: only a lazy reader returns
        nonlocal read
        while True:
            for row in ("Words: a", "Story: ", "Once.", "<|endoftext|>"):
                read += 1
                assert read < 1000, "the whole stream is read before the first example"
                yield row

    assert next(examples(rows(), Counter())) == ("Words: a\nStory:", "\n\nOnce.") and read == 4


CHECKS = [shift_and_mask_by_hand, end_of_document_is_trained_on, loss_is_mean_over_unmasked_only, padding_does_not_change_loss_or_logits,
          few_steps_lower_the_loss, input_checkpoint_is_unchanged, parsing_rule, reads_rows_lazily]

if __name__ == "__main__":
    chosen = [c for c in CHECKS if len(sys.argv) < 2 or c.__name__ == sys.argv[1]]
    passed = 0
    for check in chosen:
        try:
            check()
        except Exception:
            print(f"FAIL  {check.__name__}")
            traceback.print_exc()
        else:
            passed += 1
            print(f"ok    {check.__name__}")
    print(f"{passed}/{len(chosen)} passed")
    sys.exit(passed != len(chosen))
