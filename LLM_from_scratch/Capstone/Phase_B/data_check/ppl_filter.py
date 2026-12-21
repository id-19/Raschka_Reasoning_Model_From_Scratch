"""Optional perplexity filter: flag the stories a trained model finds hardest.

Not run by default. Meant for a GPU later. Use:

    from ppl_filter import checkpoint_scorer, story_losses, flag_worst
    score = checkpoint_scorer("runs/xxx/latest.pt", "tokenizer.json", device="cuda")
    losses = story_losses(stories, score)          # mean loss per token, one number per story
    bad = flag_worst(losses, frac=0.02)            # indices of the worst 2%

Read a sample of the flagged stories before using the flag (see REPORT.md).
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

PHASE_B = Path(__file__).resolve().parent.parent


def model_scorer(model, encode, device="cpu", max_len=None):
    """Make score(text) -> mean next-token loss, from a model and an encode(text) -> ids function."""
    max_len = max_len or model.config.context_length

    @torch.no_grad()
    def score(text):
        ids = encode(text)[:max_len]
        if len(ids) < 2:
            return float("nan")
        x = torch.tensor([ids], device=device)
        logits = model(x[:, :-1]).float()
        return F.cross_entropy(logits[0], x[0, 1:]).item()

    return score


def checkpoint_scorer(checkpoint, tokenizer_json, device="cpu"):
    """Load a training checkpoint with the existing Phase B code and return a scorer."""
    sys.path.insert(0, str(PHASE_B))
    from generate import load_checkpoint
    from tokenizer import MyTokenizer

    tokenizer = MyTokenizer.load(str(tokenizer_json))
    _, model = load_checkpoint(checkpoint, device)
    return model_scorer(model, lambda t: tokenizer.tokenize(t, end_of_doc=False), device)


def story_losses(stories, score):
    """Mean per-token loss of each story (nan if the story is too short to score)."""
    return [score(s) for s in stories]


def flag_worst(losses, frac=0.02):
    """Indices of the worst `frac` of stories (highest loss). nan losses are never flagged."""
    ranked = sorted((i for i, x in enumerate(losses) if x == x), key=lambda i: -losses[i])
    return sorted(ranked[: int(len(ranked) * frac)])


def flag_above(losses, cutoff):
    """Indices of stories whose loss is above a fixed cutoff."""
    return [i for i, x in enumerate(losses) if x == x and x > cutoff]
