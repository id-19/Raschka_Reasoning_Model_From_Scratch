"""generate, step 1 of 4: greedy decoding.

Behaviour:
- Returns (B, T + max_new_tokens). The first T columns are the prompt, unchanged.
- Every new token is the one the model scores highest as the next token,
  given the sequence so far (prompt + tokens generated before it).
- The model never sees more than the last context_size tokens, even when
  prompt + new tokens is longer than the model's own context length.
- Same input, same output, every time.

Run (4 checks):  uv run python LLM_from_scratch/Pretrain/test_pretrain.py gen_step1_greedy
"""
import torch
import torch.nn.functional as F


def generate(model, idx, max_new_tokens, context_size):
    """idx: (B, T) LongTensor of token ids. Returns (B, T + max_new_tokens)."""
    n = 0
    g = torch.Generator()
    g.manual_seed(42)
    while n < max_new_tokens:
        logits = model(idx[:, -context_size:])
        probs = F.softmax(logits, dim=-1)[:, -1] # just the last ones, (B, vocab_size)
        # new_toks = torch.multinomial(probs, num_samples=1, generator=g) # (B, 1)
        # print(probs)
        new_toks = torch.argmax(probs, dim=-1, keepdim=True)
        # print(new_toks, new_toks.shape)
        idx = torch.cat((idx, new_toks), dim=-1)
        n += 1
    return idx
