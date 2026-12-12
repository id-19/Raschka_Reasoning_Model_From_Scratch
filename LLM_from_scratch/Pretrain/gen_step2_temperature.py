"""generate, step 2 of 4: temperature. Start from your step 1.

Behaviour:
- temperature == 0.0: exactly step 1 (greedy).
- temperature > 0: each new token is drawn at random. The chance of drawing token v
  is softmax(logits / temperature)[v], where logits are the model's next-token scores.
  - Different seeds give different outputs; the same seed gives the same output.
  - Small temperatures behave almost like greedy; large ones approach uniform.
- Everything else from step 1 still holds (shape, prompt kept, context cropping).

Run (6 checks):  uv run python LLM_from_scratch/Pretrain/test_pretrain.py gen_step2_temperature
"""
import torch
import torch.nn.functional as F


# Your step 1 code, copied over (only temperature added to the signature).
def generate(model, idx, max_new_tokens, context_size, temperature=0.0):
    """idx: (B, T) LongTensor of token ids. Returns (B, T + max_new_tokens)."""
    n = 0
    # g.manual_seed(42)
    while n < max_new_tokens:
        logits = model(idx[:, -context_size:])
        if temperature==0:
            probs = F.softmax(logits, dim=-1)[:, -1] # just the last ones, (B, vocab_size)
            new_toks = torch.argmax(probs, dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits / temperature, dim=-1)[:, -1]
            # print(probs.shape)
            new_toks = torch.multinomial(probs, num_samples=1) # (B, 1)
        idx = torch.cat((idx, new_toks), dim=-1)
        n += 1
    return idx
