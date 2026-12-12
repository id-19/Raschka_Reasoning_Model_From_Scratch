"""generate, step 3 of 4: top-k. Starts from your step 2 code.

Behaviour:
- top_k=None: exactly step 2.
- top_k=k: only the k tokens with the highest next-token scores can ever be chosen.
  Among those k, the chance of each is its temperature-scaled softmax probability,
  renormalized over just those k. Every other token has chance exactly 0.
- top_k=1 with any temperature > 0 gives the same output as greedy.
- Greedy (temperature 0.0) with any top_k gives the same output as greedy.

Run (9 checks):  uv run python LLM_from_scratch/Pretrain/test_pretrain.py gen_step3_topk
"""
import torch
import torch.nn.functional as F


# Your step 2 code, copied over (only top_k added to the signature).
def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None):
    """idx: (B, T) LongTensor of token ids. Returns (B, T + max_new_tokens)."""
    n = 0
    B,T = idx.shape
    # g.manual_seed(42)
    while n < max_new_tokens:
        logits = model(idx[:, -context_size:])[:, -1]
        if temperature == 0 or top_k == 1:
            probs = F.softmax(logits, dim=-1) # just the last ones, (B, vocab_size)
            new_toks = torch.argmax(probs, dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            if top_k is None:
                new_toks = torch.multinomial(probs, num_samples=1) # (B, 1)
            else:
                values, indices = torch.topk(probs, k=top_k)
                values = values / values.sum()
                new_idxs = torch.multinomial(values, num_samples=1).squeeze(-1) # (B, 1)
                new_toks = indices[torch.arange(B), new_idxs].unsqueeze(-1)
        idx = torch.cat((idx, new_toks), dim=-1)
        n += 1
    return idx
