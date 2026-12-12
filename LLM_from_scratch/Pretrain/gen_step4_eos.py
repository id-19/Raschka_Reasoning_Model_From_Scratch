"""generate, step 4 of 4: end-of-text. Starts from your step 3 code.

Behaviour:
- eos_id=None: exactly step 3.
- eos_id set, batch size 1: generation stops as soon as the chosen token is eos_id.
  The output ends just before or just after that token (your choice).
  If eos_id never comes up, you get all max_new_tokens.
- Batches larger than 1 don't need to support eos.
- GPT-2's end-of-text id is 50256.

This is the final version: pretrain.py will import generate from here, and part 2 uses it.

Run (10 checks):  uv run python LLM_from_scratch/Pretrain/test_pretrain.py gen_step4_eos
"""
import torch
import torch.nn.functional as F

# Your step 3 code, copied over (only eos_id added to the signature).
def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):
    """idx: (B, T) LongTensor of token ids. Returns (B, T + n_new)."""
    n = 0
    B,T = idx.shape
    # g.manual_seed(42)
    while n < max_new_tokens:
        logits = model(idx[:, -context_size:])[:, -1]
        # print("LOGITS:", logits.shape)
        if temperature == 0 or top_k == 1:
            probs = F.softmax(logits, dim=-1) # just the last ones, (B, vocab_size)
            new_toks = torch.argmax(probs, dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            if top_k is None:
                new_toks = torch.multinomial(probs, num_samples=1) # (B, 1)
            else:
                values, indices = torch.topk(probs, k=top_k)
                values = F.normalize(values, dim=-1)
                new_idxs = torch.multinomial(values, num_samples=1).squeeze(-1) # (B, 1)
                new_toks = indices[torch.arange(B, device=indices.device), new_idxs].unsqueeze(-1)
        if B == 1 and eos_id != None and (new_toks == eos_id).item():
            break # break before
        idx = torch.cat((idx, new_toks), dim=-1)
        n += 1
    return idx
