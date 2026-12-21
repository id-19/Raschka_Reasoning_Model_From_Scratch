"""Item 5: load OpenAI GPT-2 weights (ch5, Core, Bug hunt). AI-written.

Maps Hugging Face `gpt2` onto your item-3 GPTModel (qkv_bias=True, out_head tied to
the token embedding). This file runs. It also has planted bugs, mostly silent ones.
You aren't told how many.

Rules (from book_phase/llm_book_test_out.md):
1. Read it first. Write down every suspected bug (line number and why) before running anything.
2. Then run and debug. Note which bugs you found only by running.

Done when:
- In eval mode, your logits match HF GPT2LMHeadModel on a prompt of a few dozen tokens
  with a batch of at least 2.
- You report the actual max abs diff. A correct load is far below 1e-3, typically
  around 1e-4 or smaller in fp32. A diff near 1e-3 is a subtle mismatch
  (exact GELU instead of the tanh approximation, a wrong LayerNorm eps).
- The greedy continuation is coherent English.
- You add a short "What this does and doesn't verify" note:
  - Matching logits is strong evidence that the item 2-3 code computes the same
    function as GPT-2 in eval mode, because pretrained weights can't adapt around
    a bug the way training can.
  - It does not test dropout or train-mode behaviour, or positions beyond the
    prompt length. The causality test and item 4's training run cover those.

Run from the repo root:
  uv run python LLM_from_scratch/GPT2/load_weights.py
"""
import sys
from pathlib import Path

import tiktoken
import torch
from transformers import GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpt2_model import GPTModel, GPT_CONFIG_124M, Config  # type: ignore  # noqa: E402


def load_weights(model, hf_model):
    """Copy OpenAI GPT-2 weights into `model`. Names follow your item-3 classes."""
    src = hf_model.transformer
    emb = model.tok_emb.weight.shape[1]

    # GPT-2 ties the output head to the token embedding.
    model.out_head.weight.data.copy_(src.wte.weight.data)
    model.tok_emb.weight.data.copy_(src.wte.weight.data)
    model.pos_emb.weight.data.copy_(src.wpe.weight.data)

    for block, h in zip(model.blocks, src.h):
        # Conv1D stores (in, out). nn.Linear stores (out, in).
        # c_attn is Q, K, V concatenated on the out axis.
        q, k, v = h.attn.c_attn.weight.data.T.chunk(3, dim=0) # BUG: needed to split along last dim
        block.attn.W_q.weight.data.copy_(q)
        block.attn.W_k.weight.data.copy_(k)
        block.attn.W_v.weight.data.copy_(v)
        bq, bk, bv = h.attn.c_attn.bias.data.chunk(3, dim=-1) # BUG 2: Had to split along last dim, again
        block.attn.W_q.bias.data.copy_(bq)
        block.attn.W_k.bias.data.copy_(bk)
        block.attn.W_v.bias.data.copy_(bv)

        block.attn.W_o.weight.data.T.copy_(h.attn.c_proj.weight.data)
        block.attn.W_o.bias.data.copy_(h.attn.c_proj.bias.data)

        block.ln1.gamma.data.copy_(h.ln_1.weight.data) # BUG 3 & 4: gamma -> scaling, so copy weight. Beta is bias, so it copies bias
        block.ln1.beta.data.copy_(h.ln_1.bias.data)
        block.ln2.gamma.data.copy_(h.ln_2.weight.data)
        block.ln2.beta.data.copy_(h.ln_2.bias.data)

        block.FFN.scale_up.weight.data.copy_(h.mlp.c_fc.weight.data.T)
        block.FFN.scale_up.bias.data.copy_(h.mlp.c_fc.bias.data)
        block.FFN.scale_down.weight.data.copy_(h.mlp.c_proj.weight.data.T) # BUG 5: The reshape does not switch the axes, only changes the view
        block.FFN.scale_down.bias.data.copy_(h.mlp.c_proj.bias.data)

    model.fnorm.gamma.data.copy_(src.ln_f.weight.data)
    model.fnorm.beta.data.copy_(src.ln_f.bias.data) # BUG 6: Copying the bias of the final norm was missing


def greedy(model, idx, new_tokens):
    model.eval()
    for _ in range(new_tokens):
        logits = model(idx[:, -model.pos_emb.weight.shape[0]:])
        nxt = logits[:, -1].argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
    return idx


def main():
    torch.manual_seed(0)
    cfg = Config({**GPT_CONFIG_124M, "qkv_bias": True})
    model = GPTModel(cfg)
    hf = GPT2LMHeadModel.from_pretrained("gpt2")
    load_weights(model, hf)

    model.eval()
    hf.eval()
    enc = tiktoken.get_encoding("gpt2")
    texts = [
        "Every effort moves you closer to the work. The quiet street outside the old courthouse was already empty by the time the doors opened, and the clerk had set the papers out in a single row.",
        "The verdict was delivered on a Tuesday afternoon. Nobody in the crowded room spoke until the judge had closed the book and left the bench, and the rain kept on against the high windows.",
    ]
    ids = [enc.encode(t) for t in texts]
    width = min(len(x) for x in ids)
    batch = torch.tensor([x[:width] for x in ids])

    with torch.no_grad():
        ours = model(batch)
        ref = hf(batch).logits
    diff = (ours - ref).abs()
    print(f"batch {tuple(batch.shape)}  max abs diff {diff.max().item():.6e}  mean {diff.mean().item():.6e}")

    prompt = "Every effort moves you"
    out = greedy(model, torch.tensor([enc.encode(prompt)]), new_tokens=30)
    print("greedy:", enc.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
