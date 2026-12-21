"""Item 3: GPT-2 124M model (ch4, Core, Hand-write, 30 min target).

AI-written: imports, the config dict, class/method signatures, the spec comments, and __main__.
Hand-written (you): everything marked TODO.

Spec (from book_phase/llm_book_test_out.md, item 3):
- LayerNorm (scale + shift, eps, biased variance).
- GELU (tanh approximation).
- FeedForward with 4x expansion.
- TransformerBlock: pre-LN, dropout before each residual add.
- GPTModel: token + position embeddings, embedding dropout, blocks, final norm, out_head with bias=False.

Done when:
- Total parameter count is exactly 163,009,536, and 124,412,160 without the out_head (weight tying).
- Logits have shape (B, T, 50257).
- The model-level causality test passes.
- You compute the fp32 size in MB.

Rules: no AI, no book, no book repo, no old code of your own (your item 2 attention class is
the exception: the spec says to plug it in). PyTorch / tiktoken API docs are allowed.
Log start/end time and every lookup (API or concept).

Run the checks from the repo root:  uv run python LLM_from_scratch/GPT2/test_gpt2.py
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

# Your item 2 attention (cold rewrite, Pass):
# MultiHeadAttention(d_in, d_out, context_length, dropout, num_heads, qkv_bias=False)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "MHA"))
from mha_cold import MultiHeadAttention  # type: ignore  # noqa: E402  (found via the sys.path line above; editors may flag it, it runs fine)


class Config(dict):
    """A dict that also allows attribute access: cfg.emb_dim == cfg["emb_dim"]. (AI-written)"""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None


GPT_CONFIG_124M = Config({
    "vocab_size": 50257,     # GPT-2 BPE vocabulary
    "context_length": 1024,  # max tokens per sequence
    "emb_dim": 768,          # embedding / residual stream width
    "n_heads": 12,           # attention heads
    "n_layers": 12,          # transformer blocks
    "drop_rate": 0.1,        # dropout rate
    "qkv_bias": False,       # bias on the Q/K/V projections
})


class LayerNorm(nn.Module):
    """Spec: scale + shift, eps, biased variance. Normalizes over the last dim (emb_dim)."""

    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.beta = nn.Parameter(torch.zeros((emb_dim, )))
        self.gamma = nn.Parameter(torch.ones((emb_dim, )))

    def forward(self, x:torch.Tensor):  # (..., emb_dim) -> (..., emb_dim)
        # First normalise, then scale and shift(scale first)
        x = (x - torch.mean(x, dim=-1, keepdim=True)) / torch.sqrt(x.var(dim=-1, keepdim=True, unbiased=False) + self.eps)
        return x * self.gamma + self.beta


class GELU(nn.Module):
    """Spec: tanh approximation. No parameters."""

    def __init__(self):
        super().__init__()
        self.gelu = nn.GELU(approximate="tanh")

    def forward(self, x):  # elementwise, any shape
        return self.gelu(x)


class FeedForward(nn.Module):
    """Spec: 4x expansion."""

    def __init__(self, cfg):
        super().__init__()
        self.gelu = GELU()
        self.scale_up = nn.Linear(cfg.emb_dim, cfg.emb_dim * 4)
        self.scale_down = nn.Linear(cfg.emb_dim * 4, cfg.emb_dim)

    def forward(self, x):  # (B, T, emb_dim) -> (B, T, emb_dim)
        x = self.gelu(self.scale_up(x))
        return self.scale_down(x)


class TransformerBlock(nn.Module):
    """Spec: pre-LN, dropout before each residual add. Uses your MultiHeadAttention."""
    # I probably messed up somewhere in the forward here, and I'm only 90% confident that there was an out proj at the end of a tx block

    def __init__(self, cfg):
        # LN1 -> MHA(with RoPE) -> LN2 -> res_add -> FFN -> output projection
        # The residual addition at the end of the block is done by the outer module, not here
        super().__init__()
        self.ln1 = LayerNorm(cfg.emb_dim)
        # Dropout already applied in MHA
        self.attn = MultiHeadAttention(d_in = cfg.emb_dim, d_out = cfg.emb_dim, context_length = cfg.context_length, dropout = cfg.drop_rate, num_heads = cfg.n_heads, qkv_bias = cfg.qkv_bias)
        self.ln2 = LayerNorm(cfg.emb_dim)
        self.FFN = FeedForward(cfg)
        # self.out_proj = nn.Linear(cfg.emb_dim, cfg.emb_dim, bias=False)

        self.dropout = nn.Dropout(cfg.drop_rate)


    def forward(self, x):  # (B, T, emb_dim) -> (B, T, emb_dim)
        x = x + self.dropout(self.attn(self.ln1(x)))
        x = x + self.dropout(self.FFN(self.ln2(x)))
        return x


class GPTModel(nn.Module):
    """Spec: token + position embeddings, embedding dropout, blocks, final norm,
    out_head with bias=False. The output layer must be named `out_head` (the test looks it up)."""

    def __init__(self, cfg):
        super().__init__()
        # emb
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.emb_dim)
        self.pos_emb = nn.Embedding(cfg.context_length, cfg.emb_dim)
        self.dropout = nn.Dropout(cfg.drop_rate)
        # blocks
        self.blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        #  final norm
        self.fnorm = LayerNorm(cfg.emb_dim)
        # out head - iirc this is weight tied to the token emb table
        self.out_head = nn.Linear(cfg.emb_dim, cfg.vocab_size, bias=False)


    def forward(self, in_idx):  # (B, T) token ids -> (B, T, vocab_size) logits
        positions = torch.arange(in_idx.shape[-1], device=in_idx.device)
        emb = self.tok_emb(in_idx) + self.pos_emb(positions)
        emb = self.dropout(emb)
        x = self.blocks(emb)
        return self.out_head(self.fnorm(x))


if __name__ == "__main__":
    # torch.manual_seed(123)
    # model = GPTModel(GPT_CONFIG_124M)
    # model.eval()

    # idx = torch.randint(0, GPT_CONFIG_124M["vocab_size"], (2, 4))  # (batch, tokens)
    # logits = model(idx)
    # print("logits:", tuple(logits.shape))  # expect (2, 4, 50257)

    # for p in model.parameters():
    #     print(p.numel())
    # total = sum(p.numel() for p in model.parameters())
    # print(f"total params: {total:,}")  # expect 163,009,536
    g = GPTModel(GPT_CONFIG_124M)
    for name,_ in g.named_parameters():
        print(name)
