"""Item 2, cold rewrite. AI wrote the imports and __init__; forward is hand-written."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_q = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_k = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_v = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_o = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.cl = context_length
        # (context_length, context_length) bool
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(self.cl, self.cl)),
        )

    def forward(self, x):  # x: (B, T, d_in) -> (B, T, d_out)
        B,T,C = x.shape

        q = self.W_q(x).view(B,T, self.num_heads, self.head_dim).transpose(1,2)
        k = self.W_k(x).view(B,T, self.num_heads, self.head_dim).transpose(1,2)
        v = self.W_v(x).view(B,T, self.num_heads, self.head_dim).transpose(1,2)

        # print(q.shape, k.shape)
        raw_scores = (q @ k.transpose(-1,-2)) / (self.head_dim**0.5)
        masked_scores = torch.masked_fill(raw_scores, self.mask[:T, :T] == 0, float('-inf')) # type:ignore
        attn_wts = F.softmax(masked_scores, dim=-1)
        attn_wts = self.dropout(attn_wts)
        # print(attn_wts)

        context_vecs = attn_wts @ v
        # reshape and return
        context_vecs = context_vecs.transpose(1,2).reshape(B, T, self.d_out)

        return self.W_o(context_vecs)




if __name__ == "__main__":  # AI-written
    torch.manual_seed(0)
    B, T, d_in, context_length = 2, 7, 11, 13
    num_heads, head_dim = 3, 5
    d_out = num_heads * head_dim  # 15: can't be prime, it has to split into heads

    mha = MultiHeadAttention(d_in, d_out, context_length, dropout=0.0, num_heads=num_heads)
    x = torch.randn(B, T, d_in)
    out = mha(x)
    print(f"in {tuple(x.shape)} -> out {tuple(out.shape)}, expected {(B, T, d_out)}")
