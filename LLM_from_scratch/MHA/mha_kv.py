"""Step 5a: KV cache. Starts from mha_cold.py; AI added the cache state and reset_cache. The cache logic in forward is hand-written."""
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
        self.cl = context_length

        self.W_q = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_k = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_v = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_o = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

        # (context_length, context_length), 1 = may attend
        self.register_buffer("mask", torch.tril(torch.ones(self.cl, self.cl)))

        # None = empty. persistent=False keeps them out of state_dict.
        self.register_buffer("cache_k", None, persistent=False)
        self.register_buffer("cache_v", None, persistent=False)

    def reset_cache(self):
        self.cache_k = None
        self.cache_v = None

    def forward(self, x, use_cache=False):
        # use_cache=False: x is the whole sequence, and the cache is neither read nor written.
        # use_cache=True:  x holds only the new tokens, which come after whatever is cached.
        B, T, C = x.shape


        q = self.W_q(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        if use_cache == True:
            # Extend kv cache
            if self.cache_k is None:
                self.cache_k = k
            else:
                self.cache_k = torch.cat((self.cache_k, k), dim=-2) # Along time dimension, B, H, T', D
            k = self.cache_k
            if self.cache_v is None:
                self.cache_v = v
            else:
                self.cache_v = torch.cat((self.cache_v, v), dim=-2)
            v = self.cache_v

        raw_scores = (q @ k.transpose(-1, -2)) / (self.head_dim**0.5) # Raw scores is (T_new, T_total) for cache
        if use_cache:
            trunc_mask = self.mask[self.cache_k.shape[-2] - T:self.cache_k.shape[-2], :self.cache_k.shape[-2]] # type:ignore
        else:
            trunc_mask = self.mask[:T, :T] # type:ignore
        masked_scores = torch.masked_fill(raw_scores, trunc_mask == 0, float('-inf'))
        attn_wts = F.softmax(masked_scores, dim=-1)
        attn_wts = self.dropout(attn_wts)

        context_vecs = attn_wts @ v # (B,H, tn, to)
        context_vecs = context_vecs.transpose(1, 2).reshape(B, T, self.d_out)

        return self.W_o(context_vecs)

if __name__ == '__main__':
    torch.manual_seed(0)
    B, T, d_in, context_length = 2, 7, 11, 100
    num_heads, head_dim = 3, 5
    d_out = num_heads * head_dim  # 15: can't be prime, it has to split into heads

    mha = MultiHeadAttention(d_in, d_out, context_length, dropout=0.0, num_heads=num_heads)
    x = torch.randn(B, T, d_in)
    out = mha(x, use_cache=True)
    out1 = mha(x, use_cache=False)
    x = torch.randn(B, T, d_in)
    out = mha(x, use_cache=True)
    print(f"in {tuple(x.shape)} -> out {tuple(out.shape)}, expected {(B, T, d_out)}")
