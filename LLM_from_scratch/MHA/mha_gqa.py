"""Step 5b: grouped-query attention. Starts from mha_kv.py; AI added num_kv_heads and its assert. The GQA changes are hand-written."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupedQueryAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, num_kv_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        assert num_heads % num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        grouping = num_heads // num_kv_heads
        self.grouping = grouping
        self.head_dim = d_out // num_heads
        self.cl = context_length

        # TODO: from here down this is still plain multi-head attention with a cache.
        self.W_q = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_k = nn.Linear(d_in, d_out // grouping, bias=qkv_bias)
        self.W_v = nn.Linear(d_in, d_out // grouping, bias=qkv_bias)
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
        B, T, C = x.shape

        q = self.W_q(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if use_cache:
            # Extend kv cache along the time dimension
            if self.cache_k is None:
                self.cache_k = k
            else:
                self.cache_k = torch.cat((self.cache_k, k), dim=-2)
            k = self.cache_k
            if self.cache_v is None:
                self.cache_v = v
            else:
                self.cache_v = torch.cat((self.cache_v, v), dim=-2)
            v = self.cache_v

        k = torch.repeat_interleave(k, self.grouping, dim=1)
        v = torch.repeat_interleave(v, self.grouping, dim=1)
        # print(k.shape, q.shape)
        raw_scores = (q @ k.transpose(-1, -2)) / (self.head_dim**0.5)  # (B, H_q, T, T)
        if use_cache:
            trunc_mask = self.mask[self.cache_k.shape[-2] - T:self.cache_k.shape[-2], :self.cache_k.shape[-2]] # type:ignore
        else:
            trunc_mask = self.mask[:T, :T] # type:ignore
        masked_scores = torch.masked_fill(raw_scores, trunc_mask == 0, float('-inf'))
        attn_wts = F.softmax(masked_scores, dim=-1)
        attn_wts = self.dropout(attn_wts)

        context_vecs = attn_wts @ v
        context_vecs = context_vecs.transpose(1, 2).reshape(B, T, self.d_out)

        return self.W_o(context_vecs)


if __name__ == "__main__":  # AI-written
    torch.manual_seed(0)
    B, T, d_in, context_length = 2, 7, 11, 13
    num_kv_heads, group_size, head_dim = 2, 3, 5
    num_heads = num_kv_heads * group_size  # 6
    d_out = num_heads * head_dim  # 30

    gqa = GroupedQueryAttention(d_in, d_out, context_length, 0.0, num_heads, num_kv_heads).eval()
    x = torch.randn(B, T, d_in)

    with torch.no_grad():
        full = gqa(x)
        print(f"uncached: in {tuple(x.shape)} -> out {tuple(full.shape)}, expected {(B, T, d_out)}")

        steps = torch.cat([gqa(x[:, :5], use_cache=True), gqa(x[:, 5:], use_cache=True)], dim=1)
        print(f"cached (5 then 2 tokens) matches uncached: {torch.allclose(full, steps, atol=1e-5)}")
        print(f"cache_k {tuple(gqa.cache_k.shape)}, expected {(B, num_kv_heads, T, head_dim)}")
