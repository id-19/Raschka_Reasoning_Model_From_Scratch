"""Step 5d: QK-norm. Starts from mha_rope.py (your passing RoPE code); AI added qk_norm_eps and, at your request, the QK-norm lines (q_norm/k_norm)."""
import torch
import torch.nn as nn
import torch.nn.functional as F



class QKNormAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, num_kv_heads, rope_base=10000.0, qk_norm_eps=1e-6, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        assert num_heads % num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        grouping = num_heads // num_kv_heads
        self.grouping = grouping
        self.head_dim = d_out // num_heads
        assert self.head_dim % 2 == 0, "head_dim must be even: RoPE rotates pairs of features"
        self.rope_base = rope_base
        self.qk_norm_eps = qk_norm_eps
        self.cl = context_length

        # RoPE init - for every position i,j in (context_length, head_dim)....calculate cos and sin as tuple(cos, sin)
        # pos * theta_i
        thetas = torch.tensor([rope_base**(-i / self.head_dim) for i in range(0, self.head_dim, 2)])
        angle_pos = torch.outer(torch.arange(context_length), thetas)
        cos_buf = torch.cos(angle_pos)
        sin_buf = torch.sin(angle_pos) # Both are (cl, head_dim/2)
        self.register_buffer("cos_buf", cos_buf)
        self.register_buffer("sin_buf", sin_buf)

        # QK-norm: per-head RMSNorm over head_dim, weight shape (head_dim,) shared across heads
        self.q_norm = nn.RMSNorm(self.head_dim, eps=qk_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=qk_norm_eps)

        # Normal init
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
        self.cache_len = 0


    def reset_cache(self):
        self.cache_k = None
        self.cache_v = None
        self.cache_len = 0


    def _rot_q_k(self, q, k, start_offset=0):
        # For each ith pair of dims in q or k at temporal position pos:
        # (a,b) = (a*cos(pos*theta_i) - b*sin(pos * theta_i+1), a*sin(pos*theta_i) + b*cos(pos*theta_i)
        # Calculate cos and sin of the odd and even separately, then use ele-wise ops to get result
        T = q.shape[-2]
        true_indexes = start_offset + torch.arange(T)
        true_cos = self.cos_buf[true_indexes] # type:ignore
        true_sin = self.sin_buf[true_indexes] # type:ignore
        # print(true_cos.shape)
        # For Q
        a = q[:,:,:, 0::2]
        b = q[:,:,:, 1::2]
        a1,b1 = a * true_cos - b * true_sin, a * true_sin + b * true_cos
        new_q = torch.stack([a1,b1], dim=-1).flatten(start_dim=-2) # (B, H, T/2!, 2) so -2 flattens last dim along T dimension
        # assert not torch.allclose(q, new_q), "The old and new q are the same!"
        # print("Q:", (q - new_q)[0, 0])
        # For K
        a = k[:,:,:, 0::2]
        b = k[:,:,:, 1::2]
        a1,b1 = a * true_cos - b * true_sin, a * true_sin + b * true_cos
        new_k = torch.stack([a1,b1], dim=-1).flatten(start_dim=-2) # (B, H, T/2!, 2) so -2 flattens along T dimension
        # print("K: ", (k - new_k)[0,0])
        # print(q.shape, k.shape)
        return new_q, new_k


    def forward(self, x, use_cache=False):
        B, T, _ = x.shape

        q = self.W_q(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = self.q_norm(q), self.k_norm(k)  # norm before RoPE, and before k is cached
        q,k = self._rot_q_k(q,k, start_offset=self.cache_len)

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
            self.cache_len += T

        k = torch.repeat_interleave(k, self.grouping, dim=1)
        v = torch.repeat_interleave(v, self.grouping, dim=1)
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


if __name__ == "__main__":
    torch.manual_seed(0)
    m = QKNormAttention(d_in=10, d_out=32, context_length=16, dropout=0.0, num_heads=4, num_kv_heads=2)
    x = torch.randn(2, 6, 10)  # (batch, tokens, d_in)
    out = m(x)
    print(out.shape)  # expect torch.Size([2, 6, 32])
    # print(out)
