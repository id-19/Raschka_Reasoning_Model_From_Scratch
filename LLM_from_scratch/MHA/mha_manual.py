import torch
from torch import nn
from torch.nn import functional as F

# RMS norm

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, n_heads, qkv_bias=False):
        super().__init__()
        assert d_out % n_heads == 0, "model_dim not divisible evenly per attention head!"
        self.d_in = d_in
        self.n_heads = n_heads
        self.head_dim = d_out // n_heads
        self.d_out = d_out

        self.cl = context_length

        # 1. Q,K,V
        self.W_q = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_k = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_v = nn.Linear(d_in, d_out, bias=qkv_bias)

        mask = torch.tril(torch.ones((context_length, context_length)))
        self.register_buffer('mask', mask)

        # 2. Dropout
        self.dropout = nn.Dropout(dropout)

        # 3. Output projection
        self.W_o = nn.Linear(d_out, d_out)

    def forward(self, x):
        B,T,C = x.shape
        assert C == self.d_in, f"input dimension expected: {self.d_in}, what we got: {C}"
        assert T <= self.cl, "Input longer than context length"
        # Get Q,K,V
        Q = self.W_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1,2)
        K = self.W_k(x).view(B, T, self.n_heads, self.head_dim).transpose(1,2)
        V = self.W_v(x).view(B, T, self.n_heads, self.head_dim).transpose(1,2)
        # Construct causal mask and attention scores
        raw_scores = (Q @ K.transpose(-1, -2)) / self.head_dim ** 0.5
        masked_scores = torch.masked_fill(input=raw_scores, mask=(self.mask[:T, :T] == 0), value=float('-inf'))
        final_scores = self.dropout(F.softmax(masked_scores, dim=-1))
        # assert torch.allclose(torch.sum(final_scores, dim=-1), torch.tensor(1.0)), f"Attention weights don't add up to 1, instead we get (B, H, T, T):{torch.sum(final_scores, dim=-1)}"
        # Get output, and then return output proj
        raw_out = (final_scores @ V).transpose(1,2).reshape(B,T, self.d_out)
        return self.W_o(raw_out)


# --- Smoke test on dummy data (AI-written) ---
if __name__ == "__main__":
    torch.manual_seed(0)
    B, d_in, d_out, context_length, n_heads = 2, 12, 24, 8, 3
    mha = MultiHeadAttention(d_in, d_out, context_length, dropout=0.1, n_heads=n_heads)
    mha.eval()

    for T in (context_length, 5):  # full length, then shorter than context_length
        x = torch.randn(B, T, d_in)
        out = mha(x)
        print(f"T={T}: input {tuple(x.shape)} -> output {tuple(out.shape)}")
