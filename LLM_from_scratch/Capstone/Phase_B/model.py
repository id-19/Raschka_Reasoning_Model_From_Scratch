"""
Small decoder-only language model: GQA softmax layers and KDA layers in a repeating layout.

Pre-norm blocks, SwiGLU, RoPE in GQA only, no dropout, no biases (except KDA's a_bias).
Both attention types end with a sigmoid gate before W_o. RMSNorm and the KDA kernel run in
fp32 even under fp16 autocast.
"""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from kda_kernels import chunk_kda, get_kda_impl
from kda_kernels.kda_impls import run_kda_impl, split_dtype


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    context_length: int = 512
    layout: str = "KKKG"  # K = KDA block, G = GQA block; repeated until num_blocks is filled
    num_blocks: int = 8
    embed_dim: int = 256
    qkv_dim: int = 256
    n_heads: int = 4
    n_heads_kv: int = 2  # GQA only; KDA uses n_heads for q, k and v
    d_ff: int = 684
    tie_weights: bool = True
    kda_chunk: int = 32

    def __post_init__(self) -> None:
        if not self.layout or set(self.layout) - set("KG"):
            raise ValueError(f"layout must be a non-empty string of K and G, got {self.layout!r}")
        if self.num_blocks % len(self.layout):
            raise ValueError(f"num_blocks ({self.num_blocks}) must be a multiple of len(layout) ({len(self.layout)})")
        if self.qkv_dim % self.n_heads:
            raise ValueError(f"qkv_dim ({self.qkv_dim}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_heads_kv:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_heads_kv ({self.n_heads_kv})")
        if (self.qkv_dim // self.n_heads) % 2:
            raise ValueError("head width must be even for RoPE")
        if self.kda_chunk < 2 or self.kda_chunk & (self.kda_chunk - 1):
            raise ValueError(f"kda_chunk must be a power of two, at least 2, got {self.kda_chunk}")


class RMSNorm(nn.Module):
    """Scale only. Computed in at least fp32 whatever the input; returned in the input dtype."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.to(torch.promote_types(x.dtype, torch.float32))
            xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            return (xf * self.scale).to(x.dtype)


class OutputGate(nn.Module):
    """sigmoid(low(high(x))): a gate per output channel, through a low rank of head_dim."""

    def __init__(self, embed_dim: int, head_dim: int, qkv_dim: int) -> None:
        super().__init__()
        self.high = nn.Linear(embed_dim, head_dim, bias=False)
        self.low = nn.Linear(head_dim, qkv_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, embed_dim) -> (B, T, qkv_dim)
        return torch.sigmoid(self.low(self.high(x)))


def rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Rotate the pairs (x[i], x[i + D/2]) of x (B, H, T, D) by position * base^(-2i/D)."""
    T, D = x.shape[-2], x.shape[-1]
    freqs = base ** (-torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D)
    angles = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * freqs  # (T, D/2)
    cos, sin = angles.cos(), angles.sin()
    x1, x2 = x.float().chunk(2, dim=-1)
    out = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.to(x.dtype)


class GQA(nn.Module):
    """Causal softmax attention with n_heads query heads sharing n_heads_kv key/value heads."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_heads_kv = config.n_heads_kv
        self.grouping = config.n_heads // config.n_heads_kv
        self.head_dim = config.qkv_dim // config.n_heads
        self.qkv_dim = config.qkv_dim
        kv_dim = self.n_heads_kv * self.head_dim
        self.W_q = nn.Linear(config.embed_dim, config.qkv_dim, bias=False)
        self.W_k = nn.Linear(config.embed_dim, kv_dim, bias=False)
        self.W_v = nn.Linear(config.embed_dim, kv_dim, bias=False)
        self.gate = OutputGate(config.embed_dim, self.head_dim, config.qkv_dim)
        self.W_o = nn.Linear(config.qkv_dim, config.embed_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, embed_dim) -> (B, T, embed_dim)
        B, T, _ = x.shape
        q = self.W_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.n_heads_kv, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.n_heads_kv, self.head_dim).transpose(1, 2)
        q, k = rope(q), rope(k)
        k = torch.repeat_interleave(k, self.grouping, dim=1)
        v = torch.repeat_interleave(v, self.grouping, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # (B, H, T, head_dim)
        out = out.transpose(1, 2).reshape(B, T, self.qkv_dim)
        return self.W_o(out * self.gate(x))


class KDA(nn.Module):
    """Kimi Delta Attention: a delta-rule state with a per-channel decay, in chunks."""

    def __init__(self, config: ModelConfig, conv_size: int = 4) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.qkv_dim // config.n_heads
        self.qkv_dim = config.qkv_dim
        self.chunk = config.kda_chunk
        self.conv_size = conv_size
        E, D = config.embed_dim, config.qkv_dim
        self.W_q = nn.Linear(E, D, bias=False)
        self.W_k = nn.Linear(E, D, bias=False)
        self.W_v = nn.Linear(E, D, bias=False)
        self.q_conv = nn.Conv1d(D, D, conv_size, groups=D, bias=False)
        self.k_conv = nn.Conv1d(D, D, conv_size, groups=D, bias=False)
        self.v_conv = nn.Conv1d(D, D, conv_size, groups=D, bias=False)
        self.W_b = nn.Linear(E, config.n_heads, bias=False)  # write strength, one per head
        self.W_a_high = nn.Linear(E, self.head_dim, bias=False)  # decay, low rank, one per key channel
        self.W_a_low = nn.Linear(self.head_dim, D, bias=False)
        # Start with 1 - decay log-uniform in [0.001, 0.1], so the decay is 0.9 to 0.999.
        keep_gap = torch.exp(torch.empty(D).uniform_(math.log(0.001), math.log(0.1)))
        self.a_bias = nn.Parameter(torch.log((1 - keep_gap) / keep_gap))
        self.o_norm = RMSNorm(self.head_dim, eps=1e-5)
        self.gate = OutputGate(E, self.head_dim, D)
        self.W_o = nn.Linear(D, E, bias=False)

    def conv_silu(self, conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:  # causal: left-pad so token t sees only tokens <= t
        x = F.pad(x.transpose(1, 2), (self.conv_size - 1, 0))
        return F.silu(conv(x).transpose(1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, embed_dim) -> (B, T, embed_dim)
        B, T, _ = x.shape
        H, Dh = self.n_heads, self.head_dim
        q = self.conv_silu(self.q_conv, self.W_q(x))
        k = self.conv_silu(self.k_conv, self.W_k(x))
        v = self.conv_silu(self.v_conv, self.W_v(x))
        # The kernel does plain matmuls, which autocast would cast down to fp16: keep it in fp32.
        ft = torch.promote_types(x.dtype, torch.float32)  # fp32, or fp64 when the input is
        impl, lowp = get_kda_impl(), split_dtype(x.device.type)  # read before autocast is switched off
        with torch.autocast(device_type=x.device.type, enabled=False):
            q, k, v = (t.to(ft).view(B, T, H, Dh).transpose(1, 2) for t in (q, k, v))
            q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
            xf = x.to(ft)
            beta = torch.sigmoid(self.W_b(xf)).transpose(1, 2)  # (B, H, T)
            g = F.logsigmoid(self.W_a_low(self.W_a_high(xf)) + self.a_bias)
            g = g.view(B, T, H, Dh).transpose(1, 2)  # log decay, (B, H, T, Dh)
            if impl == "plain":
                o, _ = chunk_kda(q, k, v, g, beta, scale=1.0, chunk_size=self.chunk)
            else:  # "split" or the flash-linear-attention kernel on CUDA; speed and rounding only, see kda_impls.py
                o = run_kda_impl(impl, q, k, v, g, beta, 1.0, self.chunk, lowp)
            o = self.o_norm(o)
        o = o.transpose(1, 2).reshape(B, T, self.qkv_dim)
        return self.W_o(o * self.gate(x))


class SwiGLU(nn.Module):
    def __init__(self, embed_dim: int, d_ff: int) -> None:
        super().__init__()
        self.W_gate = nn.Linear(embed_dim, d_ff, bias=False)
        self.W_up = nn.Linear(embed_dim, d_ff, bias=False)
        self.W_down = nn.Linear(d_ff, embed_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W_down(F.silu(self.W_gate(x)) * self.W_up(x))


class Block(nn.Module):
    def __init__(self, config: ModelConfig, kind: str) -> None:
        super().__init__()
        self.kind = kind
        self.norm1 = RMSNorm(config.embed_dim)
        self.attn = KDA(config) if kind == "K" else GQA(config)
        self.norm2 = RMSNorm(config.embed_dim)
        self.ffn = SwiGLU(config.embed_dim, config.d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class ModelConstructor(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        kinds = (config.layout * config.num_blocks)[: config.num_blocks]
        self.tok_emb = nn.Embedding(config.vocab_size, config.embed_dim)
        self.blocks = nn.ModuleList(Block(config, kind) for kind in kinds)
        self.final_norm = RMSNorm(config.embed_dim)
        self.out_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        self.apply(self._init)
        for m in self.modules():  # the projections that write into the residual stream
            if isinstance(m, (GQA, KDA)):
                m.W_o.weight.data.mul_(1 / math.sqrt(2 * config.num_blocks))
            elif isinstance(m, SwiGLU):
                m.W_down.weight.data.mul_(1 / math.sqrt(2 * config.num_blocks))
            # o_norm makes KDA's output about 15 times louder than GQA's, which buries the token embeddings
            # and stalls training at the word-frequency loss. Start it at GQA's level instead.
            if isinstance(m, KDA):
                m.o_norm.scale.data.fill_(0.05)
        if config.tie_weights:
            self.out_head.weight = self.tok_emb.weight

    @staticmethod
    def _init(m: nn.Module) -> None:
        # The KDA convs keep PyTorch's default: at 0.02 they would shrink their input about 25 times.
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())  # parameters() lists a tied weight once

    def forward(self, ids: torch.Tensor) -> torch.Tensor:  # (B, T) token ids -> (B, T, vocab_size) logits
        if ids.shape[1] > self.config.context_length:
            raise ValueError(f"got {ids.shape[1]} tokens, context_length is {self.config.context_length}")
        x = self.tok_emb(ids)
        for block in self.blocks:
            x = block(x)
        return self.out_head(self.final_norm(x))

    if TYPE_CHECKING:  # so that type checkers know model(ids) returns a tensor; no effect at runtime
        def __call__(self, ids: torch.Tensor) -> torch.Tensor: ...


HYBRID = ModelConfig()
# KDA layers have more weights than GQA layers (conv, decay and beta projections, full-width k and v),
# so the all-GQA model gets a wider SwiGLU to land within 1% of the hybrid's total.
VANILLA = ModelConfig(layout="G", d_ff=784)
