"""Three ways to run the KDA kernel, chosen at run time. They change speed and rounding, not the model.

    plain     kda_ops.chunk_kda as it is: everything in fp32 (fp64 stays fp64). The default.
    split     the same maths, with the query-side score matrix P built from fp16 (autocast dtype) matmuls.
              Three things stay in fp32 (fp64 stays fp64): the log-decay cumsum and the decay factors built
              from it; the triangular system (M, its inverse, U and W); the carried state and everything that
              reads or writes it. P is cast back to fp32 before it meets the state. With autocast off (or
              fp64 inputs) it is plain, bit for bit.
    fla       flash-linear-attention's Triton kernel, q, k, v in fp16.   (CUDA only)
    fla-fp32  the same kernel with q, k, v in fp32.                        (CUDA only)

The choice is a module-level switch (set_kda_impl), not a ModelConfig or TrainConfig field: those are saved in
checkpoints and compared on resume, and this is not part of the model.

What the library source says (flash-linear-attention 0.6.2, fla/ops/kda/chunk.py and chunk_fwd.py):
  * q, k: [B, T, H, K], v: [B, T, H, V], g: [B, T, H, K] log decay (use_gate_in_kernel=False), beta: [B, T, H]
    already in (0, 1) (use_beta_sigmoid_in_kernel=False). Returns o: [B, T, H, V] in q's dtype.
  * scale is only replaced by K ** -0.5 when it is None, so 1.0 is kept. chunk_size must be 32 or 64.
  * Aqk and Akk (the score matrix and the inverse of the triangular system) are stored in k's dtype, so with
    fp16 inputs the library keeps them in fp16, unlike "split", which keeps the triangular system in fp32.
  * The fused fast paths need an Ampere or newer GPU (IS_TF32_SUPPORTED) and chunk size 64: on a T4 the
    library takes its unfused path.
"""

import torch
from torch.autograd.function import once_differentiable

from .gated_delta_rule import _scan_chunks, _unit_lower_inverse
from .kda_ops import _level_factors, chunk_kda

IMPLS = ("plain", "split", "fla", "fla-fp32")
_state = {"impl": "plain"}


# ----------------------------------------------------------------------------------------
# The switch
# ----------------------------------------------------------------------------------------


def set_kda_impl(name: str) -> None:
    """Choose the KDA path for every KDA layer from now on. "fla" paths are checked at once (CUDA, library)."""
    if name not in IMPLS:
        raise ValueError(f"kda impl must be one of {IMPLS}, got {name!r}")
    if name.startswith("fla"):
        _require_fla(None)
    _state["impl"] = name


def get_kda_impl() -> str:
    return _state["impl"]


def split_dtype(device_type: str) -> torch.dtype | None:
    """The dtype of split's P matmuls: the autocast dtype if "split" is chosen and autocast is on, else None.
    Read this before the layer switches autocast off."""
    if _state["impl"] == "split" and torch.is_autocast_enabled(device_type):
        return torch.get_autocast_dtype(device_type)
    return None


def run_kda_impl(impl: str, q, k, v, g, beta, scale, chunk_size, lowp=None):
    """The non-plain paths. Inputs as the model has them: q, k, g (B, H, T, Dk), v (B, H, T, Dv), beta (B, H, T).
    Returns o (B, H, T, Dv) in the dtype of q (fp32 or fp64)."""
    if impl == "split":
        return chunk_kda_split(q, k, v, g, beta, scale=scale, chunk_size=chunk_size, lowp=lowp)[0]
    if impl in ("fla", "fla-fp32"):
        return chunk_kda_fla(q, k, v, g, beta, scale, chunk_size, torch.float16 if impl == "fla" else torch.float32)
    raise ValueError(f"unknown kda impl {impl!r}")


# ----------------------------------------------------------------------------------------
# fla: the library kernel
# ----------------------------------------------------------------------------------------


def _require_fla(device: torch.device | None):
    """Returns the library's chunk_kda, or raises a RuntimeError that says what to do."""
    if device is not None and device.type != "cuda":
        raise RuntimeError(f"kda impl 'fla' needs a CUDA GPU (the library kernels are Triton), but the tensors are on {device}; "
                           "use 'plain' or 'split'")
    if not torch.cuda.is_available():
        raise RuntimeError("kda impl 'fla' needs a CUDA GPU (the library kernels are Triton) and none is available; "
                           "use 'plain' or 'split'")
    try:
        from fla.ops.kda import chunk_kda as library_chunk_kda  # imported only when chosen
    except ImportError as error:
        raise RuntimeError("kda impl 'fla' needs flash-linear-attention (pip install flash-linear-attention, "
                           f"with triton installed); importing it failed: {error}") from error
    return library_chunk_kda


def chunk_kda_fla(q, k, v, g, beta, scale, chunk_size, dtype):
    """flash-linear-attention's chunk_kda on the model's tensors. q, k, v go to `dtype`; g and beta stay fp32."""
    library_chunk_kda = _require_fla(q.device)
    if chunk_size not in (32, 64):
        raise ValueError(f"kda impl 'fla' supports chunk sizes 32 and 64, got {chunk_size}")

    def heads_last(x):  # (B, H, T, ...) -> (B, T, H, ...)
        return x.transpose(1, 2).contiguous()

    o, _ = library_chunk_kda(
        q=heads_last(q).to(dtype), k=heads_last(k).to(dtype), v=heads_last(v).to(dtype),
        g=heads_last(g).float(), beta=heads_last(beta).float(), scale=scale, chunk_size=chunk_size)
    return o.transpose(1, 2).to(q.dtype)


# ----------------------------------------------------------------------------------------
# split: _DecayedGrams with P's matmuls in a lower precision
# ----------------------------------------------------------------------------------------


def _mm(a, b, lowp):
    """a @ b, in lowp when given (inputs cast down, result cast back up)."""
    if lowp is None:
        return a @ b
    return (a.to(lowp) @ b.to(lowp)).to(a.dtype)


def _decayed_grams_split_dc(q, k, c, lowp):
    """kda_ops._decayed_grams_dc, with P's block matmuls in lowp. M stays in the input dtype."""
    C = k.shape[-2]
    assert C & (C - 1) == 0, "chunk size must be a power of two"
    M = k.new_zeros(*k.shape[:-2], C, 1, 1)
    P = (q * k).sum(-1)[..., None, None]
    s = 2
    while s <= C:
        h, nb = s // 2, C // s
        kb, e_hi, e_lo = _level_factors(k, c, s)
        qb = q.unflatten(-2, (nb, s))
        Rt = (kb[..., :h, :] * e_lo).transpose(-1, -2)
        M_blk = (kb[..., h:, :] * e_hi) @ Rt                      # M: fp32
        P_blk = _mm(qb[..., h:, :] * e_hi, Rt, lowp)              # P: lowp

        def assemble(prev, blk):
            top = torch.cat([prev[..., 0::2, :, :], torch.zeros_like(blk)], dim=-1)
            bot = torch.cat([blk, prev[..., 1::2, :, :]], dim=-1)
            return torch.cat([top, bot], dim=-2)

        M, P = assemble(M, M_blk), assemble(P, P_blk)
        s *= 2
    return M.squeeze(-3), P.squeeze(-3)


class _DecayedGramsSplit(torch.autograd.Function):
    """kda_ops._DecayedGrams with P's matmuls (forward and backward) in lowp. With lowp=None the operations are
    the same ones, in the same order: identical results."""

    @staticmethod
    def forward(ctx, q, k, c, lowp):
        ctx.save_for_backward(q, k, c)
        ctx.lowp = lowp
        with torch.no_grad():
            return _decayed_grams_split_dc(q, k, c, lowp)

    @staticmethod
    @once_differentiable
    def backward(ctx, gM, gP):
        q, k, c = ctx.saved_tensors
        lowp = ctx.lowp
        C = k.shape[-2]

        cur_M, cur_P = gM[..., None, :, :], gP[..., None, :, :]
        gq, gk, gc = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(c)
        s = C
        while s >= 2:
            h, nb = s // 2, C // s
            kb, e_hi, e_lo = _level_factors(k, c, s)
            qb = q.unflatten(-2, (nb, s))

            gM_blk, gP_blk = cur_M[..., h:, :h], cur_P[..., h:, :h]
            Lk, Lq = kb[..., h:, :] * e_hi, qb[..., h:, :] * e_hi
            R = kb[..., :h, :] * e_lo

            dLk, dLq = gM_blk @ R, _mm(gP_blk, R, lowp)
            dR = gM_blk.transpose(-1, -2) @ Lk + _mm(gP_blk.transpose(-1, -2), Lq, lowp)
            t_hi = dLk * Lk + dLq * Lq
            t_lo = dR * R
            gkv, gqv, gcv = (x.unflatten(-2, (nb, s)) for x in (gk, gq, gc))
            gkv[..., :h, :] += dR * e_lo
            gkv[..., h:, :] += dLk * e_hi
            gqv[..., h:, :] += dLq * e_hi
            gcv[..., :h, :] -= t_lo
            gcv[..., h:, :] += t_hi

            cur_M = torch.stack([cur_M[..., :h, :h], cur_M[..., h:, h:]], dim=-3).flatten(-4, -3)
            cur_P = torch.stack([cur_P[..., :h, :h], cur_P[..., h:, h:]], dim=-3).flatten(-4, -3)
            s = h

        dP = cur_P[..., 0]
        gq += dP * k
        gk += dP * q
        return gq, gk, gc, None


def decayed_grams_split(q, k, c, lowp=None):
    return _DecayedGramsSplit.apply(q, k, c, lowp)


def _chunk_kda_split_body(q, k, v, g, beta, scale, initial_state, chunk_size, inverse, lowp):
    """kda_ops.chunk_kda with the "lean" Gram and P built in lowp; the rest is the same code."""
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    C = chunk_size
    dtype = torch.promote_types(q.dtype, torch.float32)
    in_dtype = v.dtype
    q, k, v, g, beta = (x.to(dtype) for x in (q, k, v, g, beta))
    if scale is None:
        scale = Dk ** -0.5

    pad = (-T) % C
    if pad:
        q, k, v, g = (torch.nn.functional.pad(x, (0, 0, 0, pad)) for x in (q, k, v, g))
        beta = torch.nn.functional.pad(beta, (0, pad))
    n = (T + pad) // C

    q, k, v, g = (x.reshape(B, H, n, C, -1) for x in (q, k, v, g))
    beta = beta.reshape(B, H, n, C)

    c = g.cumsum(-2)                                              # fp32: the log-decay cumsum
    M, P = decayed_grams_split(q, k, c, lowp)                     # M fp32, P from lowp matmuls, returned in fp32
    L = torch.eye(C, device=q.device, dtype=dtype) + beta[..., :, None] * M
    Tinv = _unit_lower_inverse(L, inverse)                        # fp32: the triangular system

    e_c = c.exp()
    U_pre = Tinv @ (beta[..., None] * v)
    W = Tinv @ (beta[..., None] * e_c * k)
    q_dec = q * e_c
    k_dec = k * (c[..., -1:, :] - c).exp()
    chunk_decay = c[..., -1, :].exp()

    S = q.new_zeros(B, H, Dk, Dv) if initial_state is None else initial_state.to(dtype)
    O, S = _scan_chunks(U_pre, W, q_dec, P, k_dec, chunk_decay, S)   # fp32: the carried state

    o = O.reshape(B, H, n * C, Dv)[:, :, :T] * scale
    return o.to(in_dtype), S


def chunk_kda_split(q, k, v, g, beta, scale=None, initial_state=None, chunk_size=64, inverse="doubling", lowp=None):
    """kda_ops.chunk_kda with P's matmuls in `lowp` (e.g. torch.float16). Returns (o, final_state).

    lowp=None, or a dtype no narrower than the compute dtype (fp64 inputs, gradcheck), calls chunk_kda itself:
    the results are plain's, bit for bit."""
    dtype = torch.promote_types(q.dtype, torch.float32)
    if lowp is not None and torch.finfo(lowp).bits >= torch.finfo(dtype).bits:
        lowp = None
    if lowp is None:
        return chunk_kda(q, k, v, g, beta, scale=scale, initial_state=initial_state, chunk_size=chunk_size, inverse=inverse)
    return _chunk_kda_split_body(q, k, v, g, beta, scale, initial_state, chunk_size, inverse, lowp)
