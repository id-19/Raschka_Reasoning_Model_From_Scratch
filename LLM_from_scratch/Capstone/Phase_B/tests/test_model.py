"""Checks for model.py. Run: uv run --no-sync python -m tests.test_model"""

import math

import torch
import torch.nn.functional as F

import model as model_module
from kda_kernels import recurrent_kda
from model import GQA, HYBRID, KDA, VANILLA, ModelConfig, ModelConstructor, OutputGate, RMSNorm, rope

torch.manual_seed(0)

SMALL = dict(vocab_size=50, context_length=40, num_blocks=4, embed_dim=32, qkv_dim=32, n_heads=4, n_heads_kv=2, d_ff=48, kda_chunk=8)
SMALL_HYBRID = ModelConfig(layout="KKKG", **SMALL)
SMALL_VANILLA = ModelConfig(layout="G", **SMALL)
HAS_MPS = torch.backends.mps.is_available()


def randomise(module, std=0.3):
    """Larger weights than the training init, so a check is not comparing near-zero numbers."""
    with torch.no_grad():
        for name, p in module.named_parameters():
            if name != "a_bias" and not name.endswith("scale"):
                p.copy_(torch.randn_like(p) * std)


def output_shape_for_both_configs():
    for config in (HYBRID, VANILLA):
        m = ModelConstructor(config).eval()
        with torch.no_grad():
            assert m(torch.randint(0, config.vocab_size, (2, 40))).shape == (2, 40, config.vocab_size)


def block_order_follows_the_layout():
    kinds = lambda c: "".join(b.kind for b in ModelConstructor(c).blocks)
    assert kinds(HYBRID) == "KKKGKKKG"
    assert kinds(VANILLA) == "G" * 8
    assert kinds(ModelConfig(layout="KG", **{**SMALL, "num_blocks": 6})) == "KGKGKG"
    m = ModelConstructor(SMALL_HYBRID)
    assert [type(b.attn) for b in m.blocks] == [KDA, KDA, KDA, GQA]


def bad_configs_raise():
    bad = [
        dict(layout=""), dict(layout="KX"), dict(layout="kg"), dict(num_blocks=6), dict(qkv_dim=30),
        dict(n_heads=3, qkv_dim=30), dict(n_heads_kv=3), dict(qkv_dim=12, n_heads=4),
        dict(kda_chunk=0), dict(kda_chunk=1), dict(kda_chunk=24),
    ]
    for kw in bad:
        try:
            ModelConfig(**kw)
        except ValueError:
            continue
        raise AssertionError(f"{kw} was accepted")
    ModelConfig(kda_chunk=2)
    m = ModelConstructor(SMALL_HYBRID)
    try:
        m(torch.zeros(1, SMALL_HYBRID.context_length + 1, dtype=torch.long))
    except ValueError:
        return
    raise AssertionError("a too-long input was accepted")


def later_tokens_never_change_earlier_logits():
    for config in (SMALL_HYBRID, SMALL_VANILLA):
        m = ModelConstructor(config).eval()
        randomise(m)
        a = torch.randint(0, 50, (2, 30))
        b = a.clone()
        b[:, 17:] = torch.randint(0, 50, (2, 13))
        with torch.no_grad():
            la, lb = m(a), m(b)
        assert torch.allclose(la[:, :17], lb[:, :17], atol=1e-5), config.layout
        assert not torch.allclose(la[:, 17:], lb[:, 17:], atol=1e-3)


def kda_matches_the_token_by_token_kernel():
    original = model_module.chunk_kda
    try:
        for T in (16, 32, 21, 7, 1):
            layer = KDA(SMALL_HYBRID)
            randomise(layer)
            x = torch.randn(2, T, 32)
            grads = []
            for kernel in (original, lambda q, k, v, g, beta, scale, chunk_size: recurrent_kda(q, k, v, g, beta, scale=scale)):
                model_module.chunk_kda = kernel
                layer.zero_grad()
                xi = x.clone().requires_grad_()
                out = layer(xi)
                (out * torch.linspace(-1, 1, out.numel()).view_as(out)).sum().backward()
                grads.append((out.detach(), xi.grad, [p.grad.clone() for p in layer.parameters()]))
            (o1, gx1, gp1), (o2, gx2, gp2) = grads
            assert torch.allclose(o1, o2, atol=1e-4, rtol=1e-4), f"T={T} output {(o1 - o2).abs().max()}"
            assert torch.allclose(gx1, gx2, atol=1e-3, rtol=1e-3), f"T={T} input grad"
            for a, b in zip(gp1, gp2):
                assert torch.allclose(a, b, atol=1e-3, rtol=1e-3), f"T={T} parameter grad {(a - b).abs().max()}"
    finally:
        model_module.chunk_kda = original


def reference_rope(x, base=10000.0):
    """Written out pair by pair: position p turns the pair (i, i + D/2) by p * base^(-2i/D)."""
    B, H, T, D = x.shape
    out = torch.empty_like(x)
    for p in range(T):
        for i in range(D // 2):
            angle = p * base ** (-2 * i / D)
            c, s = math.cos(angle), math.sin(angle)
            out[:, :, p, i] = x[:, :, p, i] * c - x[:, :, p, i + D // 2] * s
            out[:, :, p, i + D // 2] = x[:, :, p, i] * s + x[:, :, p, i + D // 2] * c
    return out


def gqa_matches_a_masked_softmax():
    config = SMALL_VANILLA
    layer = GQA(config)
    randomise(layer)
    B, T, H, Hkv, D = 2, 11, config.n_heads, config.n_heads_kv, 8
    x = torch.randn(B, T, 32)
    q = layer.W_q(x).view(B, T, H, D).transpose(1, 2)
    k = layer.W_k(x).view(B, T, Hkv, D).transpose(1, 2)
    v = layer.W_v(x).view(B, T, Hkv, D).transpose(1, 2)
    q, k = reference_rope(q), reference_rope(k)
    out = torch.zeros(B, H, T, D)
    for h in range(H):
        kv = h // (H // Hkv)  # heads 0, 1 read kv head 0; heads 2, 3 read kv head 1
        scores = q[:, h] @ k[:, kv].transpose(-1, -2) / math.sqrt(D)
        scores = scores.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
        out[:, h] = torch.softmax(scores, -1) @ v[:, kv]
    gate = torch.sigmoid(layer.gate.low(layer.gate.high(x)))
    expected = layer.W_o(out.transpose(1, 2).reshape(B, T, 32) * gate)
    assert torch.allclose(layer(x), expected, atol=1e-5), (layer(x) - expected).abs().max()
    assert torch.allclose(rope(q * 0 + 1), reference_rope(torch.ones_like(q)), atol=1e-5)


def rope_depends_only_on_relative_position():
    vec = torch.randn(1, 1, 1, 16)
    x = vec.expand(1, 1, 20, 16).contiguous()
    r = rope(x)
    scores = r[0, 0] @ r[0, 0].T  # same vector everywhere, so only the gap can matter
    for gap in (0, 1, 5):
        diag = torch.diagonal(scores, offset=-gap)
        assert torch.allclose(diag, diag[0].expand_as(diag), atol=1e-5), gap
    assert not torch.allclose(scores[5, 0], scores[1, 0], atol=1e-3)


def the_only_bias_is_a_bias_and_decays_start_spread_out():
    m = ModelConstructor(HYBRID)
    for name, p in m.named_parameters():
        assert "bias" not in name or name.endswith("a_bias"), name
    for module in m.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)):
            assert module.bias is None
    biases = [b.attn.a_bias for b in m.blocks if b.kind == "K"]
    assert len(biases) == 6 and all(len(b) == 256 for b in biases)
    decay = torch.sigmoid(torch.cat(biases).detach())
    assert 0.9 <= decay.min() and decay.max() <= 0.999, (decay.min(), decay.max())
    assert decay.min() < 0.93 and decay.max() > 0.997, "decays should reach both ends"
    gap = torch.log(1 - decay)  # log-uniform means this is uniform: every fifth of the range is used
    counts = torch.histc(gap, bins=5, min=math.log(0.001), max=math.log(0.1))
    assert counts.min() > 0.1 * len(gap) / 5 * 2, counts


def tied_weights_share_memory():
    m = ModelConstructor(SMALL_HYBRID)
    assert m.out_head.weight.data_ptr() == m.tok_emb.weight.data_ptr()
    untied = ModelConstructor(ModelConfig(tie_weights=False, **SMALL))
    assert untied.out_head.weight.data_ptr() != untied.tok_emb.weight.data_ptr()
    assert untied.num_params() == ModelConstructor(ModelConfig(**SMALL)).num_params() + 50 * 32


def parameter_counts_match_and_are_small():
    hybrid, vanilla = ModelConstructor(HYBRID).num_params(), ModelConstructor(VANILLA).num_params()
    print(f"      hybrid {hybrid:,}  vanilla {vanilla:,}  difference {(vanilla - hybrid) / hybrid:+.3%}")
    assert abs(vanilla - hybrid) / hybrid < 0.01
    assert 5_000_000 < hybrid < 10_000_000 and 5_000_000 < vanilla < 10_000_000


def loss_at_init_is_close_to_ln_vocab():
    for config in (HYBRID, VANILLA):
        m = ModelConstructor(config).eval()
        ids = torch.randint(0, config.vocab_size, (2, 65))
        with torch.no_grad():
            logits = m(ids[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, config.vocab_size), ids[:, 1:].reshape(-1)).item()
        assert abs(loss - math.log(config.vocab_size)) < 0.3, loss


def every_parameter_gets_a_finite_nonzero_gradient():
    for config in (SMALL_HYBRID, SMALL_VANILLA, HYBRID):
        m = ModelConstructor(config)
        ids = torch.randint(0, config.vocab_size, (2, 33))
        F.cross_entropy(m(ids[:, :-1]).reshape(-1, config.vocab_size), ids[:, 1:].reshape(-1)).backward()
        for name, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            assert p.grad.abs().max() > 0, f"{config.layout} {name} has a zero gradient"


def rmsnorm_in_fp16_survives_a_large_value():
    x = torch.randn(3, 64)
    x[:, 5] = 2500.0
    norm = RMSNorm(64)
    with torch.no_grad():
        norm.scale.copy_(torch.rand(64) + 0.5)
    expected = norm(x)
    got = norm(x.half())
    assert got.dtype == torch.float16 and torch.isfinite(got).all()
    assert torch.allclose(got.float(), expected, atol=2e-3, rtol=2e-3), (got.float() - expected).abs().max()
    assert (got[:, 5] != 0).all()


def residual_projections_are_scaled_down():
    m = ModelConstructor(HYBRID)
    ratio = 1 / math.sqrt(16)
    for b in m.blocks:
        for w in (b.attn.W_o.weight, b.ffn.W_down.weight):
            assert abs(w.std().item() / 0.02 - ratio) < 0.05 * ratio
        assert abs(b.ffn.W_up.weight.std().item() / 0.02 - 1) < 0.05


def cpu_and_mps_logits_agree():
    for config in (SMALL_HYBRID, SMALL_VANILLA):
        m = ModelConstructor(config).eval()
        randomise(m)
        ids = torch.randint(0, 50, (2, 29))
        with torch.no_grad():
            cpu = m(ids)
            mps = m.to("mps")(ids.to("mps")).cpu()
        assert torch.allclose(cpu, mps, atol=2e-3, rtol=2e-3), (cpu - mps).abs().max()


def fp16_autocast_on_mps_is_finite_and_close_to_fp32():
    for config in (SMALL_HYBRID, SMALL_VANILLA):
        m = ModelConstructor(config).to("mps")
        randomise(m, 0.1)
        ids = torch.randint(0, 50, (2, 33), device="mps")
        results = []
        for amp in (False, True):
            m.zero_grad()
            with torch.autocast("mps", dtype=torch.float16, enabled=amp):
                logits = m(ids[:, :-1])
            loss = F.cross_entropy(logits.float().reshape(-1, 50), ids[:, 1:].reshape(-1))
            loss.backward()
            results.append((logits.float().cpu(), {n: p.grad.cpu().clone() for n, p in m.named_parameters()}))
        (l32, g32), (l16, g16) = results
        assert torch.isfinite(l16).all()
        assert (l32 - l16).abs().max() < 0.05 * max(1.0, l32.abs().max().item()), (l32 - l16).abs().max()
        for name in g32:
            assert torch.isfinite(g16[name]).all(), name
            cos = F.cosine_similarity(g32[name].flatten(), g16[name].flatten(), dim=0)
            assert cos > 0.95, f"{config.layout} {name} cosine {cos:.3f}"


CHECKS = [
    output_shape_for_both_configs,
    block_order_follows_the_layout,
    bad_configs_raise,
    later_tokens_never_change_earlier_logits,
    kda_matches_the_token_by_token_kernel,
    gqa_matches_a_masked_softmax,
    rope_depends_only_on_relative_position,
    the_only_bias_is_a_bias_and_decays_start_spread_out,
    tied_weights_share_memory,
    parameter_counts_match_and_are_small,
    loss_at_init_is_close_to_ln_vocab,
    every_parameter_gets_a_finite_nonzero_gradient,
    rmsnorm_in_fp16_survives_a_large_value,
    residual_projections_are_scaled_down,
]
if HAS_MPS:
    CHECKS += [cpu_and_mps_logits_agree, fp16_autocast_on_mps_is_finite_and_close_to_fp32]
else:
    print("note: MPS not available, skipping the two MPS checks")

if __name__ == "__main__":
    passed = 0
    for check in CHECKS:
        try:
            check()
        except Exception as e:
            print(f"FAIL  {check.__name__}: {type(e).__name__} {e}")
        else:
            passed += 1
            print(f"ok    {check.__name__}")
    print(f"{passed}/{len(CHECKS)} passed")
