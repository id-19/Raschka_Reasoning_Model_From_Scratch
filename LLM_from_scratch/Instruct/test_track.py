"""Tests for track_inside.py (the lean "look inside" tracker) on the tiny --quick model, CPU only (AI-written).

  uv run python LLM_from_scratch/Instruct/test_track.py
"""
import contextlib
import io
import json
import random
import sys
import tempfile
import traceback
from pathlib import Path

import torch

INSTRUCT = Path(__file__).resolve().parent
sys.path.insert(0, str(INSTRUCT))
for folder in ("GPT2", "Pretrain"):
    sys.path.insert(0, str(INSTRUCT.parent / folder))

import train_instruct  # type: ignore  # noqa: E402
from instruct_setup import load_model, make_loaders  # type: ignore  # noqa: E402
from track_inside import SETS, make_tracker  # type: ignore  # noqa: E402

torch.set_num_threads(2)
CPU = torch.device("cpu")
L, H, D = 2, 4, 16  # the --quick model: 2 layers, 4 heads of 16
GRAD_KEYS = [f"grad_ratio_{m}{s}" for m in ("Wq", "Wk", "Wv") for s in ("", "_mean", "_var")] + \
            [f"grad_ratio_ffn_{m}{s}" for m in ("up", "down") for s in ("", "_row_mean", "_row_var")]


def quick_run(out_dir, track, micro_batch=None, eval_every=4):
    """The quick setup, seeded as the script does it. Returns history and model."""
    torch.manual_seed(123)
    train_loader, val_loader, _ = make_loaders(True)
    model, device = load_model(True)
    tracker = make_tracker(True, out_dir, device, strict=True) if track else None
    with contextlib.redirect_stdout(io.StringIO()):
        hist = train_instruct.train(model, train_loader, val_loader, device, epochs=1, lr=1e-3, eval_every=eval_every,
                                    out_dir=out_dir, on_record=tracker, micro_batch=micro_batch)
    return hist, model


def fresh(out_dir):
    model, _ = load_model(True)
    return model, make_tracker(True, out_dir, CPU, strict=True)


def with_grads(model, seed=0):
    """Give every parameter a known random gradient (stands in for a training step's)."""
    g = torch.Generator().manual_seed(seed)
    for p in model.parameters():
        p.grad = torch.randn(p.shape, generator=g)


def check_identical_training(tmp):
    bad, n = [], 0
    for mb in (None, 2):
        plain, m1 = quick_run(Path(tmp) / f"plain{mb}", False, mb)
        tracked, m2 = quick_run(Path(tmp) / f"tracked{mb}", True, mb)
        s1, s2 = m1.state_dict(), m2.state_dict()
        n = len(plain)
        if plain != tracked:
            bad.append(f"micro_batch={mb}: history differs")
        if not all(torch.equal(s1[k], s2[k]) for k in s1):
            bad.append(f"micro_batch={mb}: weights differ")
    return not bad and n >= 3, "expected identical history and weights with and without the tracker, with and without --micro-batch 2; " + \
        ("; ".join(bad) or f"identical ({n} records each)")


def check_records(tmp):
    out = Path(tmp) / "trackedNone"  # written by T1
    hist = [json.loads(x) for x in (out / "history.jsonl").read_text().splitlines()]
    inside, bad = out / "inside", []
    files = sorted(p.name for p in inside.glob("record_*.pt"))
    if files != [f"record_{r['step']:04d}.pt" for r in hist]:
        bad.append(f"files {files} vs steps {[r['step'] for r in hist]}")
    shapes = {"step": (), "seconds": ()}
    for k in GRAD_KEYS:
        shapes[k] = (L,) if not k.endswith(("Wq", "Wk", "Wv")) else (L, H)
    for s in SETS:
        for k in ("norm_pos0", "norm_rest_mean", "norm_rest_var"):
            shapes[f"{s}_{k}"] = (8, L)
        shapes[f"{s}_share_first4"] = (8, L, H, 4)
        shapes[f"{s}_seq_len"] = (8,)
    for f in inside.glob("record_*.pt"):
        rec = torch.load(f)
        shapes_f = dict(shapes)
        for s in SETS:
            shapes_f[f"{s}_attn_tok0"] = (8, L, H, int(rec[f"{s}_seq_len"].max()))
        if set(rec) != set(shapes_f):
            bad.append(f"{f.name} keys differ: {sorted(set(rec) ^ set(shapes_f))[:4]}")
            continue
        for k, shape in shapes_f.items():
            if tuple(rec[k].shape) != shape:
                bad.append(f"{f.name} {k} shape {tuple(rec[k].shape)}, expected {shape}")
        for s in SETS:
            sh, t0 = rec[f"{s}_share_first4"], rec[f"{s}_attn_tok0"]
            if not ((sh >= 0).all() and (sh <= 1).all()):
                bad.append(f"{f.name} {s} share outside [0, 1]")
            if not ((t0[~t0.isnan()] >= 0).all() and (t0[~t0.isnan()] <= 1).all()):
                bad.append(f"{f.name} {s} tok0 outside [0, 1]")
            lens = rec[f"{s}_seq_len"]
            for p, T in enumerate(lens.tolist()):  # NaN exactly past the length; query 0 attends only to itself
                if T < t0.shape[-1] and not t0[p, :, :, T:].isnan().all() or t0[p, :, :, :T].isnan().any():
                    bad.append(f"{f.name} {s} tok0 NaN padding wrong")
                    break
            if not torch.allclose(t0[:, :, :, 0].nan_to_num(1), torch.ones(8, L, H)):
                bad.append(f"{f.name} {s}: query 0 must give key 0 weight 1")
            if not (rec[f"{s}_norm_rest_var"] >= 0).all():
                bad.append(f"{f.name} {s} negative variance")
    # attention rows summing to 1 is asserted inside every capture; check it here as well, directly
    model, tracker = fresh(Path(tmp) / "t2")
    model.eval()
    with torch.no_grad():
        att, norms = tracker.forward_capture(model, torch.randint(0, 50257, (30,), generator=torch.Generator().manual_seed(1)))
    if not torch.allclose(att.sum(-1), torch.ones(L, H, 30), atol=1e-5) or tuple(norms.shape) != (L, 30):
        bad.append("attention rows do not sum to 1 or norms have the wrong shape")
    lines = [json.loads(x) for x in (inside / "summary.jsonl").read_text().splitlines()]
    if [r["step"] for r in lines] != [r["step"] for r in hist]:
        bad.append("summary.jsonl lines don't match the records")
    return not bad, "expected one file and one summary line per history step, documented keys and shapes, shares in [0,1], rows summing to 1; " + \
        (", ".join(bad[:4]) or f"got {len(files)} files with {len(shapes) + len(SETS)} keys each, {len(lines)} lines")


def check_no_side_effects(tmp):
    bad = []
    for start in (True, False):
        model, tracker = fresh(Path(tmp) / f"t3_{start}")
        x = torch.randint(0, 50257, (2, 20), generator=torch.Generator().manual_seed(0))
        model.eval()
        before_out = model(x).detach().clone()
        before_w = {k: v.clone() for k, v in model.state_dict().items()}
        for grads in (True, False):
            model.zero_grad(set_to_none=True)
            if grads:
                with_grads(model)
                model.pos_emb.weight.grad = None  # a None among the others must stay None
            before_g = [None if p.grad is None else p.grad.clone() for p in model.parameters()]
            model.train(start)
            torch.manual_seed(5)
            random.seed(5)
            rng_t, rng_p = torch.get_rng_state(), random.getstate()
            tracker(model, 3)
            tag = f"[training={start}, grads={grads}]"
            after_g = [p.grad for p in model.parameters()]
            if any((a is None) != (b is None) or (a is not None and not torch.equal(a, b)) for a, b in zip(after_g, before_g)):
                bad.append(f"{tag} .grad changed")
            if model.training != start or any(m.training != start for m in model.modules()):
                bad.append(f"{tag} mode not restored")
            if not (torch.equal(torch.get_rng_state(), rng_t) and random.getstate() == rng_p):
                bad.append(f"{tag} used a global RNG")
            if any(not torch.equal(before_w[k], v) for k, v in model.state_dict().items()):
                bad.append(f"{tag} weights changed")
            if any(m._forward_hooks for m in model.modules()):
                bad.append(f"{tag} hook left")
        model.eval()
        if not torch.equal(model(x), before_out):
            bad.append(f"[training={start}] outputs differ")
    # hooks are removed even if a forward raises
    model, tracker = fresh(Path(tmp) / "t3_raise")
    model.eval()
    try:
        tracker.forward_capture(model, torch.zeros(10_000, dtype=torch.long))  # longer than the context: fails
    except Exception:  # noqa: BLE001
        pass
    if any(m._forward_hooks for m in model.modules()):
        bad.append("hook left after an exception")
    return not bad, "expected outputs, weights, modes, RNGs and every .grad (None stays None) unchanged after a call, hooks removed; " + ("; ".join(bad) or "all unchanged (both start modes, with and without gradients)")


def check_grad_ratio(tmp):
    model, tracker = fresh(Path(tmp) / "t4")
    with_grads(model, seed=7)
    rec = tracker(model, 5)
    blk = model.blocks[1]
    bad = []
    g, w = blk.attn.W_q.weight.grad, blk.attn.W_q.weight.detach()
    h = 2
    hand = g[h * D:(h + 1) * D].pow(2).sum().sqrt() / w[h * D:(h + 1) * D].pow(2).sum().sqrt()
    if abs(rec["grad_ratio_Wq"][1, h].item() - hand.item()) > 1e-6 * hand.item():
        bad.append(f"Wq head: {rec['grad_ratio_Wq'][1, h].item()} vs hand {hand.item()}")
    ratios = rec["grad_ratio_Wq"][1]
    if abs(rec["grad_ratio_Wq_mean"][1].item() - ratios.mean().item()) > 1e-7 or abs(rec["grad_ratio_Wq_var"][1].item() - ratios.var(unbiased=False).item()) > 1e-9:
        bad.append("Wq mean/var over heads")
    for key, lin in (("up", blk.FFN.scale_up), ("down", blk.FFN.scale_down)):
        g, w = lin.weight.grad, lin.weight.detach()
        whole = (g ** 2).sum().sqrt() / (w ** 2).sum().sqrt()
        rows = [(g[i] ** 2).sum().sqrt() / (w[i] ** 2).sum().sqrt() for i in range(w.shape[0])]
        rows = torch.stack(rows)
        got = rec[f"grad_ratio_ffn_{key}"][1].item()
        if abs(got - whole.item()) > 1e-6 * whole.item():
            bad.append(f"ffn_{key} whole: {got} vs {whole.item()}")
        if abs(rec[f"grad_ratio_ffn_{key}_row_mean"][1].item() - rows.mean().item()) > 1e-6 * rows.mean().item() \
                or abs(rec[f"grad_ratio_ffn_{key}_row_var"][1].item() - rows.var(unbiased=False).item()) > 1e-6 * rows.var(unbiased=False).item():
            bad.append(f"ffn_{key} row mean/var")
    return not bad, f"expected the head-2 W_q ratio (rows {2 * D}..{3 * D - 1}) and both FFN ratios to equal a hand computation from p.grad and p.weight; " + \
        ("; ".join(bad) or f"match (Wq layer 1 head 2: {hand.item():.4f})")


def check_old_files(tmp):
    model, tracker = fresh(Path(tmp) / "t5")
    inside = tracker.out_dir
    inside.mkdir(parents=True)
    for name in ("record_0099.pt", "last_weights.pt", "start_weights.pt"):
        (inside / name).write_bytes(b"old")
    (inside / "summary.jsonl").write_text('{"step": 99}\n')
    with_grads(model)  # stale gradients at step 0 must still give NaN
    rec = tracker(model, 0)
    names = sorted(p.name for p in inside.iterdir())
    lines = (inside / "summary.jsonl").read_text().splitlines()
    ok0 = names == ["record_0000.pt", "summary.jsonl"] and len(lines) == 1 and json.loads(lines[0])["step"] == 0
    nan0 = all(rec[k].isnan().all() for k in GRAD_KEYS)
    rec3 = tracker(model, 3)
    ok1 = sorted(p.name for p in inside.iterdir()) == ["record_0000.pt", "record_0003.pt", "summary.jsonl"] and not any(rec3[k].isnan().any() for k in GRAD_KEYS)
    model2, tracker2 = fresh(Path(tmp) / "t5b")
    rec_none = tracker2(model2, 2)  # no gradient at all (None): NaN as well
    nan_none = all(rec_none[k].isnan().all() for k in GRAD_KEYS)
    return ok0 and nan0 and ok1 and nan_none, f"expected old files (incl. last/start_weights.pt) gone at step 0, step 0 gradient keys NaN, later steps appended with real values; got files {names}, nan at 0: {nan0}, later ok: {ok1}, NaN with no .grad: {nan_none}"


CHECKS = [
    ("T1 tracked and untracked training are identical (also with --micro-batch 2)", check_identical_training),
    ("T2 one record file and summary line per step, keys, shapes, shares", check_records),
    ("T3 no .grad, mode, RNG, weight, output or hook change", check_no_side_effects),
    ("T4 gradient ratios equal a hand computation", check_grad_ratio),
    ("T5 old inside/ files removed at step 0, step 0 gradient keys NaN", check_old_files),
]


def main():
    tmp = tempfile.mkdtemp(prefix="track_test_")
    passed = failed = 0
    for name, fn in CHECKS:
        try:
            ok, detail = fn(tmp)
        except Exception as e:  # noqa: BLE001
            ok, detail = False, f"exception {type(e).__name__}: {str(e).splitlines()[0][:150] if str(e) else ''}"
            tb = traceback.extract_tb(e.__traceback__)[-1]
            detail += f" (at {Path(tb.filename).name}:{tb.lineno})"
        passed += ok
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
