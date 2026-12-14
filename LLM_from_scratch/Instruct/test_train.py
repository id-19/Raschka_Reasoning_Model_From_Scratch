"""Tests for train_instruct.py against training_spec.md, on a tiny model (AI-written).

  uv run python LLM_from_scratch/Instruct/test_train.py [path/to/another/train_instruct.py]
"""
import contextlib
import copy
import importlib.util
import inspect
import io
import json
import re
import sys
import tempfile
import traceback
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

INSTRUCT = Path(__file__).resolve().parent
sys.path.insert(0, str(INSTRUCT))
for folder in ("GPT2", "Pretrain"):
    sys.path.insert(0, str(INSTRUCT.parent / folder))

from gpt2_model import GPT_CONFIG_124M, Config, GPTModel  # type: ignore  # noqa: E402

V, T = 50257, 12
torch.set_num_threads(2)


# ---------- helpers ----------
def load_module(path):
    spec = importlib.util.spec_from_file_location("student_train_instruct", path)
    mod = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    return mod


def call(fn, **pool):
    """Call fn with only the keyword arguments its signature has."""
    params = inspect.signature(fn).parameters
    return fn(**{k: v for k, v in pool.items() if k in params})


def quiet_call(fn, **pool):
    with contextlib.redirect_stdout(io.StringIO()):
        return call(fn, **pool)


def run_train(mod, model, train_loader, val_loader, device, epochs=1, lr=1e-3, eval_every=1000):
    out_dir = Path(tempfile.mkdtemp(prefix="step1_out_"))
    return quiet_call(mod.train, model=model, train_loader=train_loader, val_loader=val_loader,
                      device=device, epochs=epochs, lr=lr, eval_every=eval_every,
                      out_dir=out_dir, sample_entries=())


def run_eval(mod, model, loader, device):
    return quiet_call(mod.evaluate, model=model, loader=loader, device=device)


def tiny(drop=0.0, seed=0):
    torch.manual_seed(seed)
    cfg = Config({**GPT_CONFIG_124M, "context_length": 64, "emb_dim": 32, "n_heads": 4,
                  "n_layers": 2, "drop_rate": drop})
    m = GPTModel(cfg)
    m.out_head.weight = m.tok_emb.weight
    return m


def make_batch(gen, n, counts, lo=0, hi=100):
    """n examples of length T; example i has counts[i] counted targets (rest -100)."""
    inputs = torch.randint(lo, hi, (n, T), generator=gen)
    targets = torch.randint(0, V, (n, T), generator=gen)
    for i in range(n):
        targets[i, : T - counts[i]] = -100
    return inputs, targets


def ref_loss(logits, targets):
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)


def ref_train(model, batches, lr=1e-3, steps=None):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    for inputs, targets in batches[:steps]:
        opt.zero_grad()
        ref_loss(model(inputs), targets).backward()
        opt.step()


def max_diff(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return max((sa[k].float().cpu() - sb[k].float().cpu()).abs().max().item() for k in sa)


def split(batch_list, size):
    """Re-batch a list of single-example batches into batches of `size`."""
    xs = torch.cat([b[0] for b in batch_list])
    ys = torch.cat([b[1] for b in batch_list])
    return [(xs[i:i + size], ys[i:i + size]) for i in range(0, len(xs), size)]


# ---------- checks ----------
def check_loss(mod):
    class Fake(nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(1)
            self.table = nn.Parameter(torch.randn(11, 11, generator=g) * 2)

        def forward(self, x):
            return self.table[x]

    g = torch.Generator().manual_seed(2)
    batches = []
    for n, counts in ((2, [1, 7]), (3, [8, 2, 3])):  # per-batch means differ from the global mean
        x = torch.randint(0, 11, (n, 8), generator=g)
        y = torch.randint(0, 11, (n, 8), generator=g)
        for i in range(n):
            y[i, : 8 - counts[i]] = -100
        batches.append((x, y))
    model = Fake().eval()
    with torch.no_grad():
        tot, cnt = 0.0, 0
        for x, y in batches:
            lp = F.log_softmax(model(x).double(), dim=-1)
            m = y != -100
            tot += -lp[m].gather(1, y[m].unsqueeze(1)).sum().item()
            cnt += int(m.sum())
    expected = tot / cnt
    got = run_eval(mod, model, batches, torch.device("cpu"))
    ok = isinstance(got, float) and abs(got - expected) < 1e-4
    return ok, f"expected {expected:.5f} (mean over {cnt} counted targets, no extra shift), got {got!r}"


def check_batch_size_invariance(mod):
    gen = torch.Generator().manual_seed(3)
    counts = [1, 12, 3, 9, 2, 11, 5, 7]
    singles = [make_batch(gen, 1, [c]) for c in counts]
    model = tiny(drop=0.0).eval()
    vals = {}
    for bs in (1, 3, 8):
        vals[bs] = run_eval(mod, model, split(singles, bs), torch.device("cpu"))
    spread = max(vals.values()) - min(vals.values())
    ok = spread < 1e-3
    return ok, f"expected equal loss at batch sizes 1/3/8 (spread < 1e-3), got " + \
        ", ".join(f"bs{b}={v:.5f}" for b, v in vals.items()) + f" (spread {spread:.5f})"


def check_one_update_per_batch(mod):
    gen = torch.Generator().manual_seed(4)
    batches = [make_batch(gen, 3, c) for c in ([2, 9, 5], [12, 1, 6], [4, 4, 10])]
    val = [make_batch(gen, 2, [3, 5], lo=1000, hi=1100)]
    base = tiny(drop=0.0)
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    run_train(mod, a, batches, val, torch.device("cpu"), epochs=1, lr=1e-3)
    ref_train(b, batches, lr=1e-3)
    d = max_diff(a, b)
    return d < 1e-5, f"expected weights = reference AdamW(wd 0.1) after 3 batches (max diff < 1e-5), max diff {d:.2e}"


def check_train_mode(mod):
    problems = []
    for start_mode in ("train", "eval"):
        gen = torch.Generator().manual_seed(5)
        train_b = [make_batch(gen, 2, [3, 6]) for _ in range(4)]
        val_b = [make_batch(gen, 2, [5, 5], lo=1000, hi=1100) for _ in range(2)]
        model = tiny(drop=0.1)
        model.train(start_mode == "train")
        seen = []
        model.register_forward_pre_hook(
            lambda m, args: seen.append((m.training, "train" if torch.is_grad_enabled() else "eval")))
        try:
            run_train(mod, model, train_b, val_b, torch.device("cpu"), epochs=1, lr=1e-4, eval_every=2)
        except Exception as e:  # noqa: BLE001
            problems.append(f"[start {start_mode}] raised {type(e).__name__}: {e}")
            continue
        tr = [m for m, kind in seen if kind == "train"]
        if len(tr) < 4:
            problems.append(f"[start {start_mode}] only {len(tr)} training passes seen (expected >= 4)")
        elif not all(tr):
            problems.append(f"[start {start_mode}] training passes with model.training=False: "
                            f"{[i for i, m in enumerate(tr) if not m]} of {len(tr)}")
    return not problems, ("expected model.training=True at every training forward, got " +
                          ("; ".join(problems) if problems else "always True (started in train and in eval mode)"))


def check_nan_step(mod):
    class NanWrap(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            out = self.inner(x)
            return out * float("nan") if int(x[0, 0]) == 7 else out

    gen = torch.Generator().manual_seed(6)
    b1 = make_batch(gen, 3, [4, 9, 2])
    b2 = make_batch(gen, 3, [5, 5, 5])
    b2[0][0, 0] = 7  # marker for the NaN batch (other batches use 8..99)
    b1[0][b1[0] == 7] = 8
    b3 = make_batch(gen, 3, [6, 3, 8])
    b3[0][b3[0] == 7] = 8
    val = [make_batch(gen, 2, [3, 5], lo=1000, hi=1100)]
    base = tiny(drop=0.0)
    a, ref = copy.deepcopy(base), copy.deepcopy(base)
    wrapped = NanWrap(a)
    ref_train(ref, [b1], lr=1e-3)
    try:
        run_train(mod, wrapped, [b1, b2, b3], val, torch.device("cpu"), epochs=1, lr=1e-3)
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        has_step = re.search(r"(?<!\d)2(?!\d)", msg) is not None
        d = max_diff(a, ref)
        ok = has_step and d < 1e-6
        return ok, (f"expected an error naming step 2 and weights equal to after step 1; got {type(e).__name__}: "
                    f"{msg[:80]!r}, step number in message: {has_step}, weight diff vs after-step-1 {d:.2e}")
    return False, "expected an error at the NaN loss in step 2, but train() returned normally"


def check_device(mod):
    if not torch.backends.mps.is_available():
        return None, "MPS not available"
    dev = torch.device("mps")
    gen = torch.Generator().manual_seed(7)
    batches = [make_batch(gen, 2, [3, 8]) for _ in range(2)]  # CPU tensors
    val = [make_batch(gen, 2, [4, 6], lo=1000, hi=1100)]
    base = tiny(drop=0.0)
    cpu_model = copy.deepcopy(base)
    cpu_val = run_eval(mod, cpu_model, val, torch.device("cpu"))
    model = copy.deepcopy(base).to(dev)
    before = copy.deepcopy(model).cpu()
    run_train(mod, model, batches, val, dev, epochs=1, lr=1e-3)
    moved = max_diff(model, before)
    mps_val = run_eval(mod, copy.deepcopy(base).to(dev), val, dev)
    ok = moved > 0 and isinstance(mps_val, float) and abs(mps_val - cpu_val) < 5e-3
    return ok, (f"expected 2 steps and evaluate on MPS with CPU batches to work (weights changed, eval ~ CPU value "
                f"{cpu_val:.4f}); weights changed by {moved:.2e}, MPS eval {mps_val!r}")


def small_run(mod, out_dir, val_losses=None, steps=5, eval_every=2, drop=0.1, seen=None):
    """Train the tiny model for `steps` steps. val_losses, if given, fakes evaluate() on the val loader."""
    gen = torch.Generator().manual_seed(8)
    train_b = [make_batch(gen, 2, [3, 6]) for _ in range(steps)]
    val_b = [make_batch(gen, 2, [5, 2], lo=1000, hi=1100) for _ in range(2)]
    model = tiny(drop=drop)
    real, weights = mod.evaluate, []

    def fake(model, loader, device):
        if loader is not val_b:
            return real(model, loader, device)
        weights.append(copy.deepcopy(model.state_dict()))
        return val_losses[len(weights) - 1] if val_losses else real(model, loader, device)

    if seen is not None:
        model.register_forward_pre_hook(lambda m, a: seen.append((m.training, torch.is_grad_enabled(), a[0].clone())))
    mod.evaluate = fake
    try:
        with contextlib.redirect_stdout(io.StringIO()) as text:
            hist = mod.train(model=model, train_loader=train_b, val_loader=val_b, device=torch.device("cpu"),
                             epochs=1, lr=1e-3, eval_every=eval_every, out_dir=out_dir)
    finally:
        mod.evaluate = real
    return hist, model, val_b, weights, text.getvalue()


def check_evaluate_clean(mod):
    gen = torch.Generator().manual_seed(9)
    loader = [make_batch(gen, 2, [3, 6])]
    model = tiny(drop=0.5)
    before, bad = copy.deepcopy(model.state_dict()), []
    for mode in (True, False):
        model.train(mode)
        a, b = run_eval(mod, model, loader, torch.device("cpu")), run_eval(mod, model, loader, torch.device("cpu"))
        if a != b:
            bad.append("dropout was on")
        if model.training != mode:
            bad.append(f"mode changed from training={mode}")
    if any(p.grad is not None for p in model.parameters()):
        bad.append("left gradients")
    if any(not torch.equal(before[k], v) for k, v in model.state_dict().items()):
        bad.append("changed weights")
    return not bad, "expected no dropout, gradients, weight or mode changes, got " + ("; ".join(bad) or "none")


def check_records(mod):
    out, bad = Path(tempfile.mkdtemp()), []
    for steps, want in ((5, [0, 2, 4, 5]), (4, [0, 2, 4])):
        hist, *_, text = small_run(mod, out, steps=steps)
        got = [r["step"] for r in hist]
        if got != want:
            bad.append(f"{steps} steps recorded at {got}, not {want}")
        if [json.loads(x) for x in (out / "history.jsonl").read_text().splitlines()] != hist:
            bad.append("history.jsonl differs from the returned history")
        if any(f"{r['val_loss']:.3f}" not in text for r in hist):
            bad.append("a record wasn't printed")
    return not bad, "expected records at step 0, every 2 steps and the last, also in the file; got " + ("; ".join(bad) or "that")


def check_train_loss(mod):
    seen = []
    small_run(mod, Path(tempfile.mkdtemp()), seen=seen)
    evals = [x for training, grad, x in seen if not grad and int(x[0, 0]) < 1000]
    per = len(evals) // 4  # 4 records
    same = per > 0 and all(torch.equal(evals[i], evals[i % per]) for i in range(len(evals)))
    off = not any(training for training, grad, x in seen if not grad)
    return same and off, f"expected the same training batches, dropout off, at all 4 records; same: {same}, dropout off: {off}"


def check_best(mod):
    out = Path(tempfile.mkdtemp())
    hist, model, val_b, weights, _ = small_run(mod, out, val_losses=[5.0, 3.0, 4.0, 3.5])
    ck = torch.load(out / "best.pt")
    right = ck["step"] == 2 and ck["val_loss"] == 3.0 and all(torch.equal(v, weights[1][k]) for k, v in ck["model"].items())
    hist, model, val_b, *_ = small_run(mod, out)
    ck = torch.load(out / "best.pt")
    model.load_state_dict(ck["model"])
    diff = abs(run_eval(mod, model, val_b, torch.device("cpu")) - ck["val_loss"])
    return right and diff < 1e-5, f"expected the weights from the lowest val loss (step 2), and the same loss on reload; right one: {right}, reload diff {diff:.1e}"


def check_interrupted_save(mod):
    out, real, calls = Path(tempfile.mkdtemp()), torch.save, []

    def dies(obj, f, *a, **k):
        calls.append(f)
        if len(calls) == 2:
            Path(f).write_bytes(b"half a file")
            raise KeyboardInterrupt
        return real(obj, f, *a, **k)

    torch.save = dies
    try:
        small_run(mod, out, val_losses=[5.0, 3.0, 2.0, 1.0])
        return False, "the second save never happened"
    except KeyboardInterrupt:
        pass
    finally:
        torch.save = real
    ck, rows = torch.load(out / "best.pt"), len((out / "history.jsonl").read_text().splitlines())
    return ck["step"] == 0 and rows == 2, f"expected the step 0 best.pt and 2 records to survive, got step {ck['step']} and {rows}"


def check_repeatable(mod):
    from instruct_setup import load_model, make_loaders  # type: ignore
    runs = []
    for _ in range(2):
        torch.manual_seed(123)
        train_loader, val_loader, _ = make_loaders(True)
        model, device = load_model(True)
        with contextlib.redirect_stdout(io.StringIO()):
            runs.append(mod.train(model, train_loader, val_loader, device, epochs=1, lr=1e-3, eval_every=4,
                                  out_dir=tempfile.mkdtemp()))
    fell = runs[0][-1]["val_loss"] < runs[0][0]["val_loss"]
    return runs[0] == runs[1] and fell, f"expected two seeded runs to match and val loss to fall; match: {runs[0] == runs[1]}, fell: {fell}"


def check_memorise(mod):
    gen = torch.Generator().manual_seed(10)
    batch = [make_batch(gen, 4, [5, 8, 3, 6])]
    model = tiny(drop=0.1)
    with contextlib.redirect_stdout(io.StringIO()):
        hist = mod.train(model, batch, batch, torch.device("cpu"), epochs=200, lr=1e-2, eval_every=100,
                         out_dir=tempfile.mkdtemp())
    return hist[-1]["val_loss"] < 0.1, f"expected loss below 0.1 on one batch, got {hist[-1]['val_loss']:.4f} from {hist[0]['val_loss']:.1f}"


def padded_batch(gen, n=5, width=14):
    """Examples of different lengths, right-padded as collate does (input 50256, target -100)."""
    inputs = torch.randint(0, 100, (n, width), generator=gen)
    targets = torch.randint(0, V, (n, width), generator=gen)
    for i, length in enumerate([6, 11, 3, 9, 8][:n]):
        inputs[i, length:] = 50256
        targets[i, length:] = -100
        targets[i, : length // 2] = -100  # prompt
    return inputs, targets


def no_dropout(model):
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
    return model


def grads_of(mod, model, batch, micro_batch):
    """The gradient one training step would use, captured by an optimizer that records instead of stepping."""
    model.zero_grad()
    out = {}

    class Spy(torch.optim.AdamW):
        def step(self, closure=None):
            out.update({k: p.grad.clone() for k, p in model.named_parameters()})

    real, mod.torch.optim.AdamW = mod.torch.optim.AdamW, Spy
    try:
        quiet_call(mod.train, model=model, train_loader=[batch], val_loader=[batch], device=torch.device("cpu"),
                   epochs=1, lr=1e-3, eval_every=1000, out_dir=tempfile.mkdtemp(), micro_batch=micro_batch)
    finally:
        mod.torch.optim.AdamW = real
    return out


def check_accum_gradient(mod):
    gen = torch.Generator().manual_seed(11)
    batch = padded_batch(gen)
    base = no_dropout(tiny(drop=0.0))
    full = grads_of(mod, copy.deepcopy(base), batch, None)
    bad = []
    for m in (2, 1, 3):
        acc = grads_of(mod, copy.deepcopy(base), batch, m)
        wrong = [k for k in full if not torch.allclose(acc[k], full[k], rtol=1e-5, atol=1e-7)]
        if wrong:
            bad.append(f"micro_batch={m}: {len(wrong)} of {len(full)} gradients differ (e.g. {wrong[0]})")
    return not bad, "expected the accumulated gradient = full-batch gradient (rtol 1e-5, atol 1e-7) at micro_batch 2, 1, 3; " + ("; ".join(bad) or f"all {len(full)} parameters match")


def check_accum_history(mod):
    gen = torch.Generator().manual_seed(12)
    train_b = [padded_batch(gen) for _ in range(4)]
    val_b = [padded_batch(gen)]
    hists = []
    for m in (None, 2):
        model = no_dropout(tiny(drop=0.0))
        out = Path(tempfile.mkdtemp())
        hists.append(quiet_call(mod.train, model=model, train_loader=train_b, val_loader=val_b,
                                device=torch.device("cpu"), epochs=2, lr=1e-3, eval_every=2, out_dir=out,
                                micro_batch=m))
    a, b = hists
    same_steps = [r["step"] for r in a] == [r["step"] for r in b] and len(a) == 5
    close = same_steps and all(torch.allclose(torch.tensor([r[k] for r in a]), torch.tensor([r[k] for r in b]), rtol=1e-4)
                               for k in ("train_loss", "val_loss"))
    return close, f"expected the same records (steps {[r['step'] for r in a]}) and losses within rtol 1e-4 with micro_batch=2 and None; steps equal: {same_steps}, close: {close}"


def check_trim_padding(mod):
    gen = torch.Generator().manual_seed(13)
    inputs, targets = padded_batch(gen, n=3)  # longest example has 11 of 14 columns
    model = no_dropout(tiny(drop=0.0)).eval()
    full, n_full = mod.summed_loss(model, inputs, targets, torch.device("cpu"))
    trimmed = mod.trim_padding(inputs, targets)
    cut, n_cut = mod.summed_loss(model, *trimmed, torch.device("cpu"))
    shorter = trimmed[0].shape[1] < inputs.shape[1]
    all_pad = mod.trim_padding(torch.full((2, 5), 50256), torch.full((2, 5), -100)) is None
    ok = shorter and n_full == n_cut and torch.allclose(full, cut, rtol=1e-6, atol=1e-6) and all_pad
    return ok, f"expected the same summed loss and count after cutting trailing padding ({inputs.shape[1]} -> {trimmed[0].shape[1]} columns); {full.item():.5f} vs {cut.item():.5f}, counts {n_full}/{n_cut}, all-padding chunk gives None: {all_pad}"


CHECKS = [
    ("1 loss: counted-target mean, no extra shift", check_loss),
    ("2 evaluate is batch-size invariant", check_batch_size_invariance),
    ("3 one update per batch, own gradients only", check_one_update_per_batch),
    ("4 model in train mode at every training pass", check_train_mode),
    ("5 NaN loss at step 2 raises, weights untouched", check_nan_step),
    ("6 CPU batches with model on MPS (train + evaluate)", check_device),
    ("7 evaluate changes nothing, dropout off (rule 6)", check_evaluate_clean),
    ("8 records at the right steps, saved as made (7, 9)", check_records),
    ("9 train loss on the same batches each time (8)", check_train_loss),
    ("10 best.pt is the best model and reloads (11)", check_best),
    ("11 an interrupted save keeps the old best.pt (12)", check_interrupted_save),
    ("12 seeded runs repeat, val loss falls (13)", check_repeatable),
    ("13 can memorise one batch", check_memorise),
    ("14 accumulated gradient = full-batch gradient (micro_batch)", check_accum_gradient),
    ("15 train() with micro_batch=2 matches micro_batch=None", check_accum_history),
    ("16 trimming trailing padding changes no loss", check_trim_padding),
]


def main():
    mod = load_module(sys.argv[1] if len(sys.argv) > 1 else INSTRUCT / "train_instruct.py")
    passed = failed = skipped = 0
    for name, fn in CHECKS:
        try:
            ok, detail = fn(mod)
        except Exception as e:  # noqa: BLE001
            ok, detail = False, f"exception {type(e).__name__}: {str(e).splitlines()[0][:150] if str(e) else ''}"
            tb = traceback.extract_tb(e.__traceback__)[-1]
            detail += f" (at {Path(tb.filename).name}:{tb.lineno})"
        if ok is None:
            skipped += 1
            print(f"SKIP  {name}: {detail}")
        else:
            passed += ok
            failed += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
