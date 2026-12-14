"""Item 7 extra: a lean "look inside" tracker for the fine-tuning run (AI-written; spec: end of training_spec.md).

train() calls it at every record (step 0, every eval_every steps, the last step). It runs 24 forward passes (no
backward pass), reads the gradient the training step left behind, and writes only what is listed here.
  uv run python LLM_from_scratch/Instruct/train_instruct.py --quick --track     (tiny model, CPU)
  uv run python LLM_from_scratch/Instruct/train_instruct.py --track             (GPT-2 124M)
Plots: over_training.ipynb.

Not done: no extra backward pass, no copy of the weights (RAM or disk), no drift/update/entropy/bias/blocking measures.

Output in <out_dir>/inside/: record_{step:04d}.pt (dict of CPU tensors) and summary.jsonl (one line per record).
L = layers, H = heads, P = 8 probes per set, Tmax = the longest probe of the set. "set" is instruct_, prose_ or random_.
Probes are fixed; each sequence is run alone (no padding), in eval mode, under no_grad:
  instruct: the first 8 validation examples, prompt + response + end-of-text
  prose:    8 windows of 100 tokens from the-verdict.txt, offsets from random.Random(0)
  random:   8 sequences of 100 token ids, torch.randint(0, 50257, (100,)) from torch.Generator().manual_seed(i), i = 0..7
Per set:
  {set}_share_first4     (P, L, H, 4)    attention on keys 0..3, averaged over queries t >= T//2 (look_inside.ipynb's
                                         first_k_tokens_share, per sequence)
  {set}_attn_tok0        (P, L, H, Tmax) attention on key 0 of the query at position t; NaN past the sequence's length
  {set}_norm_pos0        (P, L)          L2 norm of the residual stream after each block, at position 0
  {set}_norm_rest_mean   (P, L)          the same norm, mean over positions 1..T-1
  {set}_norm_rest_var    (P, L)          the same norm, variance (population, /n) over positions 1..T-1
  {set}_seq_len          (P,)            T, the tokens in each probe
Once per record, from p.grad as the training step left it (NaN at step 0, where there is none). Weights are read
AFTER optimizer.step(), so the ratio is gradient / updated weight. Weight matrices only, no bias. fp32.
  grad_ratio_{Wq,Wk,Wv}        (L, H)  ||g_h|| / ||w_h|| over head h's 64 output rows of the weight
  grad_ratio_{Wq,Wk,Wv}_mean   (L,)    mean over the 12 heads;  ..._var (L,): variance over the heads (population)
  grad_ratio_ffn_{up,down}     (L,)    ||g|| / ||w|| of the whole matrix (up = 768->3072, down = 3072->768)
  grad_ratio_ffn_{up,down}_row_mean, ..._row_var  (L,)  mean / variance (population) over output rows of the
                                       per-row ratio ||g_row|| / ||w_row||
  step, seconds                ()      the step, and the seconds this call took
"""
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from instruct_setup import EOT, MAX_LENGTH, InstructionDataset, load_splits, tokenizer  # type: ignore  # noqa: E402

VERDICT = HERE.parent / "Pretrain" / "the-verdict.txt"
SETS = ("instruct", "prose", "random")
NAN = float("nan")


def make_probes(n=8, length=100):
    """{set: list of 1-D id tensors}. Only private RNGs are used."""
    instruct = [torch.tensor((ids + [EOT])[:MAX_LENGTH]) for ids, _ in InstructionDataset(load_splits()[1][:n]).items]
    toks = tokenizer.encode(VERDICT.read_text(encoding="utf-8"))
    rng = random.Random(0)
    prose = [torch.tensor(toks[o:o + length]) for o in (rng.randint(0, len(toks) - length) for _ in range(n))]
    rand = [torch.randint(0, 50257, (length,), generator=torch.Generator().manual_seed(i)) for i in range(n)]
    return {"instruct": instruct, "prose": prose, "random": rand}


def make_tracker(quick, out_dir, device, strict=False):
    """The default tracker (quick or not: the same probes), writing into out_dir/inside."""
    return InsideTracker(Path(out_dir) / "inside", make_probes(), device, strict=strict)


class InsideTracker:
    def __init__(self, out_dir, probes, device, strict=True):
        self.out_dir, self.probes, self.device, self.strict = Path(out_dir), probes, torch.device(device), strict
        self.last_seconds = None

    def __call__(self, model, step):
        if not self.strict:
            try:
                return self._call(model, step)
            except Exception:  # noqa: BLE001  a tracking bug must not kill a long training run
                print(f"[track] step {step}: tracker failed, training goes on:\n{traceback.format_exc()}")
                return None
        return self._call(model, step)

    def _call(self, model, step):
        start = time.perf_counter()
        if step == 0:  # a new run: no old records (or the old tracker's weight files) may stay
            for old in [*self.out_dir.glob("record_*.pt"), self.out_dir / "summary.jsonl",
                        self.out_dir / "last_weights.pt", self.out_dir / "start_weights.pt"]:
                old.unlink(missing_ok=True)
        modes = [(m, m.training) for m in model.modules()]
        model.eval()  # dropout off
        try:
            rec = {}
            with torch.no_grad():
                for name in SETS:
                    rec.update(self.probe_set(model, name, self.probes[name]))
                rec.update(self.grad_ratios(model, step))
        finally:
            for m, was in modes:
                m.training = was
        rec["step"] = torch.tensor(step)
        rec["seconds"] = torch.tensor(time.perf_counter() - start)  # every value is already on the CPU
        self.last_seconds = float(rec["seconds"])
        self.save(rec)
        return rec

    # ---------- the probes: 8 forward passes per set ----------
    def forward_capture(self, model, ids):
        """One forward pass of one sequence. Returns attention (L, H, T, T) and block-output norms (L, T).
        Attention is read from the output of each attn.dropout (identity in eval mode): no code is replaced."""
        att, norms, hooks = [], [], []
        try:
            for b in model.blocks:
                hooks.append(b.attn.dropout.register_forward_hook(lambda m, i, out: att.append(out[0])))
                hooks.append(b.register_forward_hook(lambda m, i, out: norms.append(out[0].norm(dim=-1))))
            model(ids.unsqueeze(0).to(self.device))
        finally:
            for h in hooks:
                h.remove()
        return torch.stack(att), torch.stack(norms)

    def probe_set(self, model, name, seqs):
        P, L = len(seqs), len(model.blocks)
        H, Tmax = model.blocks[0].attn.num_heads, max(len(s) for s in seqs)
        share, tok0 = torch.zeros(P, L, H, 4), torch.full((P, L, H, Tmax), NAN)
        n0, nm, nv = torch.zeros(P, L), torch.zeros(P, L), torch.zeros(P, L)
        for p, ids in enumerate(seqs):
            T = len(ids)
            att, norms = self.forward_capture(model, ids)
            assert torch.allclose(att.sum(-1), torch.ones_like(att.sum(-1)), atol=1e-3), "attention rows must sum to 1"
            share[p] = att[:, :, T // 2:, :4].mean(dim=2).cpu()
            tok0[p, :, :, :T] = att[..., 0].cpu()
            n0[p], nm[p], nv[p] = norms[:, 0].cpu(), norms[:, 1:].mean(-1).cpu(), norms[:, 1:].var(-1, unbiased=False).cpu()
        return {f"{name}_share_first4": share, f"{name}_attn_tok0": tok0, f"{name}_norm_pos0": n0,
                f"{name}_norm_rest_mean": nm, f"{name}_norm_rest_var": nv,
                f"{name}_seq_len": torch.tensor([len(s) for s in seqs])}

    # ---------- the training step's gradient, read only ----------
    def grad_ratios(self, model, step):
        """train() calls on_record after optimizer.step() and before the next optimizer.zero_grad(), so p.grad is the
        last step's gradient (with --micro-batch: the accumulated full-batch one). Read only: no .grad is touched."""
        L, H = len(model.blocks), model.blocks[0].attn.num_heads
        rec = {}
        mats = {"Wq": lambda b: b.attn.W_q.weight, "Wk": lambda b: b.attn.W_k.weight, "Wv": lambda b: b.attn.W_v.weight,
                "ffn_up": lambda b: b.FFN.scale_up.weight, "ffn_down": lambda b: b.FFN.scale_down.weight}
        for key, get in mats.items():
            per_head = key.startswith("W")
            whole, rows = torch.full((L,), NAN), torch.full((L, H) if per_head else (L, 2), NAN)  # rows: head ratios, or mean/var
            for l, b in enumerate(model.blocks):
                w = get(b)
                if step == 0 or w.grad is None:
                    continue  # no gradient yet: NaN
                g, w = w.grad.detach().float(), w.detach().float()
                if per_head:  # (H*D, d_in) -> (H, D, d_in): head h owns D consecutive output rows
                    g, w = g.view(H, -1, g.shape[-1]), w.view(H, -1, w.shape[-1])
                    rows[l] = (g.flatten(1).norm(dim=1) / w.flatten(1).norm(dim=1)).cpu()
                else:
                    whole[l] = (g.norm() / w.norm()).cpu()
                    r = g.norm(dim=1) / w.norm(dim=1)  # per output row
                    rows[l] = torch.stack([r.mean(), r.var(unbiased=False)]).cpu()
            if per_head:
                rec[f"grad_ratio_{key}"] = rows
                rec[f"grad_ratio_{key}_mean"], rec[f"grad_ratio_{key}_var"] = rows.mean(1), rows.var(1, unbiased=False)
            else:
                rec[f"grad_ratio_{key}"] = whole
                rec[f"grad_ratio_{key}_row_mean"], rec[f"grad_ratio_{key}_row_var"] = rows[:, 0], rows[:, 1]
        return rec

    # ---------- output ----------
    def save(self, rec):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(rec, self.out_dir / f"record_{int(rec['step']):04d}.pt")
        with (self.out_dir / "summary.jsonl").open("a") as f:
            f.write(json.dumps(self.summary(rec)) + "\n")

    @staticmethod
    def summary(rec):
        clean = lambda t: [None if math.isnan(x) else x for x in t.flatten().tolist()]
        row = {"step": int(rec["step"]), "seconds": float(rec["seconds"])}
        for name in SETS:
            row[f"{name}_share_first4_mean"] = rec[f"{name}_share_first4"].mean((0, 2)).tolist()  # (L, 4)
            for k in ("norm_pos0", "norm_rest_mean", "norm_rest_var"):
                row[f"{name}_{k}"] = rec[f"{name}_{k}"].mean(0).tolist()  # (L,)
        for k in rec:
            if k.startswith("grad_ratio") and rec[k].dim() == 1:
                row[k] = clean(rec[k])
            elif k.startswith("grad_ratio_W"):
                row[k + "_headmean"] = clean(rec[k].mean(1))
        return row
