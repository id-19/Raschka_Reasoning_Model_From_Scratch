"""Checks for learning_dynamics. Run from Phase_B:

uv run --no-sync python -m learning_dynamics.test_dynamics               everything
uv run --no-sync python -m learning_dynamics.test_dynamics split         one group: split, keep, measures, score, plot
uv run --no-sync python -m learning_dynamics.test_dynamics m5_frequency_known    one check, with its prints and the full traceback
"""
import contextlib
import io
import json
import math
import shutil
import sys
import tempfile
import traceback
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

import run as run_module
import train as T
from data_loader import DataLoader, is_val
from learning_dynamics import measures, names, plot, score, split
from learning_dynamics.measures import Prepared
from learning_dynamics.words import lowercase_counts, load_counts
from model import VANILLA, ModelConstructor
from text_loader import TextLoader
from tokenizer import MyTokenizer

HERE = Path(__file__).resolve().parents[1]
FIXTURE = HERE / "tests/fixtures/smoke_text.jsonl"
TINY = replace(VANILLA, vocab_size=4096, context_length=64, num_blocks=2, embed_dim=32, qkv_dim=32, n_heads=4, n_heads_kv=2, d_ff=48)
_shared = {}


# ---- stand-in models with known behaviour ----
class Fixed(nn.Module):
    """Always puts almost all probability on one token, whatever it has seen."""

    def __init__(self, vocab=10, favourite=6, scale=10.0):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.vocab, self.favourite, self.scale = vocab, favourite, scale
        self.config = SimpleNamespace(context_length=256)

    def forward(self, ids):
        logits = torch.zeros(*ids.shape, self.vocab)
        logits[..., self.favourite] = self.scale
        return logits


class Induction(Fixed):
    """A hand-made induction head: predicts the token that followed the latest earlier copy of the current token."""

    def forward(self, ids):
        logits = torch.zeros(*ids.shape, self.vocab)
        for b, row in enumerate(ids.tolist()):
            for t, token in enumerate(row):
                earlier = [i for i in range(t) if row[i] == token]
                if earlier:
                    logits[b, t, row[earlier[-1] + 1]] = self.scale
        return logits


def pair(uid, term="t"):
    return {"uid": uid, "term": term, "good": "", "bad": ""}


def tiny_run() -> Path:
    """A 12-step run of a tiny model through run.py (no sft), made once and shared by the checks that need one."""
    if "run" not in _shared:
        folder = Path(tempfile.mkdtemp())
        _shared["folder"] = folder
        settings = {"out": str(folder / "run"), "device": "cpu", "model": {"type": "vanilla", "overrides": dict(num_blocks=2, embed_dim=32, qkv_dim=32, n_heads=4, n_heads_kv=2, d_ff=48)},
                    "tokenizer": "tokenizer.json", "skip": "learning_dynamics.split:is_reserved", "data": [{"source": str(FIXTURE), "weight": 1.0}],
                    "pretrain": {"steps": 12, "batch": 4, "context": 64, "peak_lr": 0.003, "fp16": False, "seed": 0, "data_seed": 1, "eval_every": 6, "save_every": 6, "keep_tokens": [256, 1024]}}
        (folder / "s.json").write_text(json.dumps(settings))
        argv, sys.argv = sys.argv, ["run.py", "--settings", str(folder / "s.json")]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                run_module.main()
        finally:
            sys.argv = argv
        (folder / "run/token_counts.json").write_text(json.dumps([0, 0] + [5] * 4094))
        _shared["run"] = folder / "run"
    return _shared["run"]


def prepared(per=2) -> Prepared:
    tokenizer = MyTokenizer.load(str(HERE / "tokenizer.json"))
    return Prepared(tokenizer, [(torch.randint(2, 4096, (2, 32)), torch.randint(2, 4096, (2, 32)))], [0, 0] + [5] * 4094, per)


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return ModelConstructor(TINY).eval()


# ---- split ----
def s1_rule_is_stable():
    texts = [f"story number {i}" for i in range(2000)]
    first = [split.is_reserved(t) for t in texts]
    assert first == [split.is_reserved(t) for t in texts]
    assert [split.is_reserved(t) for t in reversed(texts)] == first[::-1], "the answer depends on order"
    print(f"{sum(first)} of {len(first)} reserved")
    assert 0.15 < sum(first) / len(first) < 0.23


def s2_local_fraction():
    files = split.local_files()
    if not files:
        print("no local TinyStories copy: skipped")
        return
    texts = [t for t in split.stories(files, limit=50_000) if t]
    share = sum(split.is_reserved(t) for t in texts) / len(texts)
    val = [t for t in texts if is_val(t, 100)]
    val_share = sum(split.is_reserved(t) for t in val) / len(val)
    print(f"reserved {share:.2%} of {len(texts):,}; {val_share:.2%} of the {len(val)} validation stories")
    assert 0.18 < share < 0.20 and 0.13 < val_share < 0.25, "not near 19%, or tied to the validation rule"


# ---- keep and skip ----
def k1_keep_steps_from_tokens():
    settings = {"pretrain": {"steps": 10, "batch": 4, "context": 8, "keep_tokens": [32, 100, 10**9]}}
    assert run_module.keep_steps(settings) == {1, 3, 10}
    assert run_module.keep_steps({"pretrain": {"steps": 10, "batch": 4, "context": 8}}) is None
    study = json.loads((HERE / "learning_dynamics/study_i0_d0.json").read_text())
    steps = run_module.keep_steps(study)
    p = study["pretrain"]
    print(f"{len(steps)} checkpoints kept; first {sorted(steps)[:3]}, last {max(steps)} = {p['steps']}")
    assert len(steps) == 24 and max(steps) == p["steps"] and abs(122 - min(steps)) <= 1


class Batches:
    batch_size, context_length = 2, 8

    def batches(self, start_batch=0):
        generator = torch.Generator().manual_seed(0)
        while True:
            x = torch.randint(2, 50, (2, 9), generator=generator)
            yield x[:, :-1], x[:, 1:]


def k2_train_keeps_the_steps():
    folder = Path(tempfile.mkdtemp())
    model = ModelConstructor(replace(TINY, vocab_size=50))
    val = [(torch.randint(2, 50, (2, 8)), torch.randint(2, 50, (2, 8)))]
    T.train(model, Batches(), val, T.TrainConfig(total_steps=6, save_every=3, eval_every=3), folder, {}, keep_steps={2, 5})
    names_found = sorted(p.name for p in folder.glob("*.pt"))
    shutil.rmtree(folder)
    print(names_found)
    assert names_found == ["latest.pt", "step_000002.pt", "step_000005.pt"]


def k3_skip_rule():
    assert run_module.skip_rule({}) is None
    assert run_module.skip_rule({"skip": "learning_dynamics.split:is_reserved"}) is split.is_reserved
    tokenizer = MyTokenizer.load(str(HERE / "tokenizer.json"))

    def count(skip):
        loader = DataLoader(TextLoader([], [str(FIXTURE)]), tokenizer, 1, 16, 10**9, shuffle_blocks=1, per_piece=10**6, skip=skip)
        return sum(1 for _ in loader.batches())

    everything, rule, nothing = count(None), count(split.is_reserved), count(lambda text: True)
    print(f"batches: no rule {everything}, reserved rule {rule}, skip all {nothing}")
    assert nothing == 0 and 0 < rule < everything


def k4_run_without_sft():
    run = tiny_run()
    files = sorted(p.name for p in (run / "pretrain").glob("step_*.pt"))
    print(files, sorted(p.name for p in run.iterdir()))
    assert files == ["step_000001.pt", "step_000004.pt", "step_000012.pt"]  # 256 and 1024 tokens at 256 per step, and the last step
    assert not (run / "sft").exists() and not (run / "samples.txt").exists()
    data = torch.load(run / "pretrain/latest.pt", weights_only=True)["data"]
    assert data["skip"] == "is_reserved" and data["data_seed"] == 1 and data["seed"] == 0
    assert plot.run_label(run) == "init 0, data 1"


def k5_data_seed():
    tokenizer = MyTokenizer.load(str(HERE / "tokenizer.json"))
    folder = tempfile.mkdtemp()

    def first_batch(**extra):
        loader, _, settings = T.build_data([(str(FIXTURE), 1.0)], tokenizer, 2, 16, 0, cache_dir=folder, **extra)
        return next(iter(loader.batches()))[0], settings

    plain, plain_settings = first_batch()
    same, same_settings = first_batch(data_seed=0)
    other, other_settings = first_batch(data_seed=1)
    shutil.rmtree(folder)
    assert "data_seed" not in plain_settings, "old settings must not change"
    assert torch.equal(plain, same) and not torch.equal(plain, other)
    assert other_settings["data_seed"] == 1 and other_settings["seed"] == 0


def k6_transform_rule():
    assert run_module.transform_rule({}) is None
    assert run_module.transform_rule({"transform": "learning_dynamics.split:is_reserved"}) is split.is_reserved


# ---- measures ----
def m1_pair_accuracy_known():
    pairs = [pair("a"), pair("a"), pair("b"), pair("b")]
    encoded = [([0, 5, 6], [0, 5, 7]), ([0, 6, 6], [0, 7, 7]), ([0, 5, 7], [0, 5, 6]), ([0, 7, 7], [0, 6, 6])]
    result = measures.pair_accuracy(Fixed(), pairs, encoded)  # the model always expects token 6
    print(result["per_phenomenon"])
    assert result["per_phenomenon"] == {"a": 1.0, "b": 0.0} and result["overall"] == 0.5


def m2_sentence_logprob_value():
    model = Fixed(vocab=10, scale=0.0)  # all ten tokens equally likely
    got = measures.sentence_logprobs(model, [[0, 3, 4, 5], [0, 3]])
    assert math.isclose(got[0], 3 * math.log(0.1), rel_tol=1e-5) and math.isclose(got[1], math.log(0.1), rel_tol=1e-5), got


def m3_pronoun_known():
    items = [(0, [0, 1, 6], [0, 1, 7]), (1, [0, 1, 7], [0, 1, 6]), (1, [0, 1, 6], [0, 1, 7])]
    result = measures.pronouns(Fixed(), items)
    assert result == {"0": 1.0, "1": 0.5}, result


def m4_capitals_known():
    items = [("unseen_person", "cued", [0, 6], [0, 7]), ("unseen_person", "plain", [0, 7], [0, 6]), ("common_noun", "plain", [0, 6], [0, 7])]
    result = measures.capitals(Fixed(), items)
    assert result == {"unseen_person": 0.5, "unseen_person/cued": 1.0, "unseen_person/plain": 0.0, "common_noun": 1.0, "common_noun/plain": 1.0}, result


def m5_frequency_known():
    band = measures.bands_from_counts([0, 0, 80, 15, 4, 1, 0])
    print(band.tolist())
    assert band.tolist() == [2, 2, 0, 1, 2, 2, 2]  # 80% of the text, then up to 95%, then the rest; unseen tokens are rare
    val = [(torch.tensor([[2, 3, 4, 5]]), torch.tensor([[2, 3, 2, 2]]))]
    result = measures.frequency_loss(Fixed(vocab=7, scale=0.0), val, band)
    assert all(math.isclose(result[k], math.log(7), rel_tol=1e-5) for k in ("common", "medium", "all")) and result["rare"] is None, result


def m6_copying_known():
    sequences = torch.randint(2, 1000, (40, 50), generator=torch.Generator().manual_seed(0))
    result = measures.copying(Induction(vocab=1000, scale=10.0), sequences)
    print(result)
    assert result["second_copy"] < 1.0 and result["first_copy"] > 5, result  # not zero: the first token of the copy, and repeated tokens


def m7_every_measure_runs_on_a_tiny_model():
    model, p = tiny_model(), prepared()
    for name, fn in measures.MEASURES.items():
        result = fn(model, p)
        if name == "zorro":
            assert 0 <= result["overall"] <= 1 and all(0 <= v <= 1 for v in result["per_phenomenon"].values()), name
            print(name, len(result["per_phenomenon"]), "phenomena,", sum(result["pairs"].values()), "pairs, overall", round(result["overall"], 3))
        elif name == "frequency_loss":
            assert all(v is None or 0 < v < 20 for v in result.values()), result
        elif name == "copying":
            assert 0 < result["first_copy"] < 20 and 0 < result["second_copy"] < 20, result
        elif name in ("pronoun", "capitals"):
            assert result and all(0 <= v <= 1 for v in result.values()), result
            print(name, {k: round(v, 2) for k, v in result.items()})
        else:
            assert len(result["greedy"]) == 5 and len(result["sampled"]) == 5 and all(s.startswith(o) for s, o in zip(result["greedy"], measures.OPENINGS))


def m8_names_and_templates():
    counts = load_counts()
    lower = lowercase_counts(counts)
    absent = names.UNSEEN_PERSON + names.UNSEEN_PLACE
    print(f"{len(absent)} unseen names, {len(set(absent))} different")
    assert len(set(absent)) == len(absent) >= 50 and all(lower[w.lower()] == 0 for w in absent), [w for w in absent if lower[w.lower()]]
    assert all(counts.get(w, 0) >= 50 and counts.get(w, 0) > 5 * counts.get(w.lower(), 0) for w in names.SEEN_PERSON + names.SEEN_PLACE)
    assert all(counts.get(w, 0) >= 1000 for w in names.GIRLS + names.BOYS)
    items = measures.capital_items()
    cued = {(g, c) for g, c, _, _ in items}
    assert {"cued", "plain"} <= {c for _, c in cued} and all(g in {x for x, _ in cued} for g in names.GROUPS)
    assert all(x != y for _, _, x, y in items)


def m9_zorro_data():
    rows = measures.read_pairs("zorro")
    print(f"{len(rows):,} Zorro pairs, {len({r['uid'] for r in rows})} phenomena; e.g. {rows[0]['good']!r} vs {rows[0]['bad']!r}")
    assert len({r["uid"] for r in rows}) == 23 and all(r["good"] != r["bad"] and r["good"][0].isupper() and " ." not in r["good"] for r in rows)


# ---- score ----
def c1_score_resumes():
    run = tiny_run()
    out = run / "dynamics.jsonl"
    out.unlink(missing_ok=True)

    def go(*args):
        argv, sys.argv = sys.argv, ["score.py", "--run", str(run), "--pairs-per", "2", "--device", "cpu", *args]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                score.main()
        finally:
            sys.argv = argv
        return [json.loads(line) for line in out.read_text().splitlines()]

    checkpoints = score.checkpoints(run)
    assert [c.name for c in checkpoints] == ["step_000001.pt", "step_000004.pt", "step_000012.pt"], "latest.pt is the same step as the last step_ file"
    rows = go("--only", "copying", "pronoun")
    assert len(rows) == 6 and {r["tokens"] for r in rows} == {256, 1024, 3072}, [(r["step"], r["tokens"]) for r in rows]
    assert len(go("--only", "copying", "pronoun")) == 6, "scored again"
    assert len(go("--only", "copying", "pronoun", "capitals")) == 9, "only the new measure should run"
    lines = out.read_text().splitlines()
    out.write_text("\n".join(lines[:-1]) + "\n")  # as if stopped before the last row was written
    assert len(go("--only", "copying", "pronoun", "capitals")) == 9, "the missing row should be scored again"
    print("rows:", sorted({r["measure"] for r in rows}))


# ---- plot ----
def p1_tokens_to_90():
    assert plot.tokens_to_90("zorro", [1, 2, 3], [0.5, 0.8, 0.9]) == 3  # 90% of 0.9 is 0.81
    assert plot.tokens_to_90("zorro", [1, 2, 3], [0.5, 0.82, 0.9]) == 2
    assert plot.tokens_to_90("zorro", [1, 2, 3], [0.5, 0.5, 0.52]) is None  # never learned
    assert plot.tokens_to_90("frequency_loss", [1, 2, 3], [5.0, 3.0, 2.0]) == 3  # 90% of the way from 5 to 2 is 2.3
    assert plot.tokens_to_90("frequency_loss", [1, 2, 3], [5.0, 2.2, 2.0]) == 2


def p2_plot_several_runs():
    run = tiny_run()
    if not (run / "dynamics.jsonl").exists() or len((run / "dynamics.jsonl").read_text().splitlines()) < 18:
        argv, sys.argv = sys.argv, ["score.py", "--run", str(run), "--pairs-per", "2", "--device", "cpu"]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                score.main()
        finally:
            sys.argv = argv
    other = run.parent / "run_seed1"
    shutil.copytree(run, other, ignore=shutil.ignore_patterns("plots", "*.pt"))
    out = run.parent / "plots"
    argv, sys.argv = sys.argv, ["plot.py", "--run", str(run), str(other), "--out", str(out)]
    try:
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            plot.main()
    finally:
        sys.argv = argv
    made = sorted(p.name for p in out.iterdir())
    print(made)
    for name in ["grammar_overall.png", "zorro_grid.png", "runs_compared.png", "frequency_loss.png", "copying.png", "pronoun.png", "capitals.png", "samples.txt", "tokens_to_90.txt"]:
        assert name in made, name
    assert "zorro/overall" in printed.getvalue() and "===== step 1" in (out / "samples.txt").read_text()


def c2_token_counts_use_the_runs_own_data_settings():
    tokenizer = MyTokenizer.load(str(HERE / "tokenizer.json"))
    import pyarrow as pa
    import pyarrow.parquet as pq
    folder = Path(tempfile.mkdtemp())
    rows = [json.loads(l)["text"] for l in FIXTURE.read_text().splitlines() if l.strip()]
    pq.write_table(pa.table({"text": rows}), folder / "stories.parquet")
    files = [str(folder / "stories.parquet")]
    total = lambda data: sum(score.token_counts(tokenizer, Path(tempfile.mkdtemp()), files, data))
    plain, ruled = total({}), total({"skip": "is_reserved", "val_every": 100})
    assert 0 < ruled < plain  # the run's skip name is looked up and used
    assert total({"val_every": 2}) < plain  # the val rule comes from the saved settings
    try:
        total({"skip": "no_such_rule"})
    except SystemExit:
        pass
    else:
        raise AssertionError("an unknown skip name must stop, not count everything")
    shutil.rmtree(folder)


def c3_copying_sequences_use_only_the_pretraining_vocabulary():
    chat = HERE / "tokenizer_chat.json"
    if not chat.exists():
        from add_chat_tokens import add_chat_tokens
        add_chat_tokens(HERE / "tokenizer.json", chat)
    tokenizer = MyTokenizer.load(str(chat))
    base = len(tokenizer.vocab) - len(tokenizer.special)
    sequences = Prepared(tokenizer, [], [1] * len(tokenizer.vocab), 2).copy_sequences
    assert len(tokenizer.special) == 4 and sequences.max() < base and sequences.min() >= 2


GROUPS = [
    ("split", [s1_rule_is_stable, s2_local_fraction]),
    ("keep", [k1_keep_steps_from_tokens, k2_train_keeps_the_steps, k3_skip_rule, k4_run_without_sft, k5_data_seed, k6_transform_rule]),
    ("measures", [m1_pair_accuracy_known, m2_sentence_logprob_value, m3_pronoun_known, m4_capitals_known, m5_frequency_known, m6_copying_known,
                  m7_every_measure_runs_on_a_tiny_model, m8_names_and_templates, m9_zorro_data]),
    ("score", [c1_score_resumes, c2_token_counts_use_the_runs_own_data_settings, c3_copying_sequences_use_only_the_pretraining_vocabulary]),
    ("plot", [p1_tokens_to_90, p2_plot_several_runs]),
]


def main(argv: list[str]) -> None:
    chosen = [(g, [c for c in checks if not argv or g in argv or c.__name__ in argv]) for g, checks in GROUPS]
    chosen = [(g, checks) for g, checks in chosen if checks]
    total = sum(len(checks) for _, checks in chosen)
    passed = 0
    for group, checks in chosen:
        print(f"\n{group}")
        for check in checks:
            try:
                with contextlib.redirect_stdout(io.StringIO()) as printed:
                    check()
            except Exception as e:
                print(f"  FAIL  {check.__name__}\n          {type(e).__name__}: {e}")
                if total == 1:
                    print(printed.getvalue())
                    traceback.print_exc()
            else:
                passed += 1
                print(f"  ok    {check.__name__}")
                if total == 1:
                    print(printed.getvalue())
    print(f"\n{passed}/{total} passed")
    if "folder" in _shared:
        shutil.rmtree(_shared["folder"], ignore_errors=True)


if __name__ == "__main__":
    main(sys.argv[1:])
