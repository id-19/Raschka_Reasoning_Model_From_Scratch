"""Checks for the chat tokens, the data mix, chat SFT, chat.py, keep_every and run.py.
Run from Phase_B: uv run --no-sync python -m tests.test_chat [check_name]"""

import contextlib
import io
import json
import signal
import sys
import tempfile
import traceback
from pathlib import Path

import torch

import run
import sft as sft_module
import train as train_module
from add_chat_tokens import add_chat_tokens
from chat import talk
from model import ModelConfig, ModelConstructor
from sft import IGNORE, chat_ids, chat_prompt, chat_reply, chat_sft, collate_chat, load_chats
from tests.test_train import make_batch, make_loader, make_model, small_run_config
from tokenizer import CHAT_TOKENS, MyTokenizer
from train import TrainConfig, build_data, split_sources, train

HERE = Path(__file__).resolve().parent.parent
BASE = MyTokenizer.load(str(HERE / "tokenizer.json"))
TEXT = "Once upon a time, a little dog said hello to the sun. <|pad|> <|turing|>"


def chat_tokenizer(folder: str) -> MyTokenizer:
    add_chat_tokens(HERE / "tokenizer.json", Path(folder) / "chat.json")
    return MyTokenizer.load(str(Path(folder) / "chat.json"))


def special_tokens_round_trip_and_old_ids_unchanged():
    with tempfile.TemporaryDirectory() as d:
        chat = chat_tokenizer(d)
        assert chat.vocab[:4096] == BASE.vocab and chat.vocab[4096:] == CHAT_TOKENS and chat.special == CHAT_TOKENS
        assert [chat.special_id(n) for n in CHAT_TOKENS] == [4096, 4097, 4098, 4099]
        assert chat.char_to_id == BASE.char_to_id and chat.word_merges == BASE.word_merges and chat.super_merges == BASE.super_merges
        assert chat.tokenize(TEXT) == BASE.tokenize(TEXT)  # every old id is the same
        chat.save(str(Path(d) / "again.json"))
        again = MyTokenizer.load(str(Path(d) / "again.json"))
        assert again.vocab == chat.vocab and again.special == chat.special and again.char_to_id == chat.char_to_id
        BASE.save(str(Path(d) / "base.json"))  # a tokenizer without special tokens writes no "special" key
        assert "special" not in json.loads((Path(d) / "base.json").read_text())


def tokenize_never_emits_specials():
    with tempfile.TemporaryDirectory() as d:
        chat = chat_tokenizer(d)
        for text in (TEXT, "<|end_of_turn|><|mitr|>", "".join(CHAT_TOKENS)):
            assert max(chat.tokenize(text, end_of_doc=True)) < 4096


def chat_encoding_counts_only_turing_text_and_its_end():
    with tempfile.TemporaryDirectory() as d:
        t = chat_tokenizer(d)
        mitr, turing, end, pad = (t.special_id(n) for n in ("<|mitr|>", "<|turing|>", "<|end_of_turn|>", "<|pad|>"))
        assert pad != end and pad != 0 and end != 0
        one = [{"role": "mitr", "text": "Hello there"}, {"role": "turing", "text": "Hi, friend."}]
        two = one + [{"role": "mitr", "text": "Bye"}, {"role": "turing", "text": "Goodbye now, see you."}]
        ids, counted = chat_ids(t, one)
        a, b = t.tokenize("Hello there"), t.tokenize("Hi, friend.")
        assert ids == [mitr, *a, end, turing, *b, end]
        assert [i for i, c in zip(ids, counted) if c] == [*b, end]
        ids2, counted2 = chat_ids(t, two)
        wanted = [*b, end, *t.tokenize("Goodbye now, see you."), end]
        assert [i for i, c in zip(ids2, counted2) if c] == wanted  # an end_of_turn after each Turing turn, none after Mitr's
        inputs, targets = collate_chat([(ids, counted), (ids2, counted2)], pad)
        assert inputs.shape == targets.shape == (2, len(ids2) - 1)
        assert sorted(int(x) for x in targets[targets != IGNORE]) == sorted([*b, end, *wanted])
        assert (targets != pad).all() and (inputs[0, len(ids) - 1:] == pad).all()  # padding sits in the inputs only
        assert targets[0, len(ids) - 1:].eq(IGNORE).all()


def padding_is_masked_by_position_not_by_value():
    ids, counted = [7, 5, 5, 9, 5], [False, False, True, True, True]  # a real counted token has the same id as the pad
    inputs, targets = collate_chat([(ids, counted), ([7, 8, 9, 1, 2, 3, 4], [False, False, True, False, False, False, True])], pad_id=5)
    assert targets[0].tolist() == [IGNORE, 5, 9, 5, IGNORE, IGNORE]  # all of them kept; the last 2 columns are padding
    assert inputs[0].tolist() == [7, 5, 5, 9, 5, 5]


def too_long_and_bad_chats_are_dropped_and_counted():
    from collections import Counter
    with tempfile.TemporaryDirectory() as d:
        t = chat_tokenizer(d)
        good = {"turns": [{"role": "mitr", "text": "Hi"}, {"role": "turing", "text": "Hello"}]}
        long = {"turns": [{"role": "mitr", "text": "Hi"}, {"role": "turing", "text": "word " * 100}]}
        bad = {"turns": [{"role": "bob", "text": "Hi"}]}
        only_mitr = {"turns": [{"role": "mitr", "text": "Hi"}]}
        path = Path(d) / "c.jsonl"
        path.write_text("\n".join(json.dumps(c) for c in (good, long, bad, only_mitr)) + "\n\n")
        stats = Counter()
        chats = load_chats(path, t, 32, stats)
        assert len(chats) == 1 and stats == Counter(chats=4, kept=1, drop_too_long=1, drop_bad_chat=1, drop_no_turing_turn=1), stats


def tiny_chat_model(vocab=4100):
    torch.manual_seed(0)
    return ModelConstructor(ModelConfig(vocab_size=vocab, context_length=32, layout="G", num_blocks=2, embed_dim=32, qkv_dim=32, n_heads=4, n_heads_kv=2, d_ff=48)).eval()


def chat_reply_stops_at_end_of_turn():
    with tempfile.TemporaryDirectory() as d:
        t = chat_tokenizer(d)
        model, original, calls = tiny_chat_model(), None, []
        original = model.forward

        def forward(x):
            out = original(x).clone()
            calls.append(1)
            if len(calls) == 3:  # the third new token is <|end_of_turn|>
                out[:, -1, t.special_id("<|end_of_turn|>")] = 1e4
            return out

        model.forward = forward
        reply = chat_reply(model, t, [{"role": "mitr", "text": "Hi"}], max_new=10)
        assert len(calls) == 3 and "<|end_of_turn|>" not in reply  # stopped there, the token itself is not shown


def full_history_drops_the_oldest_exchanges():
    with tempfile.TemporaryDirectory() as d:
        t = chat_tokenizer(d)
        turns = []
        for i in range(6):
            turns += [{"role": "mitr", "text": f"question number {i}"}, {"role": "turing", "text": f"answer number {i}"}]
        turns.append({"role": "mitr", "text": "the last question"})
        prompt = chat_prompt(t, turns, 40, 10)
        assert len(prompt) + 10 <= 40 and prompt[-1] == t.special_id("<|turing|>") and prompt[0] == t.special_id("<|mitr|>")
        assert chat_ids(t, turns[-1:])[0] == prompt[-len(chat_ids(t, turns[-1:])[0]) - 1:-1]  # the newest turn is kept whole
        assert len(chat_prompt(t, turns[-1:], 8, 100)) == len(chat_ids(t, turns[-1:])[0]) + 1  # nothing left to drop


def talk_keeps_the_history():
    with tempfile.TemporaryDirectory() as d:
        t = chat_tokenizer(d)
        turns = talk(tiny_chat_model(), t, ["one", "two"], max_new=3, temperature=0, echo=False)
        assert [x["role"] for x in turns] == ["mitr", "turing", "mitr", "turing"] and turns[2]["text"] == "two"


def data_weights_reach_the_loader_and_the_settings():
    names, paths, weights = split_sources([("a/b*.parquet", 2.0), ("org/name", 3.0), ("org/other:cfg", 1.0)])
    assert names == ["org/name", ("org/other", "cfg")] and paths == ["a/b*.parquet"] and weights == [3.0, 1.0, 2.0]
    with tempfile.TemporaryDirectory() as d:
        files = []
        for k in range(2):
            files.append(str(Path(d) / f"part{k}.jsonl"))
            Path(files[-1]).write_text("".join(json.dumps({"text": f"doc {k} {i} " * 20}) + "\n" for i in range(300)))
        loader, _, settings = build_data([(files[0], 3.0), (files[1], 1.0)], BASE, 2, 8, 0, cache_dir=d)
        assert loader.weights == [3.0, 1.0] and settings["sources"] == [[files[0], 3.0], [files[1], 1.0]], settings
        _, _, other = build_data([(files[0], 1.0), (files[1], 1.0)], BASE, 2, 8, 0, cache_dir=d)
        assert other["sources"] != settings["sources"]  # train() compares data settings on a resume, so this is refused
        assert next(loader.batches())[0].shape == (2, 8)


def clean_text(text):
    return text.replace("hello", "HELLO")


def other_clean_text(text):
    return text.lower()


def transform_is_saved_cached_per_name_and_refused_on_resume():
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
        source = str(HERE / "tests/fixtures/smoke_text.jsonl")
        loader, val, settings = build_data([(source, 1.0)], BASE, 2, 16, 0, cache_dir=d, transform=clean_text)
        _, plain_val, plain = build_data([(source, 1.0)], BASE, 2, 16, 0, cache_dir=d)
        assert settings["transform"] == "clean_text" and "transform" not in plain  # old settings are unchanged
        assert loader.transform is clean_text
        assert len(list(Path(d).glob("val_*.pt"))) == 2  # the cleaned val set has its own cache file
        assert any(not torch.equal(a[0], b[0]) for a, b in zip(val, plain_val))  # and it is a different val set
        data = dict(settings)
        model = make_model()
        train(model, make_loader(), [make_batch(4, seed=7)], small_run_config("adamw"), Path(d) / "r", data)
        _, _, other = build_data([(source, 1.0)], BASE, 2, 16, 0, cache_dir=d, transform=other_clean_text)
        for changed in (other, plain):
            try:
                train(make_model(), make_loader(), [make_batch(4, seed=7)], small_run_config("adamw"), Path(d) / "r", changed, resume=True)
            except ValueError as e:
                assert "transform" in str(e), e
            else:
                raise AssertionError("a resume with another transform must be refused")


def run_stops_when_pretraining_stopped_early_and_reruns_changed_preflight():
    settings = json.loads((HERE / "settings" / "smoke.json").read_text())
    del settings["sft"]
    with tempfile.TemporaryDirectory() as d:
        settings["out"] = d
        path = Path(d) / "s.json"
        path.write_text(json.dumps(settings))
        argv, sys.argv = sys.argv, ["run.py", "--settings", str(path)]
        real_train = run.T.train
        run.T.train = lambda *a, **kw: 17  # stands in for a Ctrl-C at step 17
        try:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                try:
                    run.main()
                except SystemExit as e:
                    assert str(e) == "pretraining stopped at step 17 of 40: run again to resume", e
                else:
                    raise AssertionError("the pipeline went on")
            assert "== sft" not in out.getvalue() and (Path(d) / "preflight.txt").exists()
            run.T.train = real_train
            with contextlib.redirect_stdout(io.StringIO()) as again:
                run.main()  # same settings: preflight is not repeated
            assert "== preflight" not in again.getvalue() and "== pretrain" in again.getvalue()
            settings["pretrain"]["peak_lr"] = 0.002  # a pretrain setting changed
            path.write_text(json.dumps(settings))
            stamp = (Path(d) / "preflight.txt").read_text().splitlines()[0]
            with contextlib.redirect_stdout(io.StringIO()) as changed:
                try:
                    run.main()
                except ValueError:
                    pass  # the finished pretrain refuses the new settings on resume; only preflight matters here
            assert "== preflight" in changed.getvalue() and (Path(d) / "preflight.txt").read_text().splitlines()[0] != stamp
        finally:
            run.T.train, sys.argv = real_train, argv


def keep_every_keeps_numbered_copies():
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
        train(make_model(), make_loader(), [make_batch(4, seed=7)], small_run_config("adamw"), d, dict(data="fake"), keep_every=6)
        assert sorted(p.name for p in Path(d).iterdir() if p.suffix == ".pt") == ["latest.pt", "step_000006.pt", "step_000012.pt"]
        assert torch.load(Path(d) / "step_000006.pt", weights_only=True)["step"] == 6
        train(make_model(), make_loader(), [make_batch(4, seed=7)], small_run_config("adamw"), Path(d) / "none", dict(data="fake"))
        assert [p.name for p in (Path(d) / "none").iterdir() if p.name.startswith("step_")] == []


def smoke_settings_run_end_to_end_and_skip_done_stages():
    settings = json.loads((HERE / "settings" / "smoke.json").read_text())
    with tempfile.TemporaryDirectory() as d:
        settings["out"] = d
        path = Path(d) / "s.json"
        path.write_text(json.dumps(settings))
        argv, sys.argv = sys.argv, ["run.py", "--settings", str(path)]
        try:
            with contextlib.redirect_stdout(io.StringIO()) as first:
                run.main()
            for name in ("tokenizer.json", "preflight.txt", "samples.txt", "pretrain/latest.pt", "pretrain/step_000020.pt", "sft/sft.pt", "sft/log.jsonl"):
                assert (Path(d) / name).exists(), name
            log = [json.loads(l) for l in (Path(d) / "sft" / "log.jsonl").read_text().splitlines()]
            assert "pretrain_val_loss" in log[0] and "pretrain_val_loss" in log[-1] and "samples" in log[-1]
            with contextlib.redirect_stdout(io.StringIO()) as second:
                run.main()
            assert "== pretrain" in first.getvalue() and "== " not in second.getvalue()  # everything is there: nothing runs
            sys.argv = ["run.py", "--settings", str(path), "--redo", "samples"]
            with contextlib.redirect_stdout(io.StringIO()) as third:
                run.main()
            assert "== samples" in third.getvalue() and "== sft" not in third.getvalue() and list(Path(d).glob("samples.txt.old-*"))
        finally:
            sys.argv = argv


SFT_STEPS = 30


def sft_run(folder, out, model_seed=0, optimizer="adamw", resume=False, stop_at=None, interrupt_at=None, lr=3e-3, steps=SFT_STEPS, log_every=4):
    """One chat_sft run on a tiny model. Returns (model, the loss of every step it ran, the final sft_latest.pt)."""
    tokenizer = chat_tokenizer(folder)
    torch.manual_seed(model_seed)
    model = ModelConstructor(ModelConfig(vocab_size=len(tokenizer.vocab), context_length=32, layout="KG", num_blocks=2, embed_dim=32, qkv_dim=32,
                                         n_heads=4, n_heads_kv=2, d_ff=48, kda_chunk=8))
    config = TrainConfig(total_steps=steps, peak_lr=lr, optimizer=optimizer, save_every=6)
    pretrain_val = [(torch.randint(0, 4000, (2, 16), generator=torch.Generator().manual_seed(3)), torch.randint(0, 4000, (2, 16), generator=torch.Generator().manual_seed(4)))]
    losses, real = [], sft_module.sft_step

    def recording(*args):
        result = real(*args)
        losses.append(result[0])
        if len(losses) == interrupt_at:
            signal.raise_signal(signal.SIGINT)
        return result

    sft_module.sft_step = recording
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            torch.manual_seed(0)
            chat_sft(model, tokenizer, HERE / "tests" / "fixtures" / "chats_tiny.jsonl", out, config, 2, 0, pretrain_val, 8, log_every, 6,
                     resume=resume, stop_at=stop_at)
    finally:
        sft_module.sft_step = real
    return model, losses, out / "sft_latest.pt"


def read_log(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def sft_stopped_then_resumed_is_the_same_run():
    with tempfile.TemporaryDirectory() as d:
        for optimizer in ("adamw", "muon"):
            whole, whole_losses, _ = sft_run(d, Path(d) / f"whole_{optimizer}", optimizer=optimizer)
            assert len(whole_losses) == SFT_STEPS
            # 7 is no multiple of log_every 4, save_every 6 or eval_every 8; 12 is one of log and save; 24 of all of them; Ctrl-C is the real signal
            for kind, where in (("stop_at", 7), ("stop_at", 12), ("stop_at", 24), ("interrupt_at", 9)):
                out = Path(d) / f"split_{optimizer}_{kind}_{where}"
                first, first_losses, latest = sft_run(d, out, optimizer=optimizer, **{kind: where})
                assert len(first_losses) == where and torch.load(latest, weights_only=True)["step"] == where and not (out / "sft.pt").exists()
                second, second_losses, _ = sft_run(d, out, model_seed=5, optimizer=optimizer, resume=True)  # a different start: all must come from the checkpoint
                assert first_losses + second_losses == whole_losses, (optimizer, kind, where)  # exact equality, no tolerance
                assert read_log(out / "log.jsonl") == read_log(Path(d) / f"whole_{optimizer}" / "log.jsonl"), (optimizer, kind, where)
                assert all(torch.equal(a, b) for a, b in zip(second.state_dict().values(), whole.state_dict().values()))
                saved = torch.load(out / "sft.pt", weights_only=True)["model"]
                assert all(torch.equal(saved[k], v) for k, v in whole.state_dict().items())


def sft_resume_refuses_changed_settings_and_a_fresh_run_refuses_a_checkpoint():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "run"
        sft_run(d, out, stop_at=7)
        for change in (dict(lr=1e-3), dict(steps=40), dict(optimizer="muon"), dict(log_every=5)):
            try:
                sft_run(d, out, resume=True, **change)
            except ValueError as e:
                assert "cannot resume" in str(e), e
            else:
                raise AssertionError(f"resume accepted {change}")
        try:
            sft_run(d, out)  # no resume, but sft_latest.pt is there
        except FileExistsError:
            pass
        else:
            raise AssertionError("a fresh run overwrote sft_latest.pt")
        assert not (out / "sft.pt").exists()


def run_resumes_an_unfinished_sft_and_redo_starts_over():
    settings = json.loads((HERE / "settings" / "smoke.json").read_text())
    with tempfile.TemporaryDirectory() as d:
        settings["out"] = d
        path = Path(d) / "s.json"
        path.write_text(json.dumps(settings))
        argv, sys.argv = sys.argv, ["run.py", "--settings", str(path), "--stop-at", "13"]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    run.main()
                except SystemExit as e:
                    assert "stopped at step 13" in str(e), e
                assert (Path(d) / "sft" / "sft_latest.pt").exists() and not (Path(d) / "sft" / "sft.pt").exists()
                sys.argv = ["run.py", "--settings", str(path)]
                run.main()
            assert (Path(d) / "sft" / "sft.pt").exists() and [r["step"] for r in read_log(Path(d) / "sft" / "log.jsonl")][-1] == 30
            assert torch.load(Path(d) / "sft" / "sft_latest.pt", weights_only=True)["step"] == 30
            sys.argv = ["run.py", "--settings", str(path), "--redo", "sft"]
            with contextlib.redirect_stdout(io.StringIO()):
                run.main()
            assert list(Path(d).glob("sft.old-*")) and (Path(d) / "sft" / "sft.pt").exists()
        finally:
            sys.argv = argv


CHECKS = [
    special_tokens_round_trip_and_old_ids_unchanged, tokenize_never_emits_specials, chat_encoding_counts_only_turing_text_and_its_end,
    padding_is_masked_by_position_not_by_value, too_long_and_bad_chats_are_dropped_and_counted, chat_reply_stops_at_end_of_turn,
    full_history_drops_the_oldest_exchanges, talk_keeps_the_history, data_weights_reach_the_loader_and_the_settings,
    transform_is_saved_cached_per_name_and_refused_on_resume, run_stops_when_pretraining_stopped_early_and_reruns_changed_preflight,
    keep_every_keeps_numbered_copies, smoke_settings_run_end_to_end_and_skip_done_stages, sft_stopped_then_resumed_is_the_same_run,
    sft_resume_refuses_changed_settings_and_a_fresh_run_refuses_a_checkpoint, run_resumes_an_unfinished_sft_and_redo_starts_over,
]

if __name__ == "__main__":
    chosen = [c for c in CHECKS if len(sys.argv) < 2 or c.__name__ == sys.argv[1]]
    passed = 0
    for check in chosen:
        try:
            check()
        except Exception:
            print(f"FAIL  {check.__name__}")
            traceback.print_exc()
        else:
            passed += 1
            print(f"ok    {check.__name__}")
    print(f"{passed}/{len(chosen)} passed")
    sys.exit(passed != len(chosen))
