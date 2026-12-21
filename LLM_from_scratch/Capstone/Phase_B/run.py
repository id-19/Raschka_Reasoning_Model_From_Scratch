"""One settings file takes a model from pretraining to a chat model.

Run from Phase_B: uv run --no-sync python run.py --settings settings/smoke.json [--redo pretrain]

Stages, each writing into the "out" folder, in this order:
  tokenizer  out/tokenizer.json   (loaded from settings["tokenizer"]; tokenizer_chat.json is built from tokenizer.json if missing)
  preflight  out/preflight.txt    (preflight.py's checks on this model and data; any FAIL stops the run)
  pretrain   out/pretrain/        (train.py's train(); a crashed run carries on from latest.pt)
  sft        out/sft/             (chat SFT from sft.py: sft.pt and log.jsonl; a crashed run carries on from sft_latest.pt)
  samples    out/samples.txt      (a few chats with the finished model)
A stage whose output exists is skipped. --redo STAGE moves its output (and every later stage's) aside and runs it again.

Settings sections: model {type, overrides}, tokenizer, data [{source, weight}], pretrain {steps, batch, context,
peak_lr, fp16, seed, data_seed, eval_every, save_every, keep_every, keep_tokens}, sft {chats, steps, batch, lr, warmup, seed, save_every, and optionally schedule, weight_decay, max_norm}, out, and
optionally device, skip and transform. seed sets the starting weights (and the data order unless data_seed is given). keep_tokens is a list of token counts: step_NNNNNN.pt is kept at the step nearest each.
skip is "module:function": training documents it accepts are left out. transform is "module:function" too: it cleans every document (text -> text), train and validation, before skip. A changed model, tokenizer, data or pretrain section (or skip or transform) runs preflight again. Without an sft section the sft and samples stages are skipped. A data source is a Hugging Face dataset name ("name" or "name:config") or a local file glob.
"""
import argparse
import importlib
import itertools
import json
import sys
import hashlib
import time
from dataclasses import replace
from pathlib import Path

import torch

import preflight
import train as T
from add_chat_tokens import add_chat_tokens
from chat import talk
from generate import load_checkpoint
from kda_kernels import set_kda_impl
from model import HYBRID, VANILLA, ModelConstructor
from sft import chat_sft
from text_loader import BUILDERS
from tokenizer import MyTokenizer

HERE = Path(__file__).resolve().parent
STAGES = ["tokenizer", "preflight", "pretrain", "sft", "samples"]
TRAIN_EXTRAS = ["optimizer", "micro_batch", "warmup_frac", "min_lr_frac", "schedule", "decay_frac", "log_every", "max_norm", "weight_decay"]  # optional "pretrain" keys that go to TrainConfig as they are


def here(path: str) -> Path:
    return Path(path) if Path(path).is_absolute() else HERE / path


def sources_of(settings: dict) -> list[tuple[str, float]]:
    """(source, weight) pairs; local file globs are made absolute."""
    return [(str(here(d["source"])) if Path(d["source"]).suffix.lower() in BUILDERS else d["source"], float(d.get("weight", 1.0))) for d in settings["data"]]


def pretrain_config(settings: dict) -> T.TrainConfig:
    p = settings["pretrain"]
    config = dict(total_steps=p["steps"], peak_lr=p.get("peak_lr", 1e-3), fp16=p.get("fp16", False),
                  eval_every=p.get("eval_every", T.TrainConfig.eval_every), save_every=p.get("save_every", T.TrainConfig.save_every))
    return T.TrainConfig(**config, **{k: p[k] for k in TRAIN_EXTRAS if k in p})


def pretrain_model_config(settings: dict, tokenizer: MyTokenizer):
    m = settings["model"]
    base = HYBRID if m["type"] == "hybrid" else VANILLA
    return replace(base, context_length=settings["pretrain"]["context"], vocab_size=len(tokenizer.vocab), **m.get("overrides", {}))


def skip_rule(settings: dict):
    """The function named by settings["skip"] ("module:function"), or None."""
    if "skip" not in settings:
        return None
    module, name = settings["skip"].split(":")
    return getattr(importlib.import_module(module), name)


def transform_rule(settings: dict):
    """The function named by settings["transform"] ("module:function"), or None."""
    if "transform" not in settings:
        return None
    module, name = settings["transform"].split(":")
    return getattr(importlib.import_module(module), name)


def preflight_hash(settings: dict) -> str:
    """Changes when a setting that preflight checks changes."""
    keys = ["model", "tokenizer", "data", "pretrain", "skip", "transform"]
    return hashlib.sha256(json.dumps({k: settings.get(k) for k in keys}, sort_keys=True).encode()).hexdigest()[:12]


def keep_steps(settings: dict) -> set[int] | None:
    """The steps nearest the token counts in pretrain["keep_tokens"]; the last step is always among them."""
    p = settings["pretrain"]
    if "keep_tokens" not in p:
        return None
    per_step = p["batch"] * p["context"]
    return {min(max(1, round(t / per_step)), p["steps"]) for t in p["keep_tokens"]} | {p["steps"]}


def move_aside(path: Path) -> None:
    if path.exists():
        path.rename(path.with_name(f"{path.name}.old-{time.strftime('%Y%m%d-%H%M%S')}"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--settings", required=True)
    parser.add_argument("--redo", choices=STAGES, default=None, help="run this stage again, and every stage after it")
    parser.add_argument("--stop-at", type=int, default=None, help="for testing: stop the sft stage after this step, like Ctrl-C")
    args = parser.parse_args()
    settings = json.loads(here(args.settings).read_text())
    out = here(settings["out"])
    out.mkdir(parents=True, exist_ok=True)
    outputs = {"tokenizer": out / "tokenizer.json", "preflight": out / "preflight.txt", "pretrain": out / "pretrain", "sft": out / "sft", "samples": out / "samples.txt"}
    if args.redo:
        for stage in STAGES[STAGES.index(args.redo):]:
            move_aside(outputs[stage])
    device = torch.device(settings.get("device") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
    set_kda_impl(settings["model"].get("kda_impl", "plain"))
    p = settings["pretrain"]

    # tokenizer: always cheap, so it is always loaded
    path = here(settings["tokenizer"])
    if not path.exists() and path.name == "tokenizer_chat.json":
        add_chat_tokens(HERE / "tokenizer.json", path)
    tokenizer = MyTokenizer.load(str(path))
    tokenizer.save(str(outputs["tokenizer"]))
    model_config = pretrain_model_config(settings, tokenizer)
    config = pretrain_config(settings)
    print(f"tokenizer {path.name}: {len(tokenizer.vocab)} tokens; model {settings['model']['type']}, {device}; out {out}", flush=True)

    built = []  # (train loader, validation batches, data settings), built when first needed

    def data():
        if not built:
            built.append(T.build_data(sources_of(settings), tokenizer, p["batch"], p["context"], p.get("seed", 0), cache_dir=out / "cache", skip=skip_rule(settings), data_seed=p.get("data_seed"), transform=transform_rule(settings)))
        return built[0]

    stamp = f"settings hash {preflight_hash(settings)}"  # first line of preflight.txt
    checked = outputs["preflight"].exists() and outputs["preflight"].read_text().splitlines()[:1] == [stamp]
    if not checked:
        print("== preflight", flush=True)
        train_loader, val_batches, _ = data()
        first = list(itertools.islice(train_loader.batches(), preflight.BATCHES))
        lines = [stamp]
        results = preflight.run_checks(preflight.Setup(model_config, config, device, p.get("seed", 0), p["batch"], p["context"], first, val_batches),
                                       out=lambda line: (lines.append(line), print(line, flush=True)))
        if "FAIL" in results.values():
            raise SystemExit("preflight failed: fix it, or the settings, then run again")
        outputs["preflight"].write_text("\n".join(lines) + "\n")

    latest = outputs["pretrain"] / "latest.pt"
    done = latest.exists() and torch.load(latest, map_location="cpu", weights_only=True)["step"] >= config.total_steps
    if not done:
        print("== pretrain", flush=True)
        train_loader, val_batches, data_settings = data()
        torch.manual_seed(p.get("seed", 0))
        model = ModelConstructor(model_config).to(device)
        print(f"{model.num_params():,} parameters", flush=True)
        reached = T.train(model, train_loader, val_batches, config, outputs["pretrain"], data_settings, resume=latest.exists(), keep_every=p.get("keep_every"), keep_steps=keep_steps(settings))
        if reached < config.total_steps:
            raise SystemExit(f"pretraining stopped at step {reached} of {config.total_steps}: run again to resume")

    s = settings.get("sft")
    if s is not None and not (outputs["sft"] / "sft.pt").exists():
        print("== sft", flush=True)
        saved, model = load_checkpoint(latest, device)
        del saved
        sft_config = T.TrainConfig(total_steps=s["steps"], peak_lr=s.get("lr", 3e-4), warmup_frac=s.get("warmup", T.TrainConfig.warmup_frac),
                                   min_lr_frac=s.get("min_lr_frac", T.TrainConfig.min_lr_frac), schedule=s.get("schedule", T.TrainConfig.schedule),
                                   weight_decay=s.get("weight_decay", T.TrainConfig.weight_decay), max_norm=s.get("max_norm", T.TrainConfig.max_norm), optimizer=p.get("optimizer", "muon"), fp16=p.get("fp16", False),
                                   save_every=s.get("save_every", 50))
        torch.manual_seed(s.get("seed", 0))
        reached = chat_sft(model, tokenizer, here(s["chats"]), outputs["sft"], sft_config, s["batch"], s.get("seed", 0), data()[1],
                           s.get("eval_every", 50), s.get("log_every", 10), s.get("max_new", 100), settings,
                           resume=(outputs["sft"] / "sft_latest.pt").exists(), stop_at=args.stop_at)  # an unfinished sft carries on
        if reached < s["steps"]:
            raise SystemExit(f"sft stopped at step {reached}: run again to carry on")

    if s is not None and not outputs["samples"].exists():
        print("== samples", flush=True)
        _, model = load_checkpoint(outputs["sft"] / "sft.pt", device)
        lines = [json.loads(l)["turns"][0]["text"] for l in here(s["chats"]).read_text().splitlines() if l.strip()][:3]
        generator = torch.Generator().manual_seed(0)
        turns = [t for line in lines for t in talk(model, tokenizer, [line], s.get("max_new", 100), 0.8, generator=generator, echo=False)]  # one chat per line
        text = "".join(f"Mitr: {t['text']}\n" if t["role"] == "mitr" else f"Turing: {t['text']}\n\n" for t in turns)
        outputs["samples"].write_text(text)
        print(text, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
