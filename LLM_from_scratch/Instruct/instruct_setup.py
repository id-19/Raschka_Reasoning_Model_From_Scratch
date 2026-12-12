"""Item 7 scaffold (AI-written): data, model and sampling for the instruction fine-tuning run.

Your training loop uses three functions from here:
- make_loaders(quick)           -> train_loader, val_loader, test_entries
- load_model(quick)             -> model, device
- print_samples(model, entries, device)

Look at the data without training anything (takes a few seconds):
  uv run python LLM_from_scratch/Instruct/instruct_setup.py

Data: data/instruction-data.json, from github.com/rasbt/LLMs-from-scratch (ch07).
"""
import json
import sys
from functools import partial
from pathlib import Path

import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
for folder in ("GPT2", "Pretrain"):
    sys.path.insert(0, str(HERE.parent / folder))

from collate_step2 import collate  # type: ignore  # noqa: E402
from gen_step4_eos import generate  # type: ignore  # noqa: E402
from gpt2_model import GPT_CONFIG_124M, Config, GPTModel  # type: ignore  # noqa: E402

DATA_PATH = HERE / "data" / "instruction-data.json"
EOT = 50256
MAX_LENGTH = 256  # the longest example is far shorter; this is only a safety cap
tokenizer = tiktoken.get_encoding("gpt2")


def format_prompt(entry):
    """The Alpaca prompt format. The response goes right after it."""
    text = ("Below is an instruction that describes a task. "
            "Write a response that appropriately completes the request."
            f"\n\n### Instruction:\n{entry['instruction']}")
    if entry["input"]:
        text += f"\n\n### Input:\n{entry['input']}"
    return text + "\n\n### Response:\n"


def load_splits():
    """85% train, 10% test, 5% val. Repeated prompts are dropped first, so none is in two splits."""
    seen, entries = set(), []
    for entry in json.loads(DATA_PATH.read_text(encoding="utf-8")):
        key = (entry["instruction"], entry["input"])
        if key not in seen:
            seen.add(key)
            entries.append(entry)
    n_train, n_test = int(0.85 * len(entries)), int(0.10 * len(entries))
    return entries[:n_train], entries[n_train + n_test:], entries[n_train:n_train + n_test]


class InstructionDataset(Dataset):
    """Each item is (token_ids, prompt_len), which is what your collate takes."""

    def __init__(self, entries):
        self.items = []
        for entry in entries:
            prompt = tokenizer.encode(format_prompt(entry))
            self.items.append((prompt + tokenizer.encode(entry["output"]), len(prompt)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_loaders(quick=False, batch_size=8, mask_prompt=True):
    """Batches are (inputs, targets) on the CPU. quick=True keeps 32 train and 8 val examples."""
    train, val, test = load_splits()
    if quick:
        train, val, test, batch_size = train[:32], val[:8], test[:3], 4
    fn = partial(collate, allowed_max_length=MAX_LENGTH, mask_prompt=mask_prompt)
    train_loader = DataLoader(InstructionDataset(train), batch_size, shuffle=True, drop_last=True, collate_fn=fn)
    val_loader = DataLoader(InstructionDataset(val), batch_size, shuffle=False, drop_last=False, collate_fn=fn)
    return train_loader, val_loader, test


def load_model(quick=False):
    """quick=True: a tiny untrained model on the CPU. Otherwise the pretrained GPT-2 124M on the GPU."""
    if quick:
        cfg = Config({**GPT_CONFIG_124M, "context_length": 512, "emb_dim": 64, "n_heads": 4, "n_layers": 2})
        model, device = GPTModel(cfg), torch.device("cpu")
    else:
        from load_weights import load_weights  # type: ignore
        from transformers import GPT2LMHeadModel
        model = GPTModel(Config({**GPT_CONFIG_124M, "qkv_bias": True}))
        load_weights(model, GPT2LMHeadModel.from_pretrained("gpt2"))
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        device = torch.device(name)
    model.out_head.weight = model.tok_emb.weight  # weight tying, as in GPT-2
    return model.to(device), device


def print_samples(model, entries, device, max_new_tokens=64):
    """Greedy responses to held-out instructions. Leaves the model in the mode it was in."""
    was_training = model.training
    model.eval()
    for entry in entries:
        prompt = torch.tensor([tokenizer.encode(format_prompt(entry))], device=device)
        with torch.no_grad():
            out = generate(model, prompt, max_new_tokens, context_size=model.pos_emb.weight.shape[0], eos_id=EOT)
        new = out[0, prompt.shape[1]:].tolist()
        print(f"\ninstruction: {entry['instruction']}" + (f"\ninput:       {entry['input']}" if entry["input"] else ""))
        print(f"expected:    {entry['output']}\nmodel:       {tokenizer.decode(new).strip()}")
        print(f"stopped by itself: {len(new) < max_new_tokens}")
    model.train(was_training)


if __name__ == "__main__":
    train_loader, val_loader, test_entries = make_loaders()
    print(f"{len(train_loader.dataset)} train, {len(val_loader.dataset)} val, {len(test_entries)} test examples")
    print(f"{len(train_loader)} train batches, {len(val_loader)} val batches")
    ids, prompt_len = train_loader.dataset[0]
    print(f"\n--- first training example ({prompt_len} prompt tokens, {len(ids) - prompt_len} response tokens)\n{tokenizer.decode(ids)}")
    inputs, targets = next(iter(train_loader))
    print(f"\none batch: inputs {tuple(inputs.shape)}, targets {tuple(targets.shape)}")
