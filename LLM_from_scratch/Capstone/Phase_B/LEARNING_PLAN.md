# Phase B: code and proof run done by Sunday 2026-12-20

Rewritten 2026-12-17 after Ishaan's review. Ishaan set the shape: write it here, prove it with a 5-10M run on the Mac, do the real runs on free Colab.

**Goal:** train an LLM and understand it deeply enough to do it again.

**The bar for every piece:** could you reproduce it with basic autocomplete and a 1.7B model, given 10x the time? If yes, skip it.

**Finished when** a ~124M vanilla model you trained on free Colab has a loss curve you can explain and writes readable text. The long free runs continue in the background after Sunday.

## Rules

- One codebase. You write straight into the real files, no `mine/`. Claude tests, optimizes and fills in the rest.
- For anything new: you say how you would build it, Claude corrects you, you explain the corrected version back, then you write it.
- Claude's earlier versions are on the `reference` branch.
- You start every long or paid run.

## The work (about 9 hours of yours)

| When | What | How | Time |
|---|---|---|---|
| Thu | Rest of `model.py`: GQA, KDA, starting values | Revise, then questions | 1 h |
| Thu | What AdamW and Muon do, and why we use both | Discuss, no code | 45 min |
| Thu/Fri | `train_step`, `make_optimizers`, `lr_factor` in `train.py` | You describe, Claude corrects, you write | 2.5 h |
| Fri | `generate.py`: temperature, top-k, stop at end of document | You write | 45 min |
| Fri | Two broken training runs: find the cause from the log and layer sizes | Debugging | 1.5 h |
| Fri night | Proof run: Hybrid and vanilla, 7.7M, on TinyStories on the Mac | You start it | 15 min |
| Sat | Free Colab setup, pre-tokenized FineWeb files (GPT-2 tokens), checkpoints that survive a disconnect, 30-minute speed test on the T4 and the TPU | Claude writes, you review | 1 h |
| Sat night | Start the 124M vanilla run on FineWeb, about 3.3B tokens over many sessions | You start it, stop rule agreed first | 15 min |
| Sun | Curves, samples, what you would change | Together | 1 h |

`train_step` covers micro-batches, loss scaling, unscaling, one clip, and stepping or skipping both optimizers together.

## Not in this weekend

- **Your fast KDA kernel.** Next, in Phase C: one version in plain PyTorch with tiled matrix multiplies, formulae given, which should run on the Mac, T4 and TPU alike. Metal code does not.
- **A 124M hybrid.** Needs a timing test of KDA on an NVIDIA card first.
- **fp8.** The M1 has no hardware for it, and on this Mac time runs out long before memory does.
- **Writing Muon or AdamW by hand.**

## Phase C: optimize, then one bigger run

Everything runs on free compute, with the 20-30k rupees kept for the reasoning model. Targets: 124M vanilla and hybrid to a FineWeb validation loss of 3.28 or lower (llm.c's GPT-2 124M level), then a 350M hybrid to 2.92 or lower (its 350M level), only if the speed test shows it is feasible. Same data, validation tokens, GPT-2 tokenizer and 1,024 context as those references. The story to post: a GPT-2-level KDA hybrid trained from scratch for nothing.

## After Phase C: the reasoning model

Start from an existing small pretrained model, not from the 124M one, which will be too weak to reason usefully. Most of the 20-30k rupees goes here.
