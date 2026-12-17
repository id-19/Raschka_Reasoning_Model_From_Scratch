# Phase B: finish by Sunday 2026-12-20

Rewritten 2026-12-17 after Ishaan's review. Ishaan set the shape: write it here, prove it with a 5-10M run on the Mac, do the real run on Colab or Modal.

**Goal:** train an LLM and understand it deeply enough to do it again.

**The bar for every piece:** could you reproduce it with basic autocomplete and a 1.7B model, given 10x the time? If yes, skip it.

**Finished when** a ~124M vanilla model you trained on Colab or Modal has a loss curve you can explain and writes readable text.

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
| Sat | Colab or Modal setup, pre-tokenized data files, checkpoints that survive a disconnect, fp16 or bf16 by GPU, short speed test | Claude writes, you review | 1 h |
| Sat night | 124M vanilla, about 2.5B FineWeb-Edu tokens | You start it, stop rule agreed first | 15 min |
| Sun | Curves, samples, what you would change | Together | 1 h |

`train_step` covers micro-batches, loss scaling, unscaling, one clip, and stepping or skipping both optimizers together.

## Not in this weekend

- **Your fast KDA kernel.** Optional, afterwards: formulae given, existing tiled matrix multiplies reused. Metal code does not run on NVIDIA cards, and Claude's tested kernel already covers the Mac.
- **A 124M hybrid.** Needs a timing test of KDA on an NVIDIA card first.
- **fp8.** The M1 has no hardware for it, and on this Mac time runs out long before memory does.
- **Writing Muon or AdamW by hand.**

## Phase C: optimize, then one bigger run

Pipeline for every model: Mac (small proof run), then Colab, then Modal. Make the loop faster, get KDA running well on an NVIDIA card, then train one bigger model, up to about 0.5B parameters. Size and token count are set after the speed test and must leave money for the reasoning model.

## After Phase C: the reasoning model

Start from an existing small pretrained model, not from the 124M one, which will be too weak to reason usefully. Most of the 20-30k rupees goes here.
