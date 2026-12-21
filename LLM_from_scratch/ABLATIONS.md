# Ablations

Every training lever for the 7.7M, 40M and 100M models. Values to try, combinations, priority, stage, cost, evidence, predictions.

Costs are estimates, not measurements. Nothing here is a result yet.

## Rules

1. Measure seed noise first. A difference smaller than seed noise is nothing.
2. Compare only finished runs, each with its own learning-rate decay. Give each optimizer its own tuned learning rate. Source: Wen et al. 2025 (arXiv 2509.02046). Rankings can flip during decay, early curves exaggerate gaps, and shared hyperparameters are unfair.
3. Ask whether the answer transfers to 100M. If not, test it at 40M instead.

## Levers at a glance

| # | Lever | Stage | Priority | Cost (estimate) | Status |
|---|-------|-------|----------|-----------------|--------|
| 1 | Data: seeds | 300k laptop sandbox | 1, runs first | laptop only | planned |
| 1 | Data: order, buffer, repeats | sandbox | parked | free in sandbox | later |
| 2 | Optimizer: Muon+AdamW vs AdamW | 7.7M | 2 (with 4) | AdamW sweep of 4 lrs | planned |
| 3a | Model shape (width, head grouping) | none | dropped at 7.7M | none | dropped |
| 3b | Hybrid ratio | 40M | later | not estimated | later |
| 3c | Mixer ladder | 7.7M, then 40M | after lr | ~1.2 T4-hours | planned |
| 3d | Parameter matching | 7.7M | decide first | none | decision |
| 4+8 | Learning rate and schedule | 7.7M, recheck at 40M | 2 | ~2 T4-hours | planned |
| 5 | fp16 vs fp32 | none | dropped | none | dropped |
| 6 | Tokenizer vocab size | 40M | later | not estimated | moved |
| 7 | SFT steps vs forgetting | 7.7M | 3 | no extra runs | planned |
| 9 | Pretrain vs SFT budget split | 7.7M | replaced by the forgetting ratio (SFT tokens at which plain-story validation loss has risen by a fixed amount, divided by pretraining tokens) | not estimated | replaced |

## 1. Data

### Seeds (priority 1, runs first)

- Setup: 300k laptop sandbox. 4 model seeds x 4 data seeds.
- Goal: split variance into init, data order, and their interaction.
- The learning-dynamics study runs (model, data) = (0,0), (0,1), (1,0).
- The result sets the noise floor for every other lever.

### Data order (parked)

| Variant | Values |
|---------|--------|
| Sort | by length, by word rarity |
| Shuffle buffer | 1k, 10k, 100k |
| Repeats at fixed 160M tokens | 2, 4, 8 |

- Evidence predicts a small effect. Can run free in the sandbox later.

### Data cleaning

- ftfy repair and drops. Lives in data_check/.

## 2. Optimizer

- Muon+AdamW vs AdamW only.
- AdamW gets its own sweep: 4 learning rates.
- Evidence:
  - Wen et al. 2025: about 1.4x speed-up at 0.1B, falling to about 1.1x at 1.2B.
  - Moonlight (arXiv 2502.16982): about 2x at 0.4-1.5B. Update RMS is matched to AdamW (0.2), so learning rates transfer.
- Priority 2, together with lever 4.

## 3. Model

### 3a. Shape: dropped at 7.7M

- Embed width and head grouping.
- Kaplan et al. 2020: loss "depends very weakly on the shape parameters" at fixed non-embedding params.
- GQA grouping mainly saves inference memory.

### 3b. Hybrid ratio (40M)

Kimi Linear (arXiv 2510.26692, Table 1), validation perplexity:

| Linear:full ratio | 0:1 (all attention) | 1:1 | 3:1 | 7:1 | 15:1 |
|-------------------|---------------------|-----|-----|-----|------|
| Perplexity | 5.77 | 5.66 | 5.65 | 5.70 | 5.82 |

### 3c. Mixer ladder

Each rung adds one idea.

| Rung | Mixer | Idea added |
|------|-------|-----------|
| 1 | Linear attention | baseline |
| 2 | + decay (Mamba-2-style, GLA, RetNet) | forgetting |
| 3 | + delta rule (DeltaNet) | error-correcting write |
| 4 | decay + delta (GDN) | both |
| 5 | per-channel decay (KDA, ours) | finer decay |

- 5 finished 20M-token WSD runs at 7.7M, parameter-matched. About 1.2 T4-hours (estimate).
- Standouts are re-tested at 40M.
- Full Mamba is on the later list (large new code).

### 3d. Parameter matching

Measured today:

| Layer | Params |
|-------|--------|
| One KDA mixing layer | 332,096 |
| One GQA layer | 229,376 |

KDA is 45% bigger. Totals match (hybrid 7.707M, vanilla 7.705M) only because the hybrid's feed-forward width is 684 vs 784.

Decide on purpose:

- Match total params (current).
- Match FLOPs.
- Match d_ff.

## 4+8. Learning rate and schedule (merged)

| Axis | Values |
|------|--------|
| Peak lr | 5e-4, 1e-3, 2e-3, 4e-3, 8e-3 |
| Warmup | 2%, 10% |
| Schedule | WSD |

- 10 runs x 40M tokens. About 2 T4-hours (estimate).
- Runs BEFORE the study. The study settings currently use 3e-3.
- Best lr may shift with width. Re-check 3 lrs at 40M.
- WSD: warmup, stable at peak, decay over the last ~20%.
  - Hägele et al. 2024 (arXiv 2405.18392): matches cosine, 46.26 vs 46.23 at 1B. Benefit of a longer cooldown plateaus near 20%. Cooldowns branched from one run give cheap comparisons of training lengths.
  - The owner's "intermediate stage at peak lr" is WSD's stable phase.
- Longer warmup: Wortsman et al. 2023 (arXiv 2309.14322): "a longer warm-up period reduces LR sensitivity".
- Priority 2.

## 5. fp16 vs fp32: dropped

- Micikevicius et al. 2018: mixed precision with loss scaling matched fp32.
- Preflight check 14 already compares them.
- The Mac's fp16 path differs from the T4's.

## 6. Tokenizer vocab size (moved to 40M)

- Tao et al. 2024 (arXiv 2407.13623): optimal vocabulary grows with model size, e.g. about 16K at 302M non-vocab params.
- Compare with a vocabulary-independent measure such as bits per character.
- The 100M tokenizer is retrained on English + Hindi anyway.

## 7. SFT steps vs forgetting (priority 3)

- One SFT run, scored every few steps, gives the whole curve. Instruction-following goes up, plain-story loss goes up. No extra runs.
- Later: layer-wise SFT learning rate. Same, later layers higher, reversed. Matched average, 3 seeds.

## 9. Pretraining vs SFT budget split (replaced by the forgetting ratio)

Replaced by the forgetting ratio: the SFT tokens at which plain-story validation loss has risen by a fixed amount, divided by the pretraining tokens. Measured by SFT from the 10M, 40M and 160M-token models (each decayed).

- Splits: 99/1 down to 50/50.
- With WSD, branch decays at 25/50/75/100% of one run, then SFT each.

## Combinations

| Pair | Treatment | Why |
|------|-----------|-----|
| lr x warmup | cross | longer warmup raises the stable lr limit |
| lr x optimizer | cross | each optimizer needs its own tuned lr |
| mixer x parameter matching | cross | KDA layers are 45% bigger than GQA layers |
| schedule x budget split | cross | decay point sets what SFT starts from |
| seeds | alone, first | sets the noise floor |
| data order, repeats | one at a time | small expected effect |
| hybrid ratio, vocab size | one at a time, at 40M | |
| SFT curve | one at a time | single run |

## Run order

1. Seed grid, 300k (laptop): starting weights vs which stories vs story order.
2. Learning rate, short: Muon 1e-3, 2e-3, 4e-3 at 2% warm-up, 4e-3 at 10%, AdamW 1e-3 and 3e-3.
3. The winner with seeds 1 and 2: the noise at 7.7M.
4. Vocabulary size (4k against a smaller and a larger one, compared in bits per character) and hybrid vs vanilla, at 7.7M: the first point of each scaling trend; 40M gives the second.
5. Learning-dynamics study, one run; more seeds only if a claim needs them.
6. Forgetting curve: SFT from the 10M, 40M and 160M-token models (each decayed).
7. 40M: the second point of vocabulary size and hybrid vs vanilla, the same forgetting curve, deliberate data order, GDN vs KDA, learning-rate re-check.

Dropped at 7.7M: raw vs cleaned, budget split, mixer ladder (GDN vs KDA moves to 40M).

A choice wins only if it beats the alternative by more than twice the seed-to-seed spread. The study comes before the forgetting curve because the curve starts from the study's checkpoints.

## Published evidence

Few papers give exact numbers near 100M parameters. The best one tuned both optimizers and found Muon about 1.4 times faster than AdamW at that size, falling to 1.1 times at 1.2B (Wen et al. 2025, arXiv 2509.02046).

## Predictions

Written before the runs. Fill in the results later.

| Question | Owner | Claude | Result |
|----------|-------|--------|--------|
| Peak lr | About 2e-3 is the most the model tolerates. Above it, training destabilises. Longer warmup raises the limit. | | |
| Curriculum (easy to hard) | Wins. Gap bigger halfway. | Same at the end within +-0.02. Sorted looks worse halfway. | |
| Repeats | | 2 ~ 4. 8 a little worse. | |
| Hybrid vs vanilla at equal tokens | Vanilla wins (perfect recall). Hybrid wins long context and inference. | | |
| Muon speed-up at 7.7M | | | |
| SFT step where forgetting starts | | | |
| Mixer ladder ranking | | | |
| Biggest single jump on the ladder | | | |
