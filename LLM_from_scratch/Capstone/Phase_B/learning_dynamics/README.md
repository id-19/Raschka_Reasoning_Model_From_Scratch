# Learning dynamics of a 7.7M-parameter model

Everything here is separate from the rest of Phase_B and reuses its code: `run.py` trains, `train.py` and `generate.py`
load and sample, `plot_run.py` supplies the colours. Commands run from `Phase_B` with `uv run --no-sync python ...`.

## The two questions

1. How many training tokens does it take to learn basic grammar, measured per grammatical phenomenon (Zorro)?
2. What does the model learn, and in what order: words, grammar, copying from context, keeping track across sentences, whole stories?

One model type (vanilla 7.7M, TinyStories, about 160M tokens) is trained with checkpoints kept on a log scale (1M, 2M, 4M ...
128M tokens, and every 10M), then every checkpoint is scored afterwards.

## One run first, two optional: init seed and data seed

The study is ONE run first (`study_i0_d0.json`); the other two files are optional, for when a claim needs the seed noise. All three use
the WSD schedule (`"schedule": "wsd", "decay_frac": 0.2`), so the end of the run is decayed.

`seed` sets the starting weights; the optional `data_seed` (in the settings, default: the same as `seed`) sets the order of the
training data. Both are saved in the checkpoint, so a resume with either changed is refused. The three runs:

| run | init seed | data seed |
|---|---|---|
| `study_i0_d0.json` | 0 | 0 |
| `study_i0_d1.json` | 0 | 1 |
| `study_i1_d0.json` | 1 | 0 |

If the other runs are made: run 1 vs run 2 (same starting weights, other data order) isolates the effect of the data order. Run 1 vs run 3 (other starting
weights, same data order) isolates the effect of the initial weights. `plot.py` shows the mean, the min-max band and every run.

## Decay branches

The 8M and 32M checkpoints are taken at peak learning rate, so they are not finished models. `branch_decay.py` continues one from its
checkpoint (model, optimizers, scaler, random state, data position) on the same data with a linear decay to `min_lr_frac` x peak over
25% more steps: 1,221 steps (10.0M tokens) from the 8M one, 4,882 steps (40.0M tokens) from the 32M one. The checkpoint is only read.
SFT starts from these branches and from the end of the study (already decayed).

```
uv run --no-sync python -m learning_dynamics.branch_decay --settings learning_dynamics/study_i0_d0.json --checkpoint runs/dynamics_i0_d0/pretrain/step_000977.pt --out runs/dynamics_i0_d0_branch_8M
```

## Data

`split.py` sets aside 19% of the TinyStories training stories (about 400k, about 80M tokens) for a later experiment. A story
is reserved if bytes 8-16 of sha256(text), mod 100, are below 19: the rule needs only the text, so it is the same in any
order, on any machine, and is independent of the existing validation rule (`data_loader.is_val`, 1 story in 100). Validation
is that existing rule: those stories are never trained on. The study trains on the rest, through `skip` in the settings.

The study trains on deduplicated, cleaned text (see `data_check/REPORT.md`): `data_check/dedup_files.py` writes the
four train files again with only the first copy of each exact duplicate (text unchanged), `transform` is
`data_check.hooks:clean` (`clean_story`), and `skip` is `data_check.hooks:drop_bad_or_reserved`: it drops the reserved stories and
the ones `keep_story` rejects. The validation rule and the reserved rule look at the RAW text, so they pick the same stories
as for raw data. Cleaning changes about a third of the stories, so a rule that saw the cleaned text would reserve different
ones (2,315 of the 3,774 reserved stories in the first 20,000 differed); `drop_bad_or_reserved.on_raw = True` makes
`data_loader.py` and `score.py` give it the raw text. `score.py` needs `--skip data_check.hooks:drop_bad_or_reserved --transform data_check.hooks:clean`
(the notebook passes them).

**Peak learning rate: not final.** `peak_lr` in the three `study_*.json` files (0.003) is a placeholder. Set it in all three from the
learning-rate sweep (`ablations/`) before starting the study.

## What each measure tests (`measures.py`; all are small functions)

| Measure | What it is |
|---|---|
| `zorro` | Zorro (Huebner et al. 2021, the BabyBERTa paper): 23 paradigms x 2000 pairs written with child-directed vocabulary. Accuracy = pairs where the grammatical sentence has the higher total log-probability. `--pairs-per N` uses N pairs per paradigm. BLiMP is not used. |
| `frequency_loss` | Validation loss per token, split into common / medium / rare tokens (the first 80% / next 15% / last 5% of training tokens, from a count over 3,000 training stories). Words come first, rare words last. |
| `copying` | 300 random token sequences of length 50, shown twice in a row. Loss on the first copy (nothing to use) and the second (everything to copy). A sudden drop of the second marks induction heads. |
| `pronoun` | A name (Lily, Tom, ...), an intro sentence, 0 to 3 neutral sentences, then "She" vs "He". Accuracy per distance: does the model keep track across sentences? |
| `capitals` | 60 names that never occur in TinyStories (Delhi, Kabir, ...; checked against `data/tinystories_words.json`) written with and without a capital, in name-cued templates ("She had a new friend. Her name was ___.") and plain ones. Controls: names TinyStories has (Lily vs lily), and common nouns (dog vs Dog, where lower case should win). Accuracy per group and cue. |
| `samples` | Five fixed openings, 80 new tokens each, greedy and at temperature 0.8 (fixed seed), for every checkpoint. |

All sentences are scored the way the model saw stories in training: the end-of-document id first, then the sentence.

## Commands

```
uv run --no-sync python -m learning_dynamics.fetch_data      # Zorro into data/ (once)
uv run --no-sync python -m learning_dynamics.words           # word counts of the local TinyStories (once, about 1 minute)
uv run --no-sync python -m learning_dynamics.split           # the reserved share, measured
uv run --no-sync python run.py --settings learning_dynamics/study_i0_d0.json   # train one run (also _i0_d1, _i1_d0); on a GPU, not a laptop
uv run --no-sync python -m learning_dynamics.score --run runs/dynamics_i0_d0 [--pairs-per 100] [--device cuda]
uv run --no-sync python -m learning_dynamics.plot --run runs/dynamics_i0_d0 runs/dynamics_i0_d1 runs/dynamics_i1_d0
uv run --no-sync python -m learning_dynamics.test_dynamics
```

`score.py` writes `RUN/dynamics.jsonl` (one row per checkpoint per measure) and skips what is already there, so it can be
stopped and restarted, or run again later with new measures. `plot.py` writes `plots/`: one figure per measure,
`zorro_grid.png` (by phenomenon), `runs_compared.png` (one colour per run, labelled by both seeds), `samples.txt` (by
checkpoint) and `tokens_to_90.txt`: per curve, the first checkpoint at 90% of its final score for each run, and the range. For
losses it is 90% of the way from the first loss to the final one. A Zorro paradigm whose final accuracy is 55% or less is
shown as "-" (not learned).

`colab_study.ipynb` does it all on Colab or Kaggle: setup as in `colab/train_on_colab.ipynb`, an optional speed check
(one run alone, then two at once on the same GPU), the three runs (`RUNS_AT_ONCE`, and `GPUS = [0, 1]` for Kaggle's two
GPUs, one process per GPU), scoring, plots, and every result file copied one by one (no zips) to one Drive folder per run.
The learning_dynamics folder has to be pushed to GitHub before the notebook can clone it.

## Cost (estimates, not measured on a GPU)

- Training: 160M tokens at about 60,000 tokens/s is about 45 minutes per run on a T4, so about 2.25 hours for three runs
  in a row. Two at once on one GPU is faster in total only if the GPU is not already full: the speed check in the notebook
  measures it; do not count on it.
- Disk: each checkpoint is about 66 MB (weights and optimizer state; measured). 24 `step_*.pt` plus `latest.pt` is about 1.6 GB
  per run, about 5 GB for three.
- Scoring: see the report for the laptop time of the tiny test model; on a T4, probably well under a minute per checkpoint.
