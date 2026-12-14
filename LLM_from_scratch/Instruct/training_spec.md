# Spec: instruction fine-tuning loop

Written by Claude in the [spec format](../spec_format.md), for you to review. Your earlier draft is in git (commit 7265062).

## 1. Goal

Fine-tune GPT-2 124M so that it answers instructions it hasn't seen and stops when it's done. The run must leave behind the best model and the numbers that show it improved.

## 2. Given

From `instruct_setup.py`:

- `make_loaders(quick)` returns `train_loader, val_loader, test_entries`. A batch is `(inputs, targets)`, both int64, shape `(B, T)`, on the CPU. T and the number of counted targets change from batch to batch.
- **Targets are already shifted:** `targets[b, t]` is the token after `inputs[b, t]`. Prompt and padding positions are -100. A target that isn't -100 is a **counted target**.
- `load_splits()` returns the raw `train, val, test` examples.
- `load_model(quick)` returns `model, device`. `model(inputs)` returns logits, shape `(B, T, 50257)`. Dropout is 0.1.
- `print_samples(model, entries, device)` prints the model's answers.

## 3. Interface

In `train_instruct.py`:

**`evaluate(model, loader, device)`**
- Returns the loss over everything in `loader`, as a Python float.
- Changes nothing.

**`train(model, train_loader, val_loader, device, epochs, lr, eval_every, out_dir, sample_entries=(), eval_batches=7)`**
- Returns the history: a list of records `{"step", "train_loss", "val_loss"}`.
- Changes the model's weights. When it returns, the model has the **last** weights, not the best.
- Writes `best.pt` and `history.jsonl` in `out_dir`, replacing any from an earlier run.

**`train(..., micro_batch=None)`**: gradient accumulation, to fit a batch in memory (rules 26-29). `--micro-batch N` on the script.

**The script** trains, saves a graph of both losses as `loss.png`, loads `best.pt` back, then prints answers to 3 test instructions.

| Setting | Real run | `--quick` |
|---|---|---|
| Optimizer | AdamW, weight decay 0.1 | same |
| Learning rate | 5e-5 | 1e-3 |
| Epochs | 2 (228 steps) | 2 (16 steps) |
| `eval_every` | 20 steps | 5 steps |
| `out_dir` | `runs/gpt2` | `runs/quick` |

## 4. Rules

**Loss**
1. Loss is cross-entropy on the logits, averaged over counted targets only. The targets are not shifted again.
2. `evaluate` averages over all counted targets in the loader, not over batches. The same examples give the same loss at any batch size, to within 1e-3.

**Training**

3. One step is one batch and one weight update, using only that batch's gradients.
4. Dropout is on for every training step, including the first one after an evaluation or a sample.
5. If a batch's loss is NaN or infinite, stop with an error that names the step, before updating the weights.

**Measuring**

6. Dropout is off during `evaluate`, and no gradients are computed. Afterwards the model is in the mode it was in before.
7. A record is made at step 0 (before any update), every `eval_every` steps, and after the last step. No step is recorded twice.
8. `train_loss` is `evaluate` on the same `eval_batches` training batches at every record, so it can be compared with `val_loss`: dropout is off for both, and both use the same weights.
9. Each record is printed and added to `history.jsonl` when it is made, so an interrupted run keeps its numbers.
10. At each record, the model's answers to `sample_entries` are printed. The script uses 2 validation examples. Test examples are used only after training.

**Saving**

11. `best.pt` holds the weights, step and validation loss of the record with the lowest validation loss so far. Loading it and running `evaluate` gives that loss again.
12. If the run is interrupted at any moment, even during a save, a complete `best.pt` from the best finished save is still there.

**Repeating a run**

13. The script sets a random seed before it builds the loaders and the model. Two `--quick` runs of the same code print exactly the same numbers.

**Accumulation** (written by Claude for you to review; numbered after the tracker rules so the numbers above stay)

26. `micro_batch=None` is today's behaviour exactly: the same history and weights as before the parameter existed.
27. With `micro_batch=m`, one loader batch is still one step: its B rows are run in chunks of at most m rows, and there is exactly one optimizer step per loader batch. Steps, `eval_every` and records count loader batches.
28. The accumulated gradient equals the full-batch mean gradient: every chunk's summed loss is divided by the number of counted targets of the **whole** batch (not of the chunk), then back-propagated. Dividing by the chunk's own count, or averaging chunk means, is wrong when chunks have different counts. With dropout off the gradient matches the full-batch one to rtol 1e-5.
29. Trailing columns that are padding in every row of a chunk (input 50256 and target -100) may be cut: they change neither the loss nor the gradient. The NaN/infinite check (rule 5) applies to the whole batch's loss (sum of the chunk losses / counted targets), before the weights change.

## 5. Out of scope

- Resuming an interrupted run. It's only 228 steps, so start again.
- Learning-rate schedules and gradient clipping (item 8).
- LoRA (item 9).
- Scoring the answers automatically. You read them.

## 6. Done when

- The tests for the rules above pass, on the tiny model.
- **It can memorise:** trained 100 times on one batch at learning rate 1e-3, the tiny model's loss on that batch falls below 0.1.
- `--quick` runs to the end, and validation loss is lower at the end than at step 0.
- **In the real run,** the best validation loss is lower than at step 0, and the answers to the 3 test instructions follow the format and stop by themselves.

---

# Spec: look-inside tracker (lean)

Written by Claude for you to review, in the [spec format](../spec_format.md). Rules continue the numbering above (26-29 are the accumulation rules; the old tracker's rules 14-25 and 30 are gone with the old tracker).

## 1. Goal

While the instruction fine-tuning runs, record how attention piles onto the first tokens, how big the residual stream is after each block, and how large the gradient is relative to the weights, at every record. Opt-in, read-only, and nothing else is computed.

## 2. Given

- `train()` calls `on_record(model, step)` at step 0, every `eval_every` steps and after the last step, after `optimizer.step()` and before the next `zero_grad()`. So `p.grad` is the last training step's gradient (with `--micro-batch`, the accumulated full-batch one), and the weights are already updated.
- `W_q`, `W_k`, `W_v` of `blocks[l].attn` are `(768, 768)` for GPT-2 (heads 12 x 64, head h = output rows 64h..64h+63); the FFN is `blocks[l].FFN.scale_up` (768->3072) and `scale_down` (3072->768). Attention weights come out of `attn.dropout`.
- `look_inside.ipynb`'s `first_k_tokens_share` defines a share: attention on keys `0..k-1`, averaged over the queries `t >= T//2`.

## 3. Interface

**`make_tracker(quick, out_dir, device, strict=False)`** returns a tracker, called as `tracker(model, step)`, writing `out_dir/inside/record_{step:04d}.pt` (dict of CPU tensors; keys and shapes in the `track_inside.py` docstring) and one line per record in `summary.jsonl` (per-layer means). With `strict=False` a failure inside the tracker prints a traceback and training goes on.

Probe sets (fixed, each sequence alone, no padding, eval mode, `no_grad`): `instruct_` = first 8 validation examples with end-of-text; `prose_` = 8 windows of 100 tokens of `the-verdict.txt` (offsets from `random.Random(0)`); `random_` = 8 sequences of 100 ids from `torch.Generator().manual_seed(i)`.

Per probe set: share on keys 0-3 `(P, L, H, 4)`; attention on token 0 against the query position `(P, L, H, Tmax)`, NaN past the sequence; block output norm at position 0 `(P, L)`, and mean and variance over positions 1.. `(P, L)` each. Once per record: gradient/weight ratio of `W_q`, `W_k`, `W_v` per head `(L, H)` with per-layer mean and variance over heads, and of the two FFN matrices (whole matrix, plus mean and variance of the per-output-row ratio) `(L,)`. Also `step` and `seconds`.

## 4. Rules

31. **No extra work.** 24 forward passes, no backward pass, no copy of the weights in RAM or on disk, nothing saved that is not listed. Old `last_weights.pt` / `start_weights.pt` in `inside/` are deleted at step 0.
32. **Training is unchanged.** With and without the tracker, `train()` on the same seed gives identical history (`==`) and final weights (`torch.equal`), also with `--micro-batch 2`.
33. **Per call:** no global RNG is used, no weight changes, every `.grad` is bit-identical afterwards (a `None` stays `None`; none is zeroed or created), the model's mode (and every submodule's) is restored, and every hook is removed, also if a forward raises.
34. **The ratio** is `||g|| / ||w||` with `g = p.grad` (the training step's) and `w` the weight matrix after the update (no bias), per head over its 64 output rows for `W_q/k/v`. Variances are population variances (divide by n). At step 0, and wherever `.grad` is `None`, the gradient keys are NaN. fp32 only (mps has no float64).
35. **The share** is `first_k_tokens_share`'s: mean over queries `t >= T//2` of the attention on keys 0..3, per sequence. Attention rows sum to 1 (asserted); shares are in [0, 1].
36. **The block output norm** is the L2 norm over the embedding dimension of the residual stream after each block, per position; position 0 is kept apart from positions 1..T-1.
37. **Output:** one record file per history step and one summary line per record; at step 0, files of an earlier run are deleted first. The wall-clock seconds of the call are recorded.

## 5. Out of scope

- Anything not listed above: no entropy, no attention to self or previous token, no bias cosines, no update or drift against earlier weights, no blocking of attention to token 0, no extra gradient pass.
- Changing what training does, real-time plotting (`over_training.ipynb` plots afterwards), resuming, measuring on test examples.

## 6. Done when

- `test_track.py` passes on the tiny model: identical training with and without `--micro-batch 2` (T1), keys, shapes and shares (T2), no side effects (T3), a head of `W_q` and the FFN ratios equal a hand computation (T4), old files removed and step 0 gradient keys NaN (T5).
- `test_train.py` still passes.
- `--quick --track --micro-batch 2` runs to the end and writes `inside/`; one call works on mps.
- **In the real run,** `--track` writes a record at every history step, and its `history.jsonl` matches an untracked run with the same seed.
