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
