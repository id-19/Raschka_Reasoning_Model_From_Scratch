# Training loop: brief and spec

Part A is the brief, written by Claude: the goal and the constraints. Part B is yours: the spec for the loop.

Order of work:

1. You write Part B.
2. Claude reviews it and tells you what is wrong, vague or missing, and why it matters.
3. You revise it until Claude says it is correct and complete. Then Claude writes the tests.
4. You write the loop in `train_instruct.py`.

## Part A: the brief

**Goal:** fine-tune GPT-2 124M so that it answers instructions it hasn't seen, in the right format, and stops when it's done.

**What you're given** (`instruct_setup.py`):

- `train_loader` and `val_loader`. Each batch is `(inputs, targets)`, both `(B, T)`, on the CPU. T changes from batch to batch, and so does the number of targets that aren't -100.
- `model` and the `device` it is on. Dropout is 0.1. `model(inputs)` returns logits of shape `(B, T, 50257)`.
- `print_samples`, for reading the model's answers.
- `--quick`: 32 examples and a tiny untrained model on the CPU, for debugging.

**Constraints:**

- It runs on your Mac. About 7.8 GB of disk was free on 2026-12-12. The model is about 0.5 GB in fp32, and AdamW's state is about twice that.
- The run may be interrupted.
- The test examples are for the end only.

**The run is a success when:**

- You can show from recorded numbers, not from impressions, that the model got better on data it wasn't trained on.
- You can say at which step it was best, and you still have that model.
- The answers to test instructions follow the format and end by themselves.

## Part B: your spec

### How to write it

A spec says what must be true, not how to code it. Someone else should be able to write the loop from it, and a tester should be able to prove them wrong.

Two versions of one line from the `generate` spec:

- Vague: "supports top-k sampling".
- Testable: "with `top_k=k`, every token outside the k most likely has chance exactly 0".

For each line you write, ask: what test would fail if this were wrong? If you can't name one, the line is too vague.

### 1. Interface

Which functions are there? What does each one take and return?
1. The dataloader, calling .next() on this, or iterating on some given list of batches with a for loop....should give batches of shape (B,T) for both inputs and targets...where T varies only across batch, not inside a single batch + T <= context_length. The batches are padded with padding tokens to make them rectangular, and the targets are set to a given ignore_index token when the target is part of the prompt, or when the input sequence includes padding tokens.
2. The model, on calling it like model(batch_input), returns a (B,T, vocab_size) tensor.
3. The loss function calculates cross entropy loss only at the time steps where either EOS or a valid token of the response is being calculated i.e. ignores all targets set to ignore_index in the loss calculation.

### 2. Training

What must be true of every training step? Which settings do you choose (optimizer, learning rate, epochs), and why those?
Every training step must see a decrease in training loss, it will have an optimizer step on the calculated loss.

### 3. Measuring

What do you measure, on which data, and how often? What makes two of your numbers comparable?

### 4. Saving

What do you save, and when? What can you do with the file afterwards?

### 5. What could go wrong

List the silent failures: the loop runs, the loss goes down, and the result is still wrong. Which line of your spec rules out each one?

### 6. Out of scope

What are you deliberately leaving out?
