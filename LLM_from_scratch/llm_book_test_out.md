# Test-out: Build a Large Language Model (From Scratch)

## 1. Purpose

- This test decides, chapter by chapter, which parts of the book you can skip. The bar is knowing all the useful material in the LLM book well.
- It tests the two skills that matter when AI writes most of the code: writing the parts that carry the ideas, and spotting silent bugs in ML code you didn't write.
- If everything core passes, you skip the book.

## 2. Rules

- **Hand-write parts:**
  - No AI (editor autocomplete off: Copilot, Cursor Tab, etc.), no book, no book repo, no old code of your own.
  - PyTorch / tiktoken API docs are allowed.
  - Around the hand-written parts, AI may write the boilerplate: imports, config dicts, test scripts, loading data files, and training-loop scaffolding (except where that scaffolding is a bug hunt). Note in the log what AI wrote.
- **Bug hunts:**
  - When you reach one, ask Claude for the file. It is working, plausible-looking code with 6-10 planted bugs, mostly silent ones (it runs and the loss goes down, but something is wrong). You aren't told how many there are.
  - Read it first, and write down every suspected bug (line number and why) before running anything.
  - After that you may run and debug. Note which bugs you found only by running.
- Hugging Face `transformers` is allowed only as a reference oracle in item 5.
- Keep a log for each item:
  - Start and end time.
  - Each stuck point or lookup: what it was, and whether it was an API lookup or a concept gap.
  - Bugs and how you found them.
- Being honest in the log matters more than passing.

## 3. Setup

```bash
uv init --bare
uv add torch tiktoken numpy matplotlib transformers
```

`uv add` creates `.venv` and records the dependencies in `pyproject.toml` and `uv.lock`. Run scripts with `uv run python item1.py`, or activate the environment once with `source .venv/bin/activate`.

Data:

- Item 4: any short public-domain text (the book uses the short story "The Verdict").
- Item 6: the UCI SMS Spam Collection.
- Item 7: any small Alpaca-style instruction JSON (the book uses about 1.1k examples).

## 4. Items

| # | Item | Chapter | Tier | Mode | Target time |
|---|------|---------|------|------|-------------|
| 1 | Data pipeline | ch2 | Core | Done | - |
| 2 | Causal multi-head attention | ch3 | Core | Done: Shaky | 20 min |
| 3 | GPT-2 124M model | ch4 | Core | Hand-write | 30 min |
| 4 | Pretraining loop + sampling | ch5 | Core | Both | 45 min |
| 5 | Load OpenAI GPT-2 weights | ch5 | Core | Bug hunt | 45 min |
| 6 | Classification fine-tuning | ch6 | Secondary | Hand-write | 30 min |
| 7 | Instruction fine-tuning | ch7 | Core | Hand-write | 45 min |
| 8 | Training-loop extras | appendix D | Secondary | Bug hunt | 15 min |
| 9 | LoRA | appendix E | Secondary | Hand-write | 30 min |

Core = 1, 2, 3, 4, 5, 7. Secondary = 6, 8, 9.

### Item 1: Data pipeline (ch2, Core, done)

Graded **Pass on concept**, with the plumbing skipped by choice. Your loader returned (input, last token), which still holds the full shifted target, and you meant to build that target in the training loop. That was a muddled design, not a concept gap. Nothing to do here; item 4's loss function is where the shift gets tested.

### Item 2: Causal multi-head attention (ch3, Core, Hand-write, 20 min)

Hand-write:

- The whole `MultiHeadAttention(d_in, d_out, context_length, dropout, num_heads, qkv_bias=False)` class.
- Q/K/V projections, head split and merge, scaled scores, causal mask as a buffer, softmax, dropout on the attention weights, output projection.
- Do not use `nn.MultiheadAttention` or `F.scaled_dot_product_attention`.

Done when:

- Output shape is `(B, T, d_out)`.
- It works for `T < context_length`.
- It asserts `d_out % num_heads == 0`.
- Attention-weight rows sum to 1.
- Causality test: in eval mode, change the inputs at positions `>= k`; the outputs at positions `< k` are unchanged (`torch.allclose`).

**Result (2026-12-04): Shaky.** Code: `MHA/mha_manual.py`, checks: `MHA/test_mha.py`.

- The first submission failed the causality check. It had two concept bugs:
  - It applied the weights transposed (`Aᵀ @ V`), so every position read from the future.
  - It scaled the scores by `√d_out` instead of `√head_dim`.
- Concept lookups:
  - Dropout goes after the softmax.
  - The `√d_k` variance math.
  - Slicing the mask buffer to `[:T, :T]`. Claude wrote that edit.
- Time: about 40 min against a 20 min target.
- After the fixes, it passes all 8 checks, and matches PyTorch's SDPA to 6e-8.
- What happens next is in section 8: Claude teaches ch3, then you do a cold rewrite.

### Item 3: GPT-2 124M model (ch4, Core, Hand-write, 30 min)

Hand-write:

- `LayerNorm` (scale + shift, eps, biased variance).
- `GELU` (tanh approximation).
- `FeedForward` with 4x expansion.
- `TransformerBlock`: pre-LN, dropout before each residual add.
- `GPTModel`: token + position embeddings, embedding dropout, blocks, final norm, `out_head` with `bias=False`.
- The config dict may be AI-written (`vocab_size` 50257, `context_length` 1024, `emb_dim` 768, `n_heads` 12, `n_layers` 12, `drop_rate` 0.1, `qkv_bias` False).

Done when:

- Total parameter count is exactly 163,009,536, and 124,412,160 without the `out_head` (weight tying).
- Logits have shape `(B, T, 50257)`.
- The model-level causality test passes.
- You compute the fp32 size in MB.

### Item 4: Pretraining loop + sampling (ch5, Core, Both, 45 min)

Hand-write:

- The loss function, including the shift (from a `(B, L+1)` batch of slices, or from x/y pairs), with cross-entropy over every position.
- `generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None)` with context cropping.

Bug hunt:

- Claude's training + evaluation loop: train/val loss, AdamW, periodic eval, checkpoint save/reload.

Done when:

- Initial loss is about ln(50257) ≈ 10.8 (within about 1).
- The model overfits the small text, and you can explain the train/val gap.
- You report perplexity.
- Greedy decoding is deterministic.
- `top_k=1` with `temperature>0` matches greedy.
- With `top_k=k`, every sampled token is among the top k.
- Every planted bug in the loop is found.

### Item 5: Load OpenAI GPT-2 weights (ch5, Core, Bug hunt, 45 min)

Bug hunt:

- Claude writes code that maps Hugging Face `gpt2` weights onto *your* item-3 model (`qkv_bias=True`, `out_head` tied to `wte`), with planted bugs in the mapping (Conv1D transposes, the `c_attn` split, and so on).
- Find them, fix them, and be able to explain each mapping step.

Done when:

- In eval mode, your logits match HF `GPT2LMHeadModel` on a prompt of a few dozen tokens with a batch of at least 2.
- You report the actual max abs diff, not just pass/fail. A correct implementation is far below 1e-3, typically around 1e-4 or smaller in fp32. A diff approaching 1e-3 means a subtle mismatch (for example exact GELU instead of tanh, or a wrong LayerNorm eps).
- The greedy continuation is coherent English.
- You add a short "What this does and doesn't verify" note:
  - Matching logits is strong evidence that the item 2-3 code computes the same function as GPT-2 in eval mode, because pretrained weights can't adapt around a bug the way training can.
  - It does not test dropout or train-mode behaviour, or positions beyond the prompt length. The causality test and item 4's training run cover those.

### Item 6: Classification fine-tuning (ch6, Secondary, Hand-write, 30 min)

Hand-write:

- Swapping `out_head` for `Linear(768, 2)`.
- The freezing: everything except the last block, the final norm and the head.
- The last-token logits, used in both the loss and the accuracy.
- The dataset prep (SMS spam, balancing, padding) and the training loop may be AI-written or reused.

Done when:

- Test accuracy is > 90%.
- You can explain why the last token is used and why layers are frozen.

### Item 7: Instruction fine-tuning (ch7, Core, Hand-write, 45 min)

Hand-write:

- The collate function: pad with 50256, shift inputs/targets, set padding targets to -100 except the first end-of-text token, optional `allowed_max_length` truncation.
- The variant that also masks the prompt tokens.
- Prompt formatting and the training run may be AI-written or reused.

Done when:

- A hand-made batch of 3 examples of different lengths prints the expected inputs/targets.
- The loss decreases.
- Responses on held-out instructions follow the format.
- You can explain why -100 (`ignore_index`), why one end-of-text token is kept, and what masking the prompt changes.

### Item 8: Training-loop extras (appendix D, Secondary, Bug hunt, 15 min)

Bug hunt:

- Claude's loop with linear warmup, cosine decay to a minimum LR, and global-norm gradient clipping.

Done when:

- Every planted bug is found.
- You plot or print the corrected LR schedule.

### Item 9: LoRA (appendix E, Secondary, Hand-write, 30 min)

Hand-write:

- `LoRALayer`: A random, B zeros, alpha scaling. State whether you scale by `alpha` or `alpha/rank`.
- `LinearWithLoRA`.
- The function that replaces every `nn.Linear` may be AI-written.

Done when:

- Right after wrapping, outputs are identical to the original model.
- You report trainable vs total parameters.
- You apply it to item 6 or 7 and compare to full fine-tuning.
- You can explain how to merge LoRA into the base weights for inference.

## 5. Concept questions

Answer closed-book, 2-4 sentences each, in a file `concept_answers.md`.

1. Why BPE rather than word-level tokens, and how does it handle unseen words?
2. Why are attention scores scaled by sqrt(d_k)?
3. Why mask with -inf before softmax instead of zeroing weights after it?
4. Where is dropout applied in GPT-2, and is it active at inference?
5. Pre-LN vs post-LN: what changes, and why does pre-LN train more stably?
6. What problem do residual connections solve?
7. What does weight tying save, and what does it cost?
8. What does temperature do mathematically? What happens as T→0 and T→∞?
9. Why does classification use the last token's output?
10. Train loss goes down while val loss goes up on a small corpus: why, and what would you change?
11. In instruction fine-tuning, what changes when prompt tokens are masked from the loss?
12. LoRA: what does the rank control, and why is B initialized to zero?

## 6. Grading

Claude grades each item from your code, the log, your bug lists and the answers.

- **Hand-write:**
  - **Pass:** works, meets every check, lookups were API-only, done in at most about 1.5x the target time.
  - **Shaky:** needed a concept lookup, or has a concept bug (API and syntax errors don't count).
  - **Fail:** incomplete, or the checks fail.
- **Bug hunt:**
  - **Pass:** every planted bug found by reading, before running.
  - **Shaky:** some found only by running and debugging, or one or two missed.
  - **Fail:** three or more missed.
- **Whole book:** skip it if every Core item is Pass and at most one Secondary item is Shaky. Otherwise read only the chapters or sections graded Shaky or Fail.
- Item 1 is already Pass on concept.

## 7. What to bring back

- Your code (one folder per item).
- The log.
- Your bug lists from before you ran anything.
- `concept_answers.md`.

## 8. Next session: 2026-12-05

You chose to have Claude teach ch3 rather than read it. The teaching covers everything the book treats as crucial, not only the gaps item 2 exposed.

### Step 1: Claude teaches ch3 (about 1 hour)

First, Claude builds a checklist of concepts from the book's ch3 content (the public `rasbt/LLMs-from-scratch` ch03 notebook, or the book itself if you have it handy). Claude goes through every item on it. Items you already know get a quick check question and nothing more. Expected items:

- **Why attention:**
  - The problem with modeling long sequences: RNN encoder-decoders squeeze the whole input into one hidden state.
  - Bahdanau attention as the fix.
  - Self-attention compared with cross-attention.
- **Simple self-attention without trainable weights:**
  - Context vectors.
  - Dot product as similarity.
  - Softmax normalization, including why the naive softmax is numerically unstable.
- **Self-attention with trainable weights:**
  - Why the projections are called query, key and value.
  - Scaled dot-product attention and the `√d_k` variance derivation, with a plot of softmax saturation.
  - The book's `nn.Parameter` version compared with its `nn.Linear` version.
- **Causal attention:**
  - Masking after the softmax and renormalizing, compared with the `-inf` trick, and why the two are equivalent.
  - Information leakage.
  - Why `A @ V` and not `Aᵀ @ V`.
  - The mask as a buffer, sliced to `[:T, :T]`.
- **Dropout on the attention weights:**
  - Where it goes.
  - Why the `1/(1-p)` rescaling keeps the sum right only on average.
- **Multi-head attention:**
  - Stacking single heads, compared with splitting one set of weights into heads.
  - The batched matmul.
  - What the output projection mixes.
  - GPT-2's 12 heads of size 64.

Claude asks you to predict outcomes before showing them, and gives you small experiments to run.

### Step 2: Closed-book concept questions (about 10 min)

Answer questions 2, 3 and 4 from section 5 in `concept_answers.md`.

### Step 3: Cold rewrite of item 2 (20 min, timed)

- Start from a blank file, with no notes and no AI.
- Then run `MHA/test_mha.py`. It must pass 8/8.
- Log the time and every lookup.

### Step 4: Skim the book, ch3 sections 3.4-3.6 (20-30 min)

This is a final check for anything the teaching missed, and a look at the book's conventions that items 3-7 build on. Anything new it turns up gets covered on the spot.

### Step 5: Build past the book

Add each piece to your own class, with a test for each:

- **KV cache:** generate text without recomputing attention over the prefix.
- **Grouped-query attention (GQA):** query heads share K/V heads, which shrinks the cache.
- **RoPE:** rotary position embeddings in place of learned absolute ones.
- **QK-norm:** normalize Q and K before the dot product.
- Optional: sliding-window attention.

These are what attention in current open models (for example Qwen3) uses.

### Step 6: Item 3, the GPT-2 124M model

Do this the same day, or the next day if step 5 runs long.
