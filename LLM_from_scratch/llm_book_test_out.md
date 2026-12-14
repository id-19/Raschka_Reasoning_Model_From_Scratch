# Test-out: Build a Large Language Model (From Scratch)

## 0. Where you are (2026-12-14)

- **Now (2026-12-15): Phase B, step 6 (data pipeline), hybrid first.** Phase A ended after S2 at your request (2026-12-15 01:42): S3-S5 and the final check are dropped. At 01:45 you chose to go straight to the KDA + GQA hybrid; vanilla is now its all-softmax baseline in the same codebase. Plan: `pretrain_plan.md`, Phase B.
- Then: Phase B steps 7-10 (model, Muon and loop, sampling, runs). The book has no final grade; the per-item grades stand.
- Grades so far: items 1 and 2 Pass; items 3, 4, 5 and 7 Shaky (7 provisional); item 6 waived; item 8 Fail (first attempt); item 8 redo Fail (4 of 6 found; 2 off-syllabus bugs revealed), item 9 Shaky.
- After the book: `pretrain_plan.md` Phases B-E (vanilla local run vs llama2.c, Muon, KDA + GQA hybrid, Colab/Modal, the exam).
- Parked: the lean tracker (`Instruct/track_inside.py`, not yet run on GPT-2), the attention-sink comparison (`Instruct/sink_vs_paper.md`), the Colab bundle in Drive folder LLM_from_scratch_colab.
- Open: the spec bug hunt (`Pretrain/data_spec_faulty.md`); concept question 10 (item 4's train/val gap).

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
- Item 6 (waived): the UCI SMS Spam Collection, removed from the repo (last in commit `7ff90f9`).
- Item 7: any small Alpaca-style instruction JSON (the book uses about 1.1k examples).

## 4. Items

| # | Item | Chapter | Tier | Mode | Target time |
|---|------|---------|------|------|-------------|
| 1 | Data pipeline | ch2 | Core | Done | - |
| 2 | Causal multi-head attention | ch3 | Core | Done: Pass (cold rewrite) | 20 min |
| 3 | GPT-2 124M model | ch4 | Core | Done: Shaky (cold attempt) | 30 min |
| 4 | Pretraining loop + sampling | ch5 | Core | Done: Shaky (hand-write part); all 8 bugs fixed | 45 min |
| 5 | Load OpenAI GPT-2 weights | ch5 | Core | Done: Shaky; all 7 bugs fixed | 45 min |
| 6 | Classification fine-tuning | ch6 | Secondary | Waived | 30 min |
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

**Final result (2026-12-08): Pass**, on the cold rewrite in `MHA/mha_cold.py`: 8/8, at most 18 min, no lookups. You wrote `forward`; Claude wrote the scaffold (imports, the original `__init__`, `main`).

**First attempt (2026-12-04): Shaky.** Code: `MHA/mha_manual.py`, checks: `MHA/test_mha.py`.

- The first submission failed the causality check. It had two concept bugs:
  - It applied the weights transposed (`Aᵀ @ V`), so every position read from the future.
  - It scaled the scores by `√d_out` instead of `√head_dim`.
- Concept lookups:
  - Dropout goes after the softmax.
  - The `√d_k` variance math.
  - Slicing the mask buffer to `[:T, :T]`. Claude wrote that edit.
- Time: about 40 min against a 20 min target.
- After the fixes, it passes all 8 checks, and matches PyTorch's SDPA to 6e-8.
- What happened next is in section 8: Claude taught ch3, then you did the cold rewrite.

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

**Result (2026-12-10): Shaky.** Code: `GPT2/gpt2_model.py`, checks: `GPT2/test_gpt2.py` (15/15 after fixes).

- Cold attempt, about 02:07 to 03:05: about 58 min against a 30 min target (Pass needs at most 45).
- AI wrote: imports, the config dict and its `Config` attribute-access wrapper, signatures, spec comments, `__main__`, the test file, and the `mha_cold` import path fix.
- Lookups:
  - API: the GELU tanh formula (then used `nn.GELU(approximate="tanh")` instead of writing it out); why `nn.Embedding` threw on token IDs (index range).
  - Concept: whether GPT-2's position embeddings are learned or fixed sin/cos (learned).
- Bugs on first submission (11/12 on the first tests; 3 more checks were added after reading the code, 11/15):
  - LayerNorm used `torch.std` (unbiased, d-1) and added eps to the std instead of inside the sqrt. Detail-level: you knew the stats are computed from the data and scale/shift are learned.
  - FeedForward applied a second GELU after the down-projection. **Structural and silent:** the branch could never write values below -0.17 to the residual stream; counts and loss looked fine.
  - No dropout on the branch outputs before the residual adds (you thought the attention-weight dropout covered it).
  - An extra per-block out-projection, found from the parameter count (the gap was exactly 12 x 768 x 768), not from knowing the structure.
  - fp32 size: given in chat (params x 4 / 2^20), not in code.
- All fixed by you; 15/15. Your disagreement with the grade, noted: much of this is GPT-2 recall rather than concept. Agreed for the GELU constant, eps value and pos-emb choice; the extra GELU and the missing branch dropout are the silent-bug kind the test exists for, and item 5's exact weight match depends on all of it.
- Review done in chat (ch4 graded Shaky): FFN shape and why it ends linear, the three dropout places, pre-LN block layout, learned position table, LayerNorm (biased variance, eps inside the sqrt).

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

**Log (kept by Claude from 2026-12-10, at your request).** Code: `Pretrain/pretrain.py`, checks: `Pretrain/test_pretrain.py` (14 checks).

- Start: not recorded. Scaffold ready about 13:50; first question 14:01.
- AI wrote: imports, tokenizer helpers, signatures, the spec docstrings (the `calc_loss_batch` one was expanded at 14:01 because the first stub didn't explain the task), `__main__`, the test file.
- `calc_loss_batch`:
  - 14:02, clarification: what L is (the training sequence length). Spec wording, not a lookup.
  - 14:03, concept lookup (minor): confirmed the cross-entropy formula, −log p(correct), averaged. You had the form; asked to confirm it.
  - 14:15, first version: 21.2 at init instead of 10.8. You asked Claude to check. Bugs found by Claude:
    - `probs[:, i, targets]` mixed a slice with an index tensor, which took a B×B grid of (row, target) pairs instead of B matched pairs. API (indexing semantics).
    - Divided by B×(L+1) (`batch.numel()`) instead of B×L predictions. Detail-level.
    - Returned shape `(1,)`, not a scalar. API.
  - 14:20-14:25, API lookup: removing the loop. Needed a full walk-through of flatten + paired integer indexing (`flat[torch.arange(N), t]`) and why a slice doesn't pair.
  - 14:31, second version: 4.36 at init. Bug found by Claude on request: `log_softmax` applied *after* picking the correct logit, so it normalized across the B×L predictions instead of across the vocabulary. **Concept bug**: the softmax has to run over the vocab at each position.
  - The shift itself (`batch[:, :-1]` in, `batch[:, 1:]` targets) was right from the first version.
- `generate`:
  - 14:35, API lookup: `torch.multinomial` for sampling.
  - 14:36, concept lookup: where temperature goes (divide the logits by T before the softmax). This weakens concept question 8 as closed-book evidence.
  - 14:37, concept clarification: you thought of temperature as "the variance in sampling" and didn't know it goes above 1. Explained that it scales the logits, which changes how spread out the distribution is (its entropy), that T > 1 flattens it, and that float division by 0 gives inf/nan in torch rather than an error.
  - 14:39, API lookup: `torch.topk` (returns both values and indices; you thought it returned only the ids). Also asked for more on the Boltzmann origin of "temperature" (background, not needed for the item).
  - 14:45, `calc_loss_batch` passes all 4 loss checks (Claude ran them on a scratch copy, because the half-written `generate` didn't parse yet). Init loss 10.95.
  - 14:45, you asked to be taught `generate` step by step after struggling to combine temperature, top-k, sampling and eos. From here `generate` is guided, one piece at a time (greedy loop, then temperature, then top-k, then eos), with you writing each piece. This counts as a concept lookup for the function as a whole.
  - 14:47, at your request, Claude split `generate` into one scaffold file per step (`Pretrain/gen_step1_greedy.py` ... `gen_step4_eos.py`), each with that step's instructions in its docstring. The tests take the step file's name and run the checks up to that step (4, 6, 9, 10). `pretrain.py` imports the step 4 `generate`. Your half-written draft was replaced; a copy is in Claude's scratchpad (`pretrain_before_scaffold.py`).
  - 14:50, you said the step files made it too easy. Claude rewrote all four as behaviour-only specs (what the output must do, no how-to). For 3 minutes the step 3 and 4 files held how-to hints (topk cutoff with -inf, where the eos check goes); the step 1 and 2 how-to had already been given in chat at 14:45 and 14:35.
  - 15:03, step 1 (greedy) passes 4/4 (`gen_step1_greedy.py`), written by you from the behaviour spec. About 13 min after the 14:50 rewrite.
  - 15:04, at your request, from here on the next step's file is created only after the current step passes, with your passing code copied in. The empty step 3 and 4 scaffolds were deleted.
  - 15:08, step 2 (temperature) passes 6/6 (`gen_step2_temperature.py`), about 5 min. An earlier version created a `torch.Generator` inside `generate` and seeded it with 42, which failed "temperature > 0 actually samples" (1 distinct output over 5 seeds): every call replayed the same random draws and ignored the caller's seed. You removed it yourself; you asked Claude why it had failed (explained after it passed). Step 3 file created from your step 2 code (6/9 to start).
  - 15:23, step 3 at 7/9; you were lost ("topk returns top 2 instead of 3") and asked for help. Claude explained:
    - The `(40000, 2)` shapes came from the frequency test, which uses `top_k=2` on purpose; topk was fine.
    - Bug found by Claude on request: `indices[new_idxs]` indexed *rows* of `indices` with a `(B,)` tensor, giving `(B, k)` instead of one token per row, so k tokens were appended per step. Same pairing mistake as the loss at 14:15 (needs a matched row index). API/indexing.
    - A second issue was only pointed at, not named: what `values` holds before the softmax applied to it.
  - 15:27, step 3 (top-k) passes 9/9. You fixed both yourself: the row pairing (`indices[torch.arange(B), new_idxs]`), and the double softmax (top-k values are already probabilities, so renormalize, don't softmax again). Note for grading: the renormalization uses `F.normalize`, which is L2 normalization (rows don't sum to 1; [0.5, 0.3, 0.1] -> sum 1.52). It passes only because `torch.multinomial` divides by the row sum itself, so any positive scaling works. Concept right (renormalize over the top k), API wrong. Step 4 file created from your step 3 code (9/10 to start).
  - 15:30, follow-up question (API): why `indices[new_idxs]` didn't pick per row. Explained the integer-indexing shape rule and `gather` as the per-row pick. The same pairing mistake caused two of this item's bugs (loss at 14:15, top-k at 15:23): worth drilling.
  - 19:23, clarification (API): asked whether `x[:, c]` with c `(B,)` gives `(B, 1)`. It gives `(B, B)`. The `:` keeps every row, and c picks B columns in each one. Same shape rule as the 15:30 entry.
  - 2026-12-11 01:59, step 4 (eos) started. Baseline 9/10: only the eos check fails (no eos handling yet). A detour at 01:55 (an HTML lesson plan for another tutor) was dropped at your request.
  - 02:01, clarification (concept, good question): asked why batched eos is out of scope. Answered: tensors must stay rectangular, so rows that finish early need filling; and different-length prompts need padding plus an attention mask the model doesn't have. Offered an optional batched-eos check.
  - 02:11, you started writing the eos stop (timer for step 4 starts here).
  - 02:12, API lookup: how to compare a token tensor with eos_id (`==` gives a bool tensor; `.item()` / `.any()` / `.all()` turn it into a Python bool).
  - 02:16, first eos attempt (break before appending, B == 1 guard): 9/10. The eos check passes; context cropping now crashes (`'bool' object has no attribute 'item'`). Claude ran the checks at your request and reported only the test output.
  - 02:17, step 4 passes 10/10 (fixed the `eos_id=None` case yourself). Step 4 took about 6 min, one API lookup. `pretrain.py` now imports `gen_step4_eos`; full check file 14/14. Part 1 (hand-write) done.
  - 02:18, part 2 handed over: `Pretrain/train_loop.py` (AI-written, planted bugs, count not given). Claude smoke-tested it runs on a tiny model. Answer key kept by Claude outside the repo. You read and list suspects (line + why) before running.

**Part 2 result (checked 2026-12-12 against Claude's answer key): all 8 planted bugs fixed.**

- The bugs:
  1. The train split ran past the split point into the val split (leakage).
  2. `calc_loss_loader` divided by the loader's length, not by the number of batches used.
  3. `generate_and_print_sample` left the model in eval mode, so dropout stayed off.
  4. The sampling context size came from `pos_emb.weight.shape[1]` (the embedding size), not `shape[0]`.
  5. `zero_grad` was called once, before the loop, so gradients accumulated.
  6. `tokens_seen` counted rows, not tokens.
  7. Perplexity used the mean of all val losses over training, not the final one.
  8. The resumed optimizer was built over the old model's parameters.
- Training run (`Pretrain/loss.png`): train loss goes to about 0, and val loss bottoms out near 6.7, then climbs to about 8.6. The model overfits, as expected.
- You found some of the bugs only by running (your report, 2026-12-12; which ones wasn't recorded), so the bug hunt is Shaky too.
- Not recorded: the time taken, and your explanation of the train/val gap (concept question 10).
- **Item grade: Shaky.** Part 1 had a concept bug (softmax over the wrong axis) and concept lookups (`generate` was guided), and some part 2 bugs were found only by running.
- Extra: `Pretrain/train_pretrained.py` continues training from the GPT-2 weights. Not part of the test.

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

**Log.** Code: `GPT2/load_weights.py`. Answer key kept outside the repo.

- 2026-12-11 16:50, file handed over. A correct load of these weights into the item-3 model matches HF logits to about 1.8e-4 max abs diff, so the model itself is close enough for the done-when bar. You read and list suspects (line + why) before running.
- **Result (checked 2026-12-12): all 7 planted bugs fixed.** Claude ran the file: max abs diff 1.68e-4 (mean 2.6e-5) on a (2, 37) batch, and the greedy continuation is coherent English.
  1. `out_head` was copied from `tok_emb` before `wte` was loaded.
  2. `c_attn.weight` was reshaped instead of transposed.
  3. K and V were swapped (weights and biases).
  4. The attention `c_proj.weight` was not transposed. It is square, so nothing crashed.
  5. `ln1`'s scale and shift were swapped.
  6. The MLP `c_proj.weight` was reshaped instead of transposed.
  7. `fnorm.beta` was never loaded.
- **Grade: Shaky.** You found some of the bugs only by running (your report, 2026-12-12; which ones wasn't recorded). None were missed.

### Item 6: Classification fine-tuning (ch6, Secondary, Hand-write, 30 min)

**Waived on 2026-12-12, at your request.** It doesn't count for or against the whole-book grade.

- Most of the remaining work was an SMS data loader, which is not what the item tests.
- Still to know: why classification reads the last token (concept question 9). Reward models put a score head in the same place.
- The unfinished code and the SMS data were in `Classify/`, deleted on 2026-12-12 (last in commit `7ff90f9`).
- Optional project after item 7: a head that scores options given in the prompt, as some 2026 "decision models" do, instead of fixed classes.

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

**Log.** Code: `Instruct/collate_step1.py`, checks: `Instruct/test_collate.py` (8 checks).

- 2026-12-12 18:28, step 1 (padding, shift, ignored targets, truncation) handed over as a behaviour-only spec, 0/8 to start. AI wrote: imports, signature, spec, `__main__`, the test file. Claude checked the tests against a reference solution (8/8) and seven broken versions (all caught).
- 18:34, API lookup: what a LongTensor is (a tensor of 64-bit integers). First question on step 1; start time not stated.
- 18:35, follow-up (API): why int64 and not a smaller int.
- 18:43, clarification (spec wording): what `ignore_index` and `allowed_max_length` are for. Explained what each must do, with an example output, not how to write it.
- 18:52, stuck on truncation; asked whether the training loop could do it by simple indexing. Your own idea, and right: Claude confirmed it and said the same indexing works at the end of `collate`.
- 18:55, design idea (yours, beyond the spec): split a long example into two instead of truncating. Discussed: standard for pretraining; for instruction data the second piece loses its prompt. Not part of step 1.
- 19:11, first reported run: 7/8, only `allowed_max_length` fails. You asked what the test checks and why it fails. Explained by Claude on request: a truncated example gets end-of-text as its last target instead of its true next token. The fix was left to you. Detail-level; the shift, padding and ignored targets were right.
- 19:13, step 1 passes 8/8. You wrote the fix yourself (the last target is the true next token when the example was cut). About 39 min from your first question at 18:34 (start time not stated). No concept lookups; one bug explained by Claude on request.
- 19:13, step 2 (masking the prompt) created from your step 1 code as `Instruct/collate_step2.py`, 10/14 to start. AI wrote: the signature, unpacking the pairs, and the 6 new checks (tested against a reference and five broken versions).
- 19:17, follow-up on finished step 1 code: how to mask padding when the text itself contains 50256. Explained by Claude: decide by position (the example's length), not by token value.
- 19:27, step 2 (prompt masking) passes 14/14, about 14 min after it was handed over, with no lookups or help. You got the off-by-one right: the target at position `prompt_len - 1` is the first response token, so it stays.
- Hand-write part done: about 53 min in total from 18:34 (target 45, Pass limit about 67). Grade waits for the training run and the three explanations.
- 19:29, dataset downloaded (`Instruct/data/instruction-data.json`, 1,100 examples). Claude dropped 25 repeated prompts, because 6 test and val prompts also appeared in train: 913 train, 55 val, 107 test.
- 19:29, you asked to design the training loop yourself, including its spec. Beyond the item's requirements, where the loop may be AI-written.
- AI wrote: `Instruct/instruct_setup.py` (data, prompt format, model loading, sampling), the brief in part A of `Instruct/training_spec.md`, and the empty `Instruct/train_instruct.py`. Checked on a tiny model only; the real GPT-2 run hasn't been started.
- Order of work: you write the spec, Claude reviews it until it is correct and complete (your request, 19:31), Claude writes the tests, you write the loop.
- 22:49, spec section 1 (interface), first draft. You asked to do the spec in pieces. Claude's review:
  - Right: batch shapes, T fixed within a batch and at most the context length, logits shape, and which targets count in the loss (response and end-of-text only).
  - To fix: say "the input at that position is padding", not "the input sequence includes padding"; say what the loss returns and what it averages over; say the targets are already shifted.
  - Missing: the functions of the loop itself (training and evaluation): what they take, return and change.
  - Section 2, first line: "every training step must see a decrease in training loss" is wrong. The loss is noisy from step to step, so a correct loop would fail it. **Concept gap.**
- 23:00, concept. You dropped the formal written spec as more cumbersome than the code, and gave a 7-point outline of the loop from memory instead: model and optimizer init; dataloaders; epochs; zero grad, forward, `ignore_index` targets; loss; optimizer step; periodic sample and validation loss. Order and masking right. Missed: the backward pass (you listed zero grad, loss, optimizer step, no backward); said the loss is computed "from probs" where it should be logits; did not mention eval mode and no-grad for validation and sampling, switching back to train mode, or averaging the validation loss over counted targets rather than over batches. All pointed out by Claude when you asked what was missing. Next: you write the loop directly.
- 23:07, clarification. Specs are back, but Claude writes them in a fixed format and you review them, because the goal is using specs for AI-assisted coding. Next: you review `Instruct/training_spec.md`, then write the loop.
- 23:09, clarification. The loop is built in steps. Claude wrote a basic `train_instruct.py` that runs on the tiny model but leaves things out on purpose, as you asked; only the device transfer was named. You find and fill the gaps. Step 1: make training itself correct (spec rules 1-5). Step 2: measuring (rules 1, 2, 6-10) with loss graphs. Step 3: gradient graphs, with the spec rule for them written by you. Step 4: saving (11-12), then the real run. Gaps you find count as found by you; gaps found by the tests or named by Claude are logged as such.
- 23:15, clarification. You asked for a faulty spec to learn from. Claude wrote `Pretrain/data_spec_faulty.md` (planted mistakes, count not given, answer key kept outside the repo). You list suspects in the file before asking Claude anything.
- 23:15, start of loop step 1 (spec rules 1-5 and the device). You have about 20 minutes.
- 23:23, clarification. You reviewed the training spec and thought it was fine. Claude then found it had no random seed and added rule 13.
- 23:35, concept. Gaps you found in the basic loop by reading, before any tests: no `zero_grad`; no `model.train()` / `model.eval()`; no NaN or infinity check; no history returned; no checkpoint or best loss kept; no sampling. You also listed the device (named by Claude at 23:09) and the seed (named by Claude at 23:23). You asked whether `ignore_index` has a default (API lookup: yes, -100).
- 23:35, concept gap. Named by Claude when you asked what else was missing: `evaluate` averages over batches instead of counted targets (Claude had pointed at the averaging at 23:23); no `torch.no_grad()` in `evaluate`; the train loss is one batch's, not the average since the last record; no records at step 0 or after the last step; nothing written to `history.jsonl`; the script never loads `best.pt` back.
- 23:38, clarification. You decided not to write the loop yourself. Claude wrote the rest of `Instruct/train_instruct.py` (allowed: the rules let AI write training-loop scaffolding). What counts for you here is the list of gaps you found by reading. It passes all 13 tests in `Instruct/test_train.py` on the tiny model. The real GPT-2 run has not been done.
- 23:38, concept, open. Why `evaluate` must average over tokens and not batches: you said it wasn't clear yet. Claude explained it again.
- 23:38, concept. Your idea: measure train loss on a few fixed batches with `evaluate`, so it can be compared with validation loss. Added to the spec as rule 8.
- 23:40, concept. Your idea: look at gradients by layer, and at whether the first tokens take most of the attention. Claude built `Instruct/look_inside.ipynb`; you run it and explain what you see.
- Goal you set on 2026-12-12: finish the training loop, continue GPT-2's pretraining on an open poetry set plus your chat with Megha (text only), then instruction fine-tuning on that model.
- 2026-12-13, `Instruct/look_inside.ipynb` section 1 (gradients by depth). Python env work earlier in the day is not part of the item.
- 14:06, concept. You asked why the cell plots gradient norm / weight norm. Claude: for plain gradient descent, `lr·|g|/|w|` is roughly the relative change one step makes, so it makes layers whose weights differ in size comparable; under AdamW it shows signal strength, not the exact update size.
- 14:08, concept slip, corrected by Claude: you said GPT-2 uses post-LN. It is pre-LN (`x + f(LN(x))`), and LayerNorm gives mean 0 and variance 1 per token (length about √768), not length 1. Claude also corrected its own 14:06 claim: in GPT-2 a single layer is not scale-invariant, because its output is added to the unnormalized residual stream.
- 14:12, concept, your idea: the ratio shows how fast a layer's weights move, not its contribution to the output, which is the block's output. Right. Claude added: what matters is the output relative to the stream it is added to, `|f(LN(x))| / |x|`.
- 14:13-14:14, concept, your idea: the residual stream's size grows with depth, and the block output is fairly compared with the previous block's output, which is the stream. Right. Claude added: not guaranteed (it depends on how the outputs line up); compare with the whole block output (`x + f`), not the previous sublayer's `f` alone.
- 14:15, guess before running section 1: the layers nearest the output get the biggest gradients.
- 14:17, result: you had already run it. Your guess was wrong: the output-side layers get the smallest gradients (layers 10-11). The peak is in layers 3-5, not at the input: attention 3.2 at layer 0, 1.7 at layer 1, 3.8 at layer 3; feed-forward 1.6 at layer 0, 3.0 at layer 5. The ratio plot has the same shape. Your explanation (the residual path sums a term through every later block) accounts for early > late, but predicts a curve that keeps rising all the way to layer 0, which the plot does not show. Why layers 0-1 are lower is open. Claude added: the terms can cancel; LayerNorm's backward pass divides by the stream's size (not checked). Corrected at 15:11, after Claude read the saved plots; the first version of this entry said "nearest the input".
- 14:21, concept, asked: how `∂L/∂x_l = ∂L/∂x_{l+1} · (I + ∂f_l/∂x_l)` follows. Claude: chain rule through one block; unrolled over blocks it is a sum over paths (1 + a + b + ab), versus a shrinking product without residuals.
- 14:21, observation (yours): the token-embedding gradient is far bigger than the position-embedding gradient. Explained by Claude as weight tying (`tok_emb` is also `out_head`). Checked at your request by a Sonnet subagent, one batch, untied: `out_head` 46.7, `tok_emb` input path only 0.73, `pos_emb` 0.54; tied gradient = input path + output head (max difference 7e-9).
- 14:31, prediction, wrong: through the input path `tok_emb` would get a smaller gradient because most rows are unused. Zero rows add nothing to a norm; the size depends on how the same per-position vectors are grouped into rows.
- 14:33, concept, partly right: you said the padding embedding gets no gradient because it is "never used". It is used in the forward pass; it gets no gradient because its targets are -100 and, being at the end with causal attention, no counted position can see it.
- 14:48, clarification: the attention hook saves `out[0]`, the first batch element; the notebook runs one sequence at a time, so nothing is lost.
- 14:52-14:56, guess for section 2 (attention on the first tokens): token 0 above the even split, fairly constant with depth. Your idea: divide by the even share per position before averaging, so positions are comparable; Claude added this as section 2b. Your guess there: about 3-4x at every depth. Claude's advice on predicting: fix the reference points, say which way each mechanism pushes the measured number, then commit to numbers and to what would prove you wrong.
- 15:00-15:02, your idea: the result could be an artefact of the data (all 20 sequences open with the same ~25-token template). Claude added sections 2c (attention on tokens 0 and 1 by position) and 2d (the same measure on instructions, mid-sentence prose windows and random tokens).
- 15:03-15:10, results (checked by Claude against the saved plots at 15:11): token 0's share is about 0.03 at layer 0 (the even split; no sink there), rises to about 0.6 at layer 7, and falls to about 0.42 at layer 11. Your constant 3-4x guess was wrong: in 2b the ratio goes from about 1x at layer 0 to about 25-30x from layer 5 on. From layer 4 on, the average and median heads match and most heads rise, so Claude's prediction of a few extreme specialised heads was wrong; but layer 4 head 11 and layer 11 head 8 put almost nothing on token 0. Claude first called the shrinking spread a ceiling, and you agreed; that was overstated: most late heads sit at 0.4-0.7, not near 1, so it is partly a soft ceiling and partly the log scale. Token 1 is not a sink: it gets about 10x less than its even share in layers 3-9, which rules out "visible to every position" as the whole reason; position 0 is computed with no context. The token-1 plot has a bump around t = 18-22 in every layer, near the template's "### Instruction:" line, likely a data artefact. Open: 2d and section 3 (word or position).
- 15:14-15:17, 2d and section 3 (no guess logged for 2d): the sink stays on prose windows and on random tokens, so it is not the template. Swapping the first word gives 0.39 for every word. You suspected a bug; checked by a Sonnet subagent: real. The words differ by at most 0.006 overall; "Below" was a no-op swap (every example already starts with it). From layer 2 on, position 0's stream is the same direction whatever the word (cosine 0.9999) and has norm about 2,600 (other positions 50-155). Prepending a newline moves the sink to the new position 0 (0.394), and "Below" drops to 0.005. The sink belongs to position 0. Claude's guess that `pos_emb[0]` causes it was only partly right: replacing it with the mean of positions 1-99 lowered the sink only from 0.39 to 0.36 and moved it between layers.
- 15:21, your idea: k_0 is a fixed vector, so the query bias may point at it; drop the bias and test. Claude's prediction: dropping the key bias changes nothing (q·b_k is the same for every key in a row). Your guess: zeroing b_q shrinks the sink a fair amount but it stays noticeable, since W_q helps; the loss gets worse. Sonnet subagent results: k_0 is fixed per head; cos(b_q, k_0) is about 0.85 in heavy-sink heads and about -0.5 to the other keys; zeroing b_q in all layers leaves about 46% of the sink in layers 4-11 (0.518 to 0.240); b_k zeroed changes attention by at most 8e-6 (prediction confirmed); v_0's content is 7-13% of the other values' in the middle layers (the off switch). The shrink part of your guess was right; the loss part was wrong on instruction data (unchanged).
- 15:25, Claude's hypothesis that the sink is a "volume knob" (zeroing b_q only makes heads louder in the same direction) was partly wrong: the attention outputs changed by 100-160% of their own size, and the freed attention went to other tokens.
- 15:26, follow-up (Sonnet): in layers 5-11 the content part of the query that aims at the sink is the part shared by all positions (W_q·ū), so the late sink is a learned constant query; in layers 2-4 it is token-specific. The 2,600-norm vector at position 0 is written by the layer-2 feed-forward (2,328 of it), with layers 0-1's feed-forwards contributing 121 and 487; attention contributes at most 35. Loss with attention to position 0 blocked in layers 2-11: instruction val 3.60 to 3.50 (your bet "not much change" right there); prose 3.87 to 6.19 (wrong there). Keeping the sink but zeroing v_0 costs nothing. Why prose and instructions differ is open (confound: mid-text windows against a template, and only 722 val tokens).
- 15:27, literature (research scout): Ran-Milo, Ofek & Mendel 2026, arXiv 2604.14722 (ACL 2026), ran the same b_q ablation on GPT-2 124M: 44.7% of the sink left, against our 46%, an independent replication of your idea. Also confirmed: Sun et al. 2024 (massive activations act as fixed bias terms; GPT-2 trained with explicit attention biases has none), Gu et al. 2025 (the sink acts like a key bias and doesn't feed the values), Bondarenko et al. 2023 (heads use it to do nothing). Corrected: StreamingLLM only suggests a learnable sink token; Claude had also wrongly said no paper ties the sink to the query bias. Open disagreement: Ran-Milo report that replacing the first position embedding with position 1's leaves 3% of the sink, but our replacement with the mean of positions 1-99 left most of it.
- 15:30-15:33, replacement test (Sonnet) and paper check: pos_emb[0] := pos_emb[1] leaves 3.1% of the layers 4-11 sink, against Ran-Milo's 3.0%, so the earlier disagreement came from our replacement vector (the mean of positions 1-99, off-distribution, norm 2.9 against 9.9), not from the paper. Every replacement except zeros stops the 2,600-norm vector at position 0 from forming, so pos_emb[0] is the trigger; this corrects Claude's earlier "the layers build it, not the embedding". Mean: half the sink left, concentrated in layers 2-4; pos_emb[50]: the sink moves mostly to token 1; zeros: 104%; with a BOS token prepended plus pos_emb[1]: 17% left. Comparison written to Instruct/sink_vs_paper.md.
- 15:32-15:36, Sonnet built an opt-in tracker (track_inside.py, test_track.py, over_training.ipynb, a `--track` flag and `on_record` hook in train_instruct.py, a spec section with rules 14-25 in training_spec.md for you to review). Claude checked the diff and reran the tests: tracker 6/6, training loop 13/13; tracked and untracked training give bit-identical history and weights.
- 15:36, item 7's three explanations, closed book. (1) Why -100: pass. It tells cross_entropy to ignore those positions; it is used because no real token id (0-50256) can collide with it, and it is PyTorch's default ignore_index. (2) Why one end-of-text token stays: half. Your answer: so it learns to stop, and end-of-text is the padding in GPT-2. Missing half: the padding copies after the first must be ignored, or short examples would train it to predict end-of-text after end-of-text over and over, which is trivial and would swamp the loss. (3) What prompt masking changes: the mechanism was wrong. You said the gradient dies on the prompt tokens, so the template's weights aren't updated. Gradients still reach the prompt positions (137 embedding rows got input-path gradient at 14:36), because the response predictions attend to them; what masking removes is the loss at prompt positions, so the model is never trained to predict the template or instruction, and the easy repeated template can't make the loss look low. Your follow-up idea, a good one: "this is why it's robust", i.e. the instruction val loss counts only response tokens while the prose loss counts every token, which is a confound in the 15:26 sink-blocking result. Test: score instruction sequences on all tokens with the sink blocked.
- 15:38, your question: does layer 0 create the direction and layer 2 inflate it? Checked by Claude (three first words, same result): the layer-0 feed-forward puts 97% of its output into 3 of 768 coordinates (138, 378, 447, the paper's coordinates); the input embedding has 4% there. Its cosine with the final big vector is only 0.50. The layer-2 feed-forward writes 2,328 of the 2,565 norm, with cosine 0.97 to the final vector and only 0.26 to the stream it receives. So layer 0 chooses the subspace and layer 2 writes the final vector inside it, rather than inflating what's there; Claude's "inflates" reading was partly wrong. Layer 11 shrinks it back to about 360.
- 15:40, guess before the tracked run: fine-tuning keeps the sinks roughly the same or raises them a bit, because heads learn more specific patterns and want more places to park attention.
- 15:45-17:40, side work, parked: the first tracked run crashed (the tracker summed in float64, which the Mac GPU lacks; tests had only run on the CPU), then ran at about 55 s/step from memory swapping on the 8 GB Mac. A precision check on the M1: bf16 is emulated and slower (991 against 768 ms/step), and fp16 gives no gain. Gradient accumulation (`--micro-batch 2`: 4 chunks of 2, each chunk's summed loss divided by the whole batch's target count) was added: the same gradient as batch 8, with the peak GPU memory cut from 4.1 to 3.2 GB. You stopped the second tracked run at step 40 because the tracker did unrequested work (an extra backward pass, weight copies on disk, extra metrics) that Claude had not put to you. Claude rewrote it as a lean tracker with exactly your four measures (gradient/weight ratio per head for W_q/W_k/W_v and for the FFN matrices, from the training step's own gradient; the share on keys 0-3; token-0 attention by query position; block output norms), forward passes only, on instruction, prose and random-token probes. Tested on the tiny model, not yet run on GPT-2.
- 17:42-17:48, the real run (no tracker, `--micro-batch 2`): validation loss 3.60 at step 0, 1.19 at the best checkpoint (step 200). The three held-out answers follow the format and stop by themselves, but the content is poor: two of three copy or cut down the input ("She studied hard."; the passive sentence returned unchanged), and the combustion answer is fluent but wrong. Your verdict: "pretty shit". Claude's reading: copying the input is a cheap low-loss strategy that a 124M model learns first; the book uses the 355M model for chapter 7.
- **Grade, provisional: Shaky.** The collate function, the masking variant, the checks, the decreasing loss and the format all pass. Of the three explanations, -100 passed, the kept end-of-text token was half right, and prompt masking had the wrong mechanism (you said the gradient dies on prompt tokens; the loss at prompt positions is removed, while gradients still flow through them). A concept error makes it Shaky under the rubric. Concept question 11 asks the same thing.

### Item 8: Training-loop extras (appendix D, Secondary, Bug hunt, 15 min)

Bug hunt:

- Claude's loop with linear warmup, cosine decay to a minimum LR, and global-norm gradient clipping.

Done when:

- Every planted bug is found.
- You plot or print the corrected LR schedule.

**Log.** Exercise: `Extras/train_extras.py` (5 planted bugs), checks: `Extras/test_extras.py` (7 checks). Built by a Sonnet subagent from Claude's bug list; the answer key stays outside the repo.

- 17:57, started reading (about). Asked what `islice` does: it takes the first 7 batches of the train loader once, and the train loss is measured on those same 7 batches at every record.
- 17:57, said the `param_groups` line looks correct. 18:01, asked Claude to look it up: **API lookup** (`optimizer.param_groups` is a list of dicts the optimizer reads `"lr"` from at each step; the learning rate is changed in place with `group["lr"] = new_lr`).
- 18:01, asked whether warming up every epoch is a bug and why warmup exists: **concept lookup** (Adam's second-moment estimate starts empty, so early steps are noisy and too large; warmup runs once over the first part of the whole run; per-epoch restarts are a different technique, SGDR). The file warms up once (the step counter is never reset), so this was not a bug.
- 18:19, stopped (out of time), about 22 min against 15. Bugs reported: (1) the cosine decay should use only the steps after warmup; (2) the learning-rate increment is computed over the wrong span.
- Planted bugs and result:
  - B1, `lr_increment` divides by `total_steps`, not `warmup_steps`, so warmup never reaches the peak: **found in part** (you spotted the wrong span, but said it should use the steps after warmup; it should use the warmup steps).
  - B2, the cosine progress is `step / total_steps`, not offset by warmup: **found**.
  - B3, the cosine formula lacks the 0.5, so the learning rate rises to almost twice the peak right after warmup: **missed**.
  - B4, `clip_grad_norm_` runs before `loss.backward()`, so it clips the previous step's already-zeroed gradients and does nothing: **missed**.
  - B5, `group = {**group, "lr": lr}` rebinds a local name to a new dict, so the optimizer never sees the new learning rate and trains at `initial_lr` throughout, while `lrs` records the intended schedule: **missed** (you first judged the line correct).
- Not done: fixing the file, plotting the corrected schedule, running `test_extras.py`.
- **Grade: Fail** (three bugs missed: B3, B4, B5). Under the rubric, reread appendix D: the schedule formula and where clipping goes in the step.
- 18:22-18:25, after the reveal: you corrected your own reading of B3 (without the 0.5 the decay starts at nearly twice the peak), proposed a quarter-cosine alternative (cos from 0 to -1, which needs the argument π/2·(1+progress) and front-loads the decay; a valid but different schedule, not the standard half-cosine), and called B5 a Python miss (rebinding a loop variable to a new dict instead of mutating the optimizer's dict).
- **Status: open.** You are dissatisfied with this attempt and want to redo it. The first attempt's grade stays Fail on record. The redo uses a fresh file with new bugs on the same topics (warmup, cosine decay, clipping), since this file's answers are now known. Method for the redo: evaluate the schedule by hand at step 1, the last warmup step, the first decay step and the last step; for each assignment ask whether it changes the object used later or only rebinds a name; check the step order against zero_grad, forward, loss, backward, clip, step.

**Redo log.** Exercise: `Extras/train_extras_v2.py` (6 planted bugs), checks: `Extras/test_extras_v2.py`. Rule: 30-minute timebox, running and debugging allowed, no hints from Claude.

- 12:33, started (you said "start" at 12:38 and counted from 5 minutes earlier). Deadline 13:03.
- 12:37, asked how the optimizer's parameter-group construction works: **API lookup** (a list of dicts, each holding `"params"` plus per-group overrides such as `weight_decay`; keys a group leaves out fall back to the constructor's defaults; the dicts become `optimizer.param_groups`; one tensor may appear in only one group). Which tensors go in which group was not discussed.
- 13:03, the 30-minute timebox ended.
- 13:15, asked how to tell whether GradScaler steps are being skipped: **API lookup** (`scaler.step` skips `optimizer.step()` on inf/NaN gradients and `scaler.update()` then halves the scale, so a drop in `scaler.get_scale()` across step and update marks a skipped step; with `enabled=False` the scale stays 1.0).
- 13:18, checks: 4 of 7 pass. Passing: weight-decay groups, LR schedule, dropout in training, loss decreases. Failing: accumulated gradient equals the full-batch gradient (relative error 1.04, cosine 0.994); clipping (unclipped case changed by 1.01); clipping under fp16 with GradScaler (norm 9.5e-05 against 6.208).
- **Grade: Fail** (the check file did not pass in full within 30 minutes). Bugs you fixed (from your comments in the file): weight decay on the wrong parameters; `model.train()` missing after evaluation; the learning rate stepped per micro-batch instead of per optimizer step; clipping applied per micro-batch instead of once per step.
- 13:19, asked why the accumulated gradient differs from the full-batch gradient, then chose to find the remaining bugs yourself: 15 more minutes, outside the timebox (over time on record), no hints, until about 13:35.
- 13:19-13:20, both remaining bugs were shown to you by accident in Claude's terminal output, while Claude removed an answer a logging agent had written into this file: you saw the missing `scaler.unscale_(optimizer)` before clipping, and you then looked up the gradient-accumulation fix (each micro-batch's summed loss must be divided by the whole batch's counted targets, not its own) as well. Both count as **revealed by Claude**, not found.
- 13:29, all 7 checks pass (after 56 minutes in total, against a 30-minute timebox). Found yourself: 4 of 6 (weight-decay groups, `model.train()` after evaluation, learning rate per optimizer step, clipping once per step). Revealed: 2 of 6 (gradient-accumulation normalisation, unscale before clipping). **Grade stays Fail.** Schedule plot: not yet made.
- 13:30, note on scope (Claude's error in setting the redo): appendix D covers only linear warmup, cosine decay and gradient clipping. v2 also planted bugs on gradient accumulation, GradScaler unscaling and weight-decay groups, which the book does not cover; Claude added them for Phase B step 7 without saying so. Both revealed bugs are off-syllabus; every bug on appendix D's own content (schedule, clipping placement) you found yourself. So item 8 no longer calls for an appendix D reread; accumulation normalisation and unscale-before-clip become checks for Phase B step 7 instead. The Fail stands on time (56 against 30 minutes).
- 13:42, schedule plot `Extras/lr_schedule_v2.png` correct: linear warmup from about 3.3e-5 to the peak at about step 22 (10% of 228), half-cosine down to about 1e-6 at the last step. Item 8 closed.

### Item 9: LoRA (appendix E, Secondary, Hand-write, 30 min)

Hand-write:

- `LoRALayer`: A random, B zeros, alpha scaling. State whether you scale by `alpha` or `alpha/rank`.
- `LinearWithLoRA`.
- The function that replaces every `nn.Linear` may be AI-written.

Done when:

- Right after wrapping, outputs are identical to the original model.
- You report trainable vs total parameters.
- You apply it to item 7 and compare to full fine-tuning.
- You can explain how to merge LoRA into the base weights for inference.

**Log.** Code: `LoRA/lora.py` (yours), checks: `LoRA/test_lora.py` (7 checks, AI-written, behaviour only). Target 45 minutes (plan), Pass limit about 1.5x. You chose to scale by `alpha / rank`.

- Before the start (study, not graded): 13:39, asked what alpha is for (a fixed multiplier on the LoRA path; with Adam it acts as a learning-rate multiplier for the adapter; `alpha / r` keeps the update size steady when r changes). 13:43, checked your design with Claude: corrected that the forward applies `x @ A @ B` to the input (not `A @ B` alone) and that `LinearWithLoRA` wraps the existing pretrained linear rather than creating a new one; scaling in either class is fine if applied once.
- 13:46, started. Target end 14:31.
- 13:55, `replace_linear_with_lora` written by Claude on request (allowed: the item says it may be AI-written).
- 13:57-14:00, the checks would not import: they expected Claude's names (`LoRALayer(in_dim, out_dim, rank)`, wrapper attributes `linear` and `lora`), while yours differ (`LoRAModule` at first, then `LoRALayer(d_in, d_out, r, alpha)`, attributes `lin_layer` and `LoRA`). Claude's fault: the check file fixed names without asking you. Claude switched the check file to your names. About 4 minutes, not counted against you. Not a bug.
- 14:02, all 7 checks pass, about 12 minutes of working time. On the tiny check model: 210,500 trainable of 3,559,428 (5.91%). Still to do: trainable vs total on the real item 7 model, the comparison with full fine-tuning (training run by you), and explaining how to merge LoRA for inference.
- 14:05, merging, closed book: **correct.** Your answer: `(A @ B).T` is the (d_out, d_in) matrix `nn.Linear` stores; scale it by `alpha / r` and add it to the layer's weight, since matrix products distribute (W x + ΔW x = (W + ΔW) x). So W_merged = W + (alpha / r) · (A @ B).T; the bias is unchanged, and the LoRA path is then removed, so inference costs the same as the base model. Still to do: trainable vs total on the real item 7 model, and the comparison with full fine-tuning (training run by you).
- 14:07-14:41, trainable count on the real model. You asked whether embeddings get wrapped: no (`nn.Embedding`), but `out_head` (an `nn.Linear`, 768 → 50257) does. Claude raised weight tying (`out_head.weight` is `tok_emb.weight`); you asked for it to be explained, which counts as **clarification of Claude's remark**, not a concept lookup against you. Points covered: under full fine-tuning the tied matrix gets gradients from both uses and moves as one, as you said; under LoRA it is frozen, so only the output side gets the A·B correction; an in-place merge into a tied `out_head` would also change the input embeddings, so you would untie first; `model.parameters()` counts the tied matrix once (about 124M total, not about 163M). Your decision: skip `out_head`. Claude added a `skip=()` argument to the AI-written `replace_linear_with_lora`.
- 14:43, by-hand count, **correct**: 12 × (4 · 768 · 2 + 2 · (768 + 3072)) · r = 165,888 · r trainable (r = 8: 1,327,104, about 1.07% of 124M; r = 16: 2,654,208, about 2.1%). Still to do: confirm against the wrapped model's count, and the comparison with full fine-tuning (training run by you).
- 15:09, asked how to count trainable parameters in code: **API lookup** (`sum(p.numel() for p in model.parameters() if p.requires_grad)`; `parameters()` yields each tensor once, so tied weights count once; buffers are not parameters; `state_dict()` is not a reliable count). Taught in full at your request.
- 15:10, asked how only the LoRA layers were set to train: nothing in `train_lora.py` froze the base model (the check file freezes on its own), so the run would have been full fine-tuning plus LoRA. **Concept bug, found by Claude on request.** 15:11, asked how to freeze: **API lookup** (`model.requires_grad_(False)` before `replace_linear_with_lora`). Fixed in your script.
- 15:19, your LoRA run finished (r = 8, alpha = 16, `train_v2`, peak lr 1e-4 with warmup and cosine, 2 epochs, 228 steps; `out_head` was still wrapped, as the skip was not applied). Final validation loss about 1.48, train about 1.50, no train/validation gap. Item 7's full fine-tune (`Instruct/runs/gpt2`, lr 5e-5, same data and epochs): best validation 1.19 at step 200, train 0.65 at the end, a clear overfitting gap. Caveat: the two runs used different loops and learning-rate schedules, so the loss comparison is indicative, not clean.
- 15:20, speed and memory benchmark (Claude ran it at your request; GPT-2 124M on MPS, batch 8, fp32, r = 8 with the head skipped, 9 timed steps each): full fine-tuning 871 ms/step median, 629 tokens/s, about 1,959 MB allocated after backward (weights about 475, gradients about 475, Adam about 949, buffers about 49), driver total 4.8 GB. LoRA 670 ms/step median (about 23% faster), 752 tokens/s, 1,327,104 trainable (1.06%), about 544 MB after backward (gradients 5 MB, Adam 10 MB), driver total 2.1 GB. Activations similar (528 vs 491 MB).
- **Grade: Shaky.** The build passed all 7 checks in about 12 minutes, with API-only lookups during the timed part, and the merge and the by-hand count were correct. But the training script did not freeze the base model until Claude pointed it out on request, which is a concept bug under the rubric. Not done: side-by-side sample responses (the LoRA run did not save a model); waived.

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

**Questions 8-12 graded (2026-12-14, closed book, 15:27-15:35, about 8 minutes; answers in `concept_answers.md`).**

- Q8 **Pass.** softmax(logits / T); T→0 approaches argmax (of the logits, not "parameters"), T→∞ approaches uniform.
- Q9 **Pass.** Right idea; name the reason: the causal mask means only the last position attends to every token. Classification is not sampling.
- Q10 **Shaky.** Diagnosis right (overfitting: the model memorises a small corpus). Missing the most practical fix, early stopping on validation loss (which item 7's best-checkpoint saving already does), and others: dropout, fewer epochs or a lower learning rate, a smaller model. Shuffling the data does not fix overfitting.
- Q11 **Pass** (regraded 15:39). Your answer states the change precisely: no gradient from the loss of predicting prompt tokens. At 15:39 you added that prompt tokens still receive gradients through attention, because answer tokens use their keys and values; that is correct, and it answers Claude's objection (prompt tokens stay as context, which is not a change, so it was not missing). Only gap: the reported loss becomes an average over answer tokens, so it is not comparable with an unmasked run.
- Q12 **Pass.** Rank bounds the rank of the update and sets the adapter's size, r × (d_in + d_out). Clarified at 15:38: you meant a fixed scale (plain alpha), where a bigger r does give a bigger update, since ΔW sums r rank-1 terms; that is correct, and it is why `alpha / r` (or rsLoRA's `alpha / sqrt(r)`) exists. Missing: B = 0 makes the wrapped model start exactly as the pretrained one, and only one of A, B can be zero, since if both were zero neither would get a gradient.

**Teaching sessions (Phase A step 4; plan in `teaching_plan.md`).**

- S1, appendix D, 2026-12-14 15:44-15:52. Pre-test 3/5 (Claude's own questions; the prepared bank was not ready yet). Right: why warmup (corrected: the issue is Adam's second moment estimated from few gradients, not momentum starting at zero), the cosine formula and its halfway value, mutating `param_groups` (not rebinding), and clip placement (after backward/accumulation and after unscale_, before step). Missed: warmup arithmetic (said 5e-4; it is 1e-4 + 5 · 9e-5 = 5.5e-4, forgot the ramp starts at initial_lr) and clip-by-norm scaling (said [1, 1] for [3, 4] with max_norm 1; it is [0.6, 0.8], since the whole gradient vector is rescaled by max_norm / norm and keeps its direction; [1, 1] is clip_grad_value_). Taught also: the book clips only after warmup (a choice), peak_lr read once from the optimizer, first cosine step equals the peak, warmup typically 0.1-20% of steps, the tricks fix stability not overfitting; modern practice (short linear warmup nearly universal; WSD schedules common). Check questions set for next time: [6, 8] with max_norm 5; warmup 2e-5 to 2e-4 over 4 steps, steps 0-4; peak_lr read inside the loop.
- S1 check questions, 2026-12-14 evening (posed 22:25, answered by 22:45). C1 **Half**: [6, 8] with max_norm 5 → [3, 4] right; with max_norm 20 said a quarter of that, but the norm (10) is under max_norm so the gradient is unchanged; clip_grad_norm_ only scales down (factor min(1, max_norm / norm)). Second miss on clip-by-norm, after S1's [1, 1]. C2 **Pass**: increment 4.5e-5 and steps 0-4 = 2e-5, 6.5e-5, 1.1e-4, 1.55e-4, 2e-4, after self-correcting an off-by-one. C3 **Partial**: saw that peak_lr picks up the previous step's LR, but did not state the effect: from step 1 peak_lr equals initial_lr, so warmup never rises (LR stuck at 2e-5), and cosine then compounds its factor each step, decaying from 2e-5 faster than intended. Clarification asked (not a lookup): where peak_lr comes from; D.4 builds AdamW with lr=peak_lr and train_model reads it back once before the loop. Clip re-check carried into S2 as Q0: [0.3, 0.4] with max_norm 1.
- S2, 5.1-5.2, 2026-12-15. Pre-test posed 00:09; answered 01:39-01:42. Q0 (clip re-check, [0.3, 0.4] with max_norm 1) **Miss**: said [0.6, 0.8]; the norm 0.5 is under max_norm, so the gradient is unchanged. Third miss on clip-by-norm only scaling down. Q1 **Pass**: ln 50257 ≈ 10.8 at init, perplexity exp(loss) = 50,257. Q2 **Pass** (answered 01:43): softmax runs over the last dimension (the vocab); over another axis the denominator sums over the wrong values, so the outputs are no longer next-token probabilities. This closes item 4's softmax-axis concept bug. Q4a **Partial**: described a modern loop (accumulation, loss scaling, LR set before step, optional eval) instead of the book's; missed zero_grad (planted bug #5 in item 4). Q4b **Partial**: model.eval() turns dropout off; missed torch.no_grad(), model.train() afterwards (planted bug #3) and evaluating only eval_iter batches. Q3 (loss and perplexity arithmetic) and Q5 (loader shuffle/drop_last) dropped. Your feedback: the questions were API recall, arithmetic or basic recall ("dumb questions, I know all this well enough"); the misses were recall slips on things you fixed yourself in item 4. Asked during the session: how the gradient norm relates to update size; answered (SGD: |Δw| = lr·|g|; AdamW roughly normalizes the scale away, so clipping mainly protects m and v from spikes). No teaching block and no check questions.
- Phase A stopped after S2, 2026-12-15 01:42, at your request: you don't need this much depth with modern AI tools, and would rather start pretraining and learn from what you get wrong. Open gap to watch in Phase B: clip-by-norm only scales down (step 7).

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
  - **Changed 2026-12-13, at your request, for bug hunts from item 8's redo on:** you fix the file yourself in a 30-minute timebox; running and debugging are allowed; Claude gives no answers or hints during it. Pass = the check file passes in full within 30 minutes, with a list of the bugs you fixed. Otherwise Fail. Earlier grades stand.
- **Whole book:** skip it if every Core item is Pass and at most one Secondary item is Shaky (waived items don't count). Otherwise read only the chapters or sections graded Shaky or Fail.
- Item 1 is already Pass on concept.

## 7. What to bring back

- Your code (one folder per item).
- The log.
- Your bug lists from before you ran anything.
- `concept_answers.md`.

## 8. Chapter 3 plan and progress

### Where you are (2026-12-08)

- [x] Step 1: Claude taught all of ch3, checked against the book's public notebook.
- [x] Step 2: concept questions 1-4 pass (4 for its attention part only; 1 on the second attempt).
- [x] Step 3: cold rewrite of item 2 passes 8/8 with no lookups. Item 2 is now a **Pass**.
  - At most 18 min by message times. Claude wrote the imports, the original `__init__` and `main`; you wrote `forward`.
  - The first test run was 4/8: Claude's `triu` mask (`True` = blocked) met your `mask == 0`, which is right for `tril`. Not counted as a concept bug, because Claude changed the convention from your first version.
- [ ] Step 4: skim the book, sections 3.4-3.6. Optional now that item 2 is a Pass.
- [ ] Step 5: build past the book.
  - [x] KV cache (2026-12-08): `MHA/mha_kv.py` passes 8/8 in `MHA/test_kv.py`. The first version took the mask rows from the top (`[:T]`) instead of the new tokens' rows; you found it yourself.
  - [x] Grouped-query attention (2026-12-08): `MHA/mha_gqa.py` passes 8/8 in `MHA/test_gqa.py`.
  - [x] RoPE (2026-12-09): `MHA/mha_rope.py` passes 8/8 in `MHA/test_rope.py`, using neighbouring pairs. The last bug was that `_rot_q_k` built the rotated q and k but never returned them (a rebound local name doesn't change the caller's tensor).
  - [x] QK-norm (2026-12-10): `MHA/mha_qknorm.py` passes 8/8 in `MHA/test_qknorm.py`. You worked through the concepts (why logits grow, why the gain is multiplicative, why q and k each get a weight once RoPE comes after the norm); the three `nn.RMSNorm` lines were AI-written at your request.
  - [ ] Optional: sliding-window attention.
- [x] Step 6: item 3 (2026-12-10): **Shaky**, 15/15 after fixes. Details under item 3.

Section 9 is safe to read now.

### The plan

You chose to have Claude teach ch3 rather than read it. The teaching covers everything the book treats as crucial, not only the gaps item 2 exposed.

### Step 1: Claude teaches ch3 (done 2026-12-07)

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

Answer questions 1-4 from section 5 in `concept_answers.md`. Question 1 (BPE) is carried over from ch2, where it was never answered.

First attempt (2026-12-07): questions 2, 3 and 4 pass, and question 1 is a redo. Second attempt (2026-12-08): question 1 passes. Question 4 was graded only on attention dropout; the other places come with ch4.

### Step 3: Cold rewrite of item 2 (20 min, timed)

- Start from a blank file, `MHA/mha_cold.py`, with no notes, no AI and no looking at `mha_manual.py`. PyTorch docs are fine.
- The test needs these names:
  - The class `MultiHeadAttention(d_in, d_out, context_length, dropout, num_heads, qkv_bias=False)`.
  - Layers called `W_q`, `W_k`, `W_v` and `W_o`.
  - Softmax called as `F.softmax`.
- Then run the test. It must pass 8/8:

```bash
uv run python LLM_from_scratch/MHA/test_mha.py mha_cold
```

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

## 9. Ch3 notes and feedback (answers inside: read after the rewrite)

### What to watch

These slipped during the teaching and were corrected:

- **Direction of attention:** `A[i, j]` is how much token i attends to token j. Row i is the receiver, column j is the source. Output i is the sum over j of `A[i, j] * V[j]`, which is `A @ V`. Mixing this up is the `Aᵀ @ V` bug.
- **Where asymmetry comes from:** with `X @ X.T` the scores are symmetric, and only the softmax makes the weights asymmetric. With `Q @ K.T` the scores are already asymmetric.
- **Variance and standard deviation:** `q · k` sums `d_k` products, so its variance is `d_k` and its typical size is `√d_k`. Dividing by `√d_k` divides the variance by `d_k`, which gives 1.
- **Overflow and saturation are different problems:**
  - Overflow: `exp(100)` is `inf` in float32, so a naive softmax gives `nan`. Subtracting the max first fixes it, and `torch.softmax` handles it.
  - Saturation: large gaps between scores push the weights to nearly one-hot, and the gradient `a(1 - a)` vanishes. The `√d_k` scaling fixes this one.

### What you got right

- Scaling by `√d_out` instead of `√head_dim` makes attention too even (SD of `√(1/12)`, about 0.29, for GPT-2's sizes).
- Zeroing after the softmax without renormalizing still leaks the future through the denominator, and the causality test catches it.
- Dropout on the scores doesn't remove a token, because `exp(0) = 1`.
- `.view(B, H, T, head_dim)` has the right shape but mixes features with time steps. A test with `T = 1` can't see the bug.
- Going from 1 head to 12 keeps the parameter count of `W_q`. Each head gets 64 features instead of 768.

### Concept question feedback

- **Question 2 (pass):** also say why the variance is `d_k` (the dot product sums `d_k` terms).
- **Question 3 (pass):** name the damage: rows don't sum to 1, and future tokens leak in through the denominator.
- **Question 1 (first attempt: redo; second attempt: pass, but also name the vocabulary problem in the last point):**
  - BPE starts from single bytes and repeatedly merges the most frequent adjacent pair. GPT-2: 256 bytes + 50,000 merges + 1 end-of-text token = 50,257.
  - There is no UNK token. Unseen words break into smaller known pieces, down to bytes, so any text can be encoded and decoded back exactly. UNK is what word-level tokenizers need.
  - Pieces come from frequency, not meaning: GPT-2 splits `choco-milk` into `ch`, `oco`, `-`, `mil`, `k`.
  - GPT-2 doesn't merge across words. `I am` is two tokens, `I` and ` am`.
  - Word-level gives fewer tokens per text, not more. Its problem is a huge vocabulary that still misses new words.
- **Ch4 questions (2026-12-10), answered right after Claude covered the material:**
  - **Question 4 (pass, now in full):** you named the attention weights and both branch outputs. Missing: the dropout on the embeddings (after `tok_emb + pos_emb`). Also say it again: dropout is off at inference (`model.eval()`).
  - **Question 5 (first attempt: redo; redo the same night: pass).** Redo: post-LN normalizes after the residual add, so the residual path isn't untouched and gradient flow suffers. To sharpen: in pre-LN the gradient reaches early layers through pure additions; in post-LN it has to pass through every LayerNorm on the way down, which can shrink or distort it, hence warmup. First-attempt feedback: the stability reason was wrong. Post-LN also feeds normalized inputs to every sublayer, because each block's output is normalized. Also, post-LN normalizes the *sum* `LN(x + f(x))`, not just the sublayer output.
    - The real difference: in pre-LN the residual path `x -> x + f(LN(x)) -> ...` is an untouched identity line from the embeddings to the final norm. Gradients reach early layers directly through the additions.
    - In post-LN every path goes through a LayerNorm after each block, so early layers get gradients through a chain of norms. Gradients near the output are large at init, which is why post-LN needs learning-rate warmup and diverges more easily (Xiong et al., 2020).
  - **Question 6 (pass):** add the mechanism. The derivative of `x + f(x)` is `1 + f'(x)`, so the gradient always has a direct `1` term that doesn't shrink through depth. The book's demo: without shortcuts, gradient size in the first layers of a 5-layer MLP drops toward zero.
  - **Question 7 (pass):** add the numbers and why it costs. It saves vocab x emb_dim = 38.6M parameters, about 24% of GPT-2 small. The cost: one matrix has to serve two roles, "what does this token mean" (input) and "which token comes next" (output), which can hurt quality. Original GPT-2 ties them; the book's model doesn't, it only counts 124M as if tied. Large models usually untie; small ones often tie.
