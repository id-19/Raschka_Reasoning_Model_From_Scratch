# Plan: "I can pretrain an LLM from scratch, a vanilla softmax model and a KDA + GQA hybrid, with a Haiku-class assistant or worse"

Written by Claude, 2026-12-13, revised 2026-12-13, for you to review. Sequential: finish each step's "done when" before the next.

**What the claim means.** You can build a decoder-only LLM, once with plain softmax attention and once as a KDA + GQA hybrid, together with its data pipeline and its training loop. You can pretrain both from random weights to a known-good loss, and debug them, with no stronger AI help than a Haiku-class model for boilerplate and API lookups. Concept work is yours.

**Help rules from Phase B on.** Allowed: API docs, a Haiku-class assistant for boilerplate, plotting and test scaffolding written from your spec. Not allowed: a stronger model writing or debugging the model, the loop or the schedule. Claude only grades and logs.

Revised 2026-12-14: Phase C uses Muon + AdamW. Phase B stays AdamW, because the llama2.c reference it must match was trained with AdamW.

Revised 2026-12-15, at your request: Phase A ended after teaching session S2, and you go straight to the hybrid. The separate vanilla phase is gone: vanilla is the same model with every layer set to softmax attention, trained through the same pipeline as the baseline. Both use Muon + AdamW.

Revised 2026-12-16, at your request: Claude builds the Phase B model (step 7) and the training loop (step 8, starting from your train_v2, with PyTorch's own Muon). The exam is unchanged.

Revised 2026-12-17, at your request: Phase B ends by Sunday 2026-12-20. You write the training step, optimizer setup, learning-rate schedule and sampling in the real files; PyTorch's own Muon and AdamW are used; a 5-10M proof run on the Mac comes first, then a ~124M vanilla model is trained on Colab or Modal. A fast KDA kernel is optional, afterwards. Details: `Capstone/Phase_B/LEARNING_PLAN.md`.

Also 2026-12-17, at your request: Phases B and C are mostly merged. The pipeline for every model is now your Mac (small proof run), then Colab, then Modal. Phase B ends with the ~124M vanilla run. Phase C is optimization (speed of the loop, KDA on NVIDIA cards, more than one GPU only if needed) and one bigger run, up to about 0.5B parameters. Its size and token count are set after the speed test, so that enough of the 20-30k rupees is left for the reasoning model. This replaces steps 11 to 14 where they differ.

## Phase A: Finish the book, revise, exercises (about 4 hours)

Finish the remaining items first, robustly; the rereads come after.

1. **Item 8 redo** (30 min, timeboxed): `Extras/train_extras_v2.py`, 6 planted bugs. You fix it yourself; running and debugging are allowed; Claude gives no answers or hints during the 30 minutes. Pass = `test_extras_v2.py` 7/7 and a correct schedule plot within 30 minutes, with a list of the bugs you fixed.
2. **Item 9, LoRA** (45 min): as specified in the test-out file, applied to item 7, compared with full fine-tuning.
3. **Concept questions 8-12** (30 min), closed book.
4. **Teaching sessions instead of rereads** (about 1.5 hours, revised 2026-12-14 at your request): Claude teaches the Shaky and Fail sections in five short sessions (appendix D; 5.1-5.2; 5.3-5.5; 7.3; chapter 4's 4.2, 4.3, 4.5, 4.6). Each session: a 5-question pre-test, then Claude teaches what you missed plus the book's crucial background, then 3-4 check questions. Questions come partly from the companion book (`Test_Yourself_on_Sebastian_Raschka's_Bui.pdf`). Session list: `teaching_plan.md`. Stopped after S2 on 2026-12-15 (S3-S5 dropped).
5. **Final check** (about 45 minutes, closed book): a 30-minute timed hand-write (transformer block forward, `generate` with temperature and top-k, the loss from logits; Claude asks for your names first and writes a behaviour-only check file), then a 15-minute quiz across the sessions, including companion-book questions and Q10 again. Pass = the checks pass within time and the quiz is right with at most one slip; then the book is done. Otherwise, re-teach only what was missed and repeat just that part. Dropped 2026-12-15: you went straight to Phase B, whose steps 6, 7 and 9 cover the same ground (model forward, loss, generate).

## Phase B: KDA + GQA hybrid, 3:1, locally (8 GB M1, 5-10M parameters)

One codebase for both models. The hybrid is the target; vanilla (every layer softmax GQA) is its baseline and costs one config change.

6. **Data pipeline** (1-2 hours; AI may write it, you verify): TinyStories with a small vocabulary like llama2.c's (at 5-10M parameters, GPT-2's 50k vocabulary would put most parameters in the embedding table). Tokenize, write uint16 token shards, a memory-mapped loader of random windows, a held-out validation shard. Done when: decoded batches read as text, inputs and targets are shifted by one, and the token count matches the shard sizes.
7. **Model with a layer pattern** (2-3 hours): your own decoder-only model whose config takes a layer pattern, e.g. 3 KDA layers to 1 GQA layer, or all GQA for vanilla. Start from your own book GPT code and port your own KDA layer from `/Users/id19/Programming/AI_research/SA_JEPA` (`layers/SSMs/`, with its reference version and tests). Open decision: on GPU, either use flash-linear-attention's `chunk_kda` kernel, tested against your own reference (Claude recommends this), or keep your PyTorch chunkwise version and accept the speed. Done when: shapes and causal masking pass tests for both patterns, the fast KDA equals the slow reference on small inputs, and the hybrid and vanilla parameter counts match within a few percent.
8. **Muon + AdamW and the training loop** (3-4 hours): build Muon (momentum, then Newton-Schulz orthogonalisation of each 2-D update; 2-D block matrices go to Muon, embeddings, norms, biases and the output head to AdamW). Reuse your item 8 v2 loop and add what it lacks: weight-decay groups, gradient accumulation, mixed precision where supported, evaluation, logging, and checkpoints holding model, both optimizers, scaler, step and RNG states. Done when: your Newton-Schulz output has singular values near 1 on random matrices; the loop overfits one batch; the schedule matches hand-computed values at step 1, end of warmup and the last step; and a run interrupted and resumed from a checkpoint matches the uninterrupted run exactly.
9. **Sampling** (30 min): generate with temperature and top-k from a checkpoint.
10. **Local runs, hybrid vs vanilla** (hours, run by you, not Claude): same data, tokens and parameter count, both Muon + AdamW, so the only difference is the architecture. Optional pipeline check, minutes on the M1: train vanilla with AdamW on llama2.c's smallest TinyStories config and compare with its README validation loss (Claude checks the config numbers first). Done when: both curves are plotted together with no unexplained spikes, samples read like TinyStories, and you can explain the difference.

## Phase C: Scale up

11. **Colab, single GPU**: a larger vanilla and hybrid pair on FineWeb-Edu `sample-10BT`, checkpoints on Drive, resumed across Colab disconnects. Done when: resumed runs match uninterrupted ones, and the vanilla run lands near a published reference for its size and token count (e.g. nanoGPT / llm.c curves).
12. **Modal, multi-GPU (DDP)**: only after step 11's resume is exact. Covers splitting data per rank, gradient sync with gradient accumulation (`no_sync`), checkpoints and logging from rank 0 only, and seeding per rank. Done when: a DDP run tracks the single-GPU loss curve at the same global batch size.
13. **Write-up**: curves (vanilla vs hybrid at each scale), samples, what broke and how you found it. This is the article.
14. **Optional: full GPT-2 124M reproduction**: about 10B FineWeb tokens needs roughly 100 hours on a T4, so it means renting a single A100 or H100 for about 10 hours. Target: llm.c's GPT-2 124M validation loss and HellaSwag.

## Phase D: The test of the claim

15. **Exam, one sitting, about 4 hours**: a blank repo, API docs and a Haiku-class assistant only. Build the vanilla model, loop and data pipeline, and pretrain about 10M parameters on TinyStories to a validation loss Claude sets in advance, within the time. Claude grades from the code, the curves and a log of every lookup. Pass = the claim is true. The hybrid runs in Phases B-C are the evidence for the hybrid half of the claim; the exam does not repeat KDA, which you have already built by hand.
