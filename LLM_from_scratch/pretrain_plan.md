# Plan: "I can pretrain an LLM from scratch, a vanilla softmax model and a KDA + GQA hybrid, with a Haiku-class assistant or worse"

Written by Claude, 2026-12-13, revised 2026-12-13, for you to review. Sequential: finish each step's "done when" before the next.

**What the claim means.** You can build a decoder-only LLM, once with plain softmax attention and once as a KDA + GQA hybrid, together with its data pipeline and its training loop. You can pretrain both from random weights to a known-good loss, and debug them, with no stronger AI help than a Haiku-class model for boilerplate and API lookups. Concept work is yours.

**Help rules from Phase B on.** Allowed: API docs, a Haiku-class assistant for boilerplate, plotting and test scaffolding written from your spec. Not allowed: a stronger model writing or debugging the model, the loop or the schedule. Claude only grades and logs.

Revised 2026-12-14: Phase C uses Muon + AdamW. Phase B stays AdamW, because the llama2.c reference it must match was trained with AdamW.

## Phase A: Finish the book, revise, exercises (about 4 hours)

Finish the remaining items first, robustly; the rereads come after.

1. **Item 8 redo** (30 min, timeboxed): `Extras/train_extras_v2.py`, 6 planted bugs. You fix it yourself; running and debugging are allowed; Claude gives no answers or hints during the 30 minutes. Pass = `test_extras_v2.py` 7/7 and a correct schedule plot within 30 minutes, with a list of the bugs you fixed.
2. **Item 9, LoRA** (45 min): as specified in the test-out file, applied to item 7, compared with full fine-tuning.
3. **Concept questions 8-12** (30 min), closed book.
4. **Teaching sessions instead of rereads** (about 1.5 hours, revised 2026-12-14 at your request): Claude teaches the Shaky and Fail sections in five short sessions (appendix D; 5.1-5.2; 5.3-5.5; 7.3; chapter 4's 4.2, 4.3, 4.5, 4.6). Each session: a 5-question pre-test, then Claude teaches what you missed plus the book's crucial background, then 3-4 check questions. Questions come partly from the companion book (`Test_Yourself_on_Sebastian_Raschka's_Bui.pdf`). Session list: `teaching_plan.md`. Stopped after S2 on 2026-12-15 (S3-S5 dropped).
5. **Final check** (about 45 minutes, closed book): a 30-minute timed hand-write (transformer block forward, `generate` with temperature and top-k, the loss from logits; Claude asks for your names first and writes a behaviour-only check file), then a 15-minute quiz across the sessions, including companion-book questions and Q10 again. Pass = the checks pass within time and the quiz is right with at most one slip; then the book is done. Otherwise, re-teach only what was missed and repeat just that part. Dropped 2026-12-15: you went straight to Phase B, whose steps 6, 7 and 9 cover the same ground (model forward, loss, generate).

## Phase B: Vanilla softmax LLM, pretrained properly, locally (8 GB M1, 5-10M parameters)

6. **Model** (1-2 hours): your own decoder-only softmax-attention model, with configurable sizes. Pick the config to copy one of Karpathy's llama2.c TinyStories setups exactly (data, tokenizer, model size, context length), so that the validation loss in llama2.c's README is the external target. Note: at 5-10M parameters, GPT-2's 50k vocabulary would put most parameters in the embedding table. Use a small vocabulary like llama2.c's. Done when: shapes and causal masking pass tests, and the parameter count matches the chosen config.
7. **Training loop** (2-3 hours): AdamW with weight-decay groups (no decay on biases, LayerNorm and embeddings), linear warmup plus half-cosine decay, global-norm clipping after unscaling, gradient accumulation, mixed precision where supported, evaluation, logging, and checkpoints holding model, optimizer, scaler, step and RNG states. Done when: it overfits one batch; the schedule matches hand-computed values at step 1, end of warmup and the last step; and a run interrupted and resumed from a checkpoint matches the uninterrupted run exactly.
8. **Data pipeline** (1-2 hours; AI may write it, you verify): tokenize with the tokenizer chosen in step 6, write uint16 token shards, a memory-mapped loader of random windows, a held-out validation shard. Done when: decoded batches read as text, inputs and targets are shifted by one, and the token count matches the shard sizes.
9. **Sampling** (30 min): generate with temperature and top-k from a checkpoint.
10. **Local pretraining run** (hours, run by you, not Claude): Done when: the validation loss lands near the llama2.c README value for the copied config, the curve has no unexplained spikes, and samples read like TinyStories.

## Phase C: KDA + GQA hybrid, 3:1, same scale

11. **Muon** (2-3 hours): learn and build Muon: momentum, then Newton-Schulz orthogonalisation of each 2-D update; which parameters go to Muon and which to AdamW; learning-rate and weight-decay settings. Done when: your Newton-Schulz output has near-orthogonal rows on random matrices (singular values near 1), and the vanilla model from step 10 retrained with Muon + AdamW (same data, tokens and size) is plotted against the AdamW run, and you can explain the difference.
12. **Hybrid model** (2-3 hours): port your own KDA layer from `/Users/id19/Programming/AI_research/SA_JEPA` (`layers/SSMs/`, with its reference version and tests) and build a stack of 3 KDA layers to 1 GQA layer. Open decision: on GPU, either use flash-linear-attention's `chunk_kda` kernel, tested against your own reference (Claude recommends this), or keep your PyTorch chunkwise version and accept the speed. Done when: the fast KDA equals the slow reference on small inputs, and the parameter count matches the vanilla model within a few percent.
13. **Local hybrid run**: same data, tokens and parameter count as step 10, trained with Muon + AdamW. It is compared with the vanilla model trained with Muon + AdamW (from step 11), so the only difference is the architecture. Done when: both curves are plotted together and you can explain the difference.

## Phase D: Scale up

14. **Colab, single GPU**: a larger vanilla and hybrid pair on FineWeb-Edu `sample-10BT`, checkpoints on Drive, resumed across Colab disconnects. Done when: resumed runs match uninterrupted ones, and the vanilla run lands near a published reference for its size and token count (e.g. nanoGPT / llm.c curves).
15. **Modal, multi-GPU (DDP)**: only after step 14's resume is exact. Covers splitting data per rank, gradient sync with gradient accumulation (`no_sync`), checkpoints and logging from rank 0 only, and seeding per rank. Done when: a DDP run tracks the single-GPU loss curve at the same global batch size.
16. **Write-up**: curves (vanilla vs hybrid at each scale), samples, what broke and how you found it. This is the article.
17. **Optional: full GPT-2 124M reproduction**: about 10B FineWeb tokens needs roughly 100 hours on a T4, so it means renting a single A100 or H100 for about 10 hours. Target: llm.c's GPT-2 124M validation loss and HellaSwag.

## Phase E: The test of the claim

18. **Exam, one sitting, about 4 hours**: a blank repo, API docs and a Haiku-class assistant only. Build the vanilla model, loop and data pipeline, and pretrain about 10M parameters on TinyStories to a validation loss Claude sets in advance, within the time. Claude grades from the code, the curves and a log of every lookup. Pass = the claim is true. The hybrid runs in Phases C-D are the evidence for the hybrid half of the claim; the exam does not repeat KDA, which you have already built by hand.
