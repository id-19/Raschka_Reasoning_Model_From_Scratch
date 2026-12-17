# Handover for Claude — Phase B tokenizer (2026-12-15)

Repo: `/Users/id19/Programming/AI_research/Raschka_Reasoning_Model_From_Scratch`. Resume the lesson here. Do not widen it.

## Status, end of 2026-12-16 (Claude) — read this first

**Resume at:** `LEARNING_PLAN.md`, rewritten 2026-12-17 to finish by Sunday 2026-12-20. One codebase: the user writes straight into the real files, Claude tests and optimizes. Claude's earlier versions are on the local branch `reference` (969c1af).

**Bug hunt:** over. 1 and 2 were solved by the user, 3 and 4 dropped; the folder is in the Trash.

**Built:**
- `text_loader.py`: `TextLoader(remote_names, local_paths)`; `next()`, `next(n)`, for loops, `random_sample(max_chars, weights, seed)`. Remote streaming works. `random_sample` also takes `per_piece`, the documents kept per block read: 20 by default (a good mix, for the tokenizer), 200 in `DataLoader` (faster, for training), where it is a setting. Remote TinyStories: about 7k characters per second at 20, 62k at 200. Batches through `DataLoader` with a 2,000-token vocabulary: about 27k tokens per second from remote TinyStories, 790k from the local FineWeb shard.
- `tokenizer.py`: SuperBPE, `train()` and `tokenize()`. 13/13 checks in `tests/test_tokenizer.py`. Trial on FineWeb, 2,000 tokens: 2.12 characters per token with the wall up throughout, 2.98 with it dropped at 1,600.
  - `PairTable.merge` now changes only the counts next to each match, and `best()` uses a heap whose entries may be out of date and are corrected at the top.
  - Training 1,600 to 2,000 tokens on 1M characters (both stages) went from 79.4 s to 4.5 s. It was 2.98 characters per token before and after, and 1,995 of 2,000 tokens are the same (the rest are presumably ties broken differently).
  - `tokenize(text, end_of_doc=True)` adds id 0.
  - `save(path)` and `MyTokenizer.load(path)` use JSON.
- `data_loader.py`: `DataLoader(text_loader, tokenizer, batch_size, context_length, max_chars, split, val_every, shuffle_blocks, weights, seed)`, with `batches(start_batch=0)`. 16/16 checks in `tests/test_data_loader.py`.
  - Documents come from `random_sample`, are tokenized with end-of-document, and are joined into one run of ids. No padding, no masking.
  - A document is "val" if a sha256 of its text modulo `val_every` is 0, else "train". Any other split raises ValueError.
  - Blocks of `context_length + 1` ids start `context_length` apart, so every id after the first is a target once. A short tail is dropped.
  - Blocks are shuffled through a buffer of `shuffle_blocks` blocks, using `random.Random(seed)`. Inputs are `block[:-1]`, targets `block[1:]`. An incomplete last batch is dropped.
  - Each call to `batches()` gives the same batches for the same arguments. `start_batch=n` regenerates and skips n batches without building tensors.

- `prefetch` in `data_loader.py`: loads batches in a background thread, up to 16 ahead, in the same order. Measured on remote TinyStories with the real tokenizer and the hybrid: waiting per step fell from 184 ms to 6 ms.
- `train.py` and `tests/test_train.py` (17/17 checks, one on MPS): the training loop, built by Claude from the user's `train_v2`. `TrainConfig`, `lr_factor`, `make_optimizers` (Muon for 2-D weights inside `blocks`, AdamW for the rest), `train_step` (micro-batches, fp16 scaler, one clip, skips both optimizers together), `evaluate`, `save_checkpoint` / `load_checkpoint` (one `latest.pt`, resume refuses changed settings), `train`. Run: `uv run --no-sync python train.py --model hybrid --data fineweb --steps 60` (add `--resume` to carry on); checks: `uv run --no-sync python -m tests.test_train`. Resuming replays and re-tokenizes the earlier text to find its place, so a long remote run resumes slowly.
- `train_tokenizer.py` and `tokenizer.json`: the real tokenizer, 4,096 tokens with the wall dropped at 3,200, trained on 4M characters each of TinyStories and FineWeb. Unseen text: 4.51 characters per token on TinyStories, 3.30 on FineWeb; under 0.1% unknown. Load it with `MyTokenizer.load("tokenizer.json")`. `tokenizer.json` was retrained on 2026-12-17 at 08:45 (vocabulary hash 236adf35). `tokenizer copy.json` is the earlier version (0ab4fe06), which the cached validation batches in `runs/` were made with; that cache is rebuilt by itself for the new tokenizer. The two give different ids, so don't mix their checkpoints or compare their losses directly.
- `model.py`, `kda_kernels/`, `tests/test_model.py` (16/16 checks, 2 of them on MPS): built by Claude at the user's request.
  - `ModelConfig` (HYBRID): vocab 4,096, context 512, layout `KKKG` x2 (8 blocks), embed 256, qkv 256, 4 heads, 2 kv heads (GQA only), d_ff 684, tied weights, KDA chunk 32. VANILLA is layout `G` with d_ff 784.
  - Parameters: HYBRID 7,706,752; VANILLA 7,704,832 (-0.025%).
  - Reviewed by Claude. The KDA convs keep PyTorch's default init (0.02 made the KDA output so small that its norm damped it). Both models drive the loss on one repeated batch from 8.4 to under 0.01 in 80 steps.
  - Forward and backward on the M1, batch 8: at 256 tokens the hybrid takes 355 ms (5.8k tokens per second) and vanilla 239 ms (8.6k); at 512 tokens, 725 ms and 518 ms. fp16 autocast gave no speedup on the M1, so use fp32 there and fp16 on Colab.
  - `kda_kernels/` is a copy of the three reference files from `SA_JEPA/layers/SSMs/reference/`, unchanged, plus an `__init__.py`. `model.py` imports only from it.
  - Cross-check against the user's `MultiHeadParallelKDA` with weights copied: largest difference 1.4e-14 in fp64, 6e-6 in fp32. Not kept in the folder.
  - Not written, by design: generation, KV cache, loss, optimizer, training loop, a flash-linear-attention adapter (one comment marks where it goes on CUDA).

- First look, 60 steps on local FineWeb at peak lr 1e-3, one run each, final val loss: hybrid 7.23 with Muon and 7.20 with AdamW; vanilla 6.74 with Muon and 7.10 with AdamW. So Muon helped vanilla and not the hybrid at this lr. Too short to judge the models; compare a few learning rates for each before a long run. With Muon a step takes about 465 ms (hybrid) and 345 ms (vanilla) at 8 x 256.
- Cause of the hybrid's slow start, found 2026-12-17: not Muon. KDA's `o_norm` made its output about 15 times louder than GQA's at init (size 0.63 against 0.04, token embeddings 0.32), so the embeddings were buried and training stalled at 7.19, the loss from word frequencies alone. Fix in `model.py`: `o_norm.scale` starts at 0.05, not 1. Val loss with Muon at peak lr 1e-3, FineWeb, 8 x 256: 60 steps, hybrid 7.23 before, 6.74 after, vanilla 6.74 (same on a second seed); 300 steps, one seed, hybrid 6.29 before, 5.44 after, vanilla 5.50. Reverse check: vanilla with GQA made 15 times louder stalls at 7.24. Moving W_a, W_b and the gates to AdamW changed nothing. Muting KDA in the fixed 300-step model raises val loss by 0.08, so KDA is used.
- Learning-rate sweep, 2026-12-17, Muon + AdamW, 300 steps of 8 x 256 on FineWeb, one seed, final val loss at peak lr 0.0003 / 0.001 / 0.003: hybrid 6.13 / 5.44 / 5.13, vanilla 6.12 / 5.50 / 5.30. Both are best at the highest lr tried, so the best lr may be higher still; 0.01 is untested. Vanilla at 0.003 had one gradient spike (norm 9.1 at step 23) and recovered. One seed and 300 steps do not settle which model is better.

**Decided:**
- The user asked Claude to have the model built. On 2026-12-16 they asked Claude to have the training loop built too, starting from their `train_v2` (fp16, loss and gradient scaling, PyTorch's own Muon for the block matrices + AdamW for the rest).
- No dropout. RoPE in GQA only (KDA has no position input). A sigmoid gate before W_o in both layer types, against attention sinks.
- RMSNorm and the KDA kernel run in fp32 (autocast off inside them), because a hand-written fp16 norm turns a token with one large value into zeros.
- KDA is slower than softmax below roughly 2,000 to 4,000 tokens on this Mac, so compare the two models at equal tokens and report time separately.
- Mixing: once the model trains, measure the time per step spent waiting for data. If loading is not the bottleneck, mix more (lower `per_piece`, higher `shuffle_blocks`). On FineWeb with the defaults, the shuffle buffer covers less than one visit to a part of the dataset, so start with `per_piece=20` there. A batch of 8 x 256 takes about 3 ms to load from the local shard. From remote TinyStories (real tokenizer, hybrid) the wait per step was 184 ms without `prefetch` and 6 ms with it; the older figure of about 76 ms came from a smaller tokenizer.
- Even mix by default; weights should match the model's training mix.
- The tokenizer works document by document. The data loader adds the end-of-document id.
- Stage 1 uses a word table without spaces. Spaces stay in the vocabulary as single characters until the wall drops.
- The sample doubles when the best pair's count is under 30 (the count, not the gap between pairs).
- Stream datasets, never download them.

**Open:** Test the flash-linear-attention kernel on Colab. No generation or cache yet. The word cache never shrinks, so cap it before a very large run. Characters and pairs share one `min_count`, though characters are only judged on the first batch. Rare characters become unknown; starting from bytes would fix that and Hindi (the user put Hindi off to Phase C). A pair clumped in one document can pass the count check.

**Concept check:** all five questions done. Q2 was too strict on which texts survive a wrong merge order, and Q3 needed an example. The idea to revisit: when two merges want the same symbol, the one learned first wins.

## How to help

The user drives concepts and decisions. Write low-level code only after the concept on the table is settled. One concept, one decision, then stop. Teach a new idea from the problem first. API facts are fine. Do not re-explain Phase B. Do not make them do parameter-count arithmetic. Do not write or debug the model, the training loop, or the schedule.

Out of scope, already retracted: Hindi, shastra, Sarvam, Colab, Modal, the $100 run, SFT.

## What this run is

A basic local Phase B run on an 8 GB M1. The pipeline is dataset-agnostic. FineWeb and TinyStories are sources to try together or apart. A bigger, deeper model goes with more data. Joint versus separate fits is which sources are passed in, not two code paths. Do not ask that again.

`datasets` is already a dependency. `transformers` loads models. Streaming is `load_dataset(..., streaming=True)`.

On disk: one FineWeb-Edu `sample/10BT` shard, about 2 GB, the first shard only:

`~/.cache/huggingface/hub/datasets--HuggingFaceFW--fineweb-edu/snapshots/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet`

TinyStories is not downloaded. Do not download anything unless they ask.

## Tokenizer already settled

Byte-pair encoding stores an ordered list of pairs. Encoding starts from characters and applies that list in order. Each rule is one left-to-right scan where a symbol is used in only one pair. Stop when every remaining pair of neighbors is absent from the list. Training recounts pairs, adds the single most common one, and rewrites the text. Training stops at a chosen vocabulary size.

They chose SuperBPE. The space stays a real symbol. It is a wall until the vocabulary reaches `t`. After `t`, the same merge loop may merge across spaces, until size `T`. `t = T` is ordinary byte-pair encoding. `t` and `T` are open. 200k is the SuperBPE paper's vocabulary for an 8B model. It is not this run. At width 288, a 32k table is about 9 million parameters and a 50k table is about 14 million, before any block. Do not reopen 200k.

The superword gain is more characters in one token. `the cat` can become one id only after the space wall drops.

They guessed an end-of-document seam between documents. End versus start is not formally closed. The seam is a reserved id, not a learned merge. A source switch is a document boundary, so the seam goes there too.

## Streaming already settled

`cursor = iter(ds)` once. `next(cursor)` returns the next row. On FineWeb-Edu the document is `row["text"]`. A second `iter(ds)` starts over. `StopIteration` means that source is finished. `dataset.iter(batch_size)` groups rows. The character batch is the loader's job.

A Parquet shard is read row group by row group. The cursor is a byte range in a column chunk, not a character offset. A local file and a hub URL become the same kind of cursor after init.

## Loader design already settled

One class. Init takes the sources and builds one cursor each. A disk path is one string. A hub dataset that needs a config name carries that name beside the id. After init the fetch loop only sees cursors.

Each source keeps:

- its cursor
- its own unread tail
- the count of characters fetched

The unit is characters. The user confirmed this. There are no tokens yet. Add `len(document)` once, when `next(cursor)` returns that document. Spending a tail later does not add it again. Ties break by list order.

The least-fetched choice, among sources that are not finished, decides which tail to continue. Call `next(cursor)` only when that tail is shorter than the batch. When every source is finished, the last batch is whatever tails remain.
