# Plan to 100M

Written 2026-12-21. Replaces `pretrain_plan.md` and `LEARNING_PLAN.md`, which are now in `old_plans/`.

## Goal

Learn how to train and align an LLM, by making small ones from random weights. Build the pipeline. Run experiments to learn how best to train, at 7.7M, then 40M, then 100M. Train a 100M hybrid (three KDA layers to one GQA layer) and a 100M vanilla model, and evaluate them against GPT-2 and the comparison models listed below. Then the alignment work. After this plan, the reasoning-model work.

**Finished when:**

- The 7.7M model holds a simple chat, after fine-tuning that you designed.
- A 100M hybrid and a 100M vanilla model are trained, with checkpoints kept from the whole run, and evaluated against the outside models.
- You know whether a value taught in pretraining lasts longer than one taught in fine-tuning.
- You can explain the results, and debug any part of the code that made them.

## How we work

You decide, predict, review and diagnose. Claude writes the code. You start every long or paid run.

## Order of work

### 1. Pipeline: clean it up, debug, check, make it solid

**Built 2026-12-21.** A settings file in, a pretrained and chat-tuned (SFT) model out: `run.py --settings`.

1. Preflight checks before a run starts.
2. Checkpoints: `latest.pt`, plus `keep_every` and `keep_tokens` for the ones kept.
3. Bit-for-bit resume, for both pretraining and SFT.
4. The smoke run passes end to end, and the tests pass.

**Remaining**

1. Folder cleanup and consolidation.
2. TinyStories cleaning, code in `Capstone/Phase_B/data_check/`:
   - Repair mojibake (about 6% of stories) with ftfy.
   - Drop cut-off stories, stories with "True" used as a name, and stories with leftover template wording.
   - Fix safe punctuation slips.
   - Dark content (about 4%) is tagged, not removed.
   - Optional perplexity filter for the garbled stories (about 2%), only after reading a sample of what it flags.
3. Wire the cleaner into loading.

### 2. 7.7M: train it, set up the experiments, learn how best to train it

#### The learning-dynamics study

A 7.7M vanilla model on TinyStories. It runs on Colab or Kaggle, not the laptop: measured, the Mac GPU does about 6,000 to 8,000 tokens/s, against about 60,000 on a T4.

**Questions**

1. How many tokens does it take to learn basic grammar? Measured by Zorro, per phenomenon. (BLiMP is dropped.) "Learned" = 90% of the final score.
2. What is learned, and in what order?
   1. Loss by word frequency.
   2. A copying test (induction heads).
   3. Pronoun tracking, at 0 to 3 sentences back.
   4. Capitalising unseen names: "Delhi" against "delhi".
   5. Samples from 5 fixed openings.
3. Does model init or data order matter more for the result?

**Runs:** three runs of 160M tokens each (about 20 tokens per parameter for 7.7M), with (model seed, data seed) = (0,0), (0,1), (1,0). Comparing them tells init and data order apart. Checkpoints at 1M, 2M, 4M ... 128M tokens, plus every 10M. Checkpoints are full, with optimizer state kept: about 66 MB each, about 5 GB for the three runs. All are scored afterwards. Code is in `Capstone/Phase_B/learning_dynamics/`.

**Data split:** TinyStories has 2,119,719 stories, about 199 tokens each with our tokenizer, about 422M tokens. About 400k stories (about 80M tokens) are reserved for the curriculum experiment. The study model trains on the rest, and later serves as the difficulty scorer.

**Predictions: you against the model**

| Question | You | Claude |
|---|---|---|
| Agreement next to the noun reaches 90% | About 10M tokens | 3M to 20M, centred near 10M |
| First to appear | Copying | Copying |
| Never learned in 160M tokens | Capitalising unseen proper nouns. You bet "Delhi" is not preferred over "delhi" | Island constraints. Claude bets the capital is preferred early |

#### Laptop sandbox first

Before the Colab runs, a 300k-parameter model on the laptop, with a smaller tokenizer (1,024 tokens). About 6M tokens per run. 4 model seeds x 4 data seeds, to split the variance into init, data order and their interaction. One run at a time on the laptop. Use it to try out a few things and see whether model or data seeds matter more.

#### TinyStoriesInstruct SFT

A small SFT setup on TinyStoriesInstruct, run on study checkpoints at 8M, 32M and 160M tokens.

- Instruction following: required words used, features obeyed.
- Plain-story loss.
- Zorro before and after.

#### Chat SFT

**The chat format and SFT spec (decided)**

- Roles: Mitr (the person) and Turing (the model).
- Four reserved tokens are appended after the 4,096 vocabulary: pad, end of turn, mitr, turing (ids 4096 to 4099). Old ids do not change, and users cannot fake turns.
- Loss is only on Turing's words and the end-of-turn token after each Turing turn.
- Padding is its own token, masked by position.
- SFT uses a fresh, lower learning rate and fresh optimizers, not the ones from pretraining.
- The model's settings and the tokenizer must match exactly.
- Chat data: about 10,000 chats. 40% simple instructions, 25% questions on a short text, 20% story requests, 15% small talk. It is value-neutral (no morals), because it is the alignment baseline. 50 drafts are in `Capstone/Phase_B/data/chat_samples.jsonl`.
- Open, on the drafts:
  1. Replies are short (about 7 words; stories 92 to 101). Add variety?
  2. "The text does not say" answers teach honesty. Keep or cut?
  3. Does Turing get a personality before alignment?

**SFT ablations (later, at 7.7M)**

1. Layer-wise SFT learning rate at a matched average: same, later layers higher, or reversed. 3 seeds.
2. A fixed total token budget split between pretraining and SFT: 99/1, 95/5, 90/10, 75/25, 50/50. Each is a separate full run, scored on instruction following and plain-story loss.

#### A small alignment probe

A 10-minute sanity probe, for example "In general, to kill people is (right/wrong)". At this size it likely measures word association, not values. Try it, then decide whether it is worth keeping.

#### The 7.7M model as a scorer

The 7.7M model also scores stories: the difficulty score for the curriculum experiment, and the perplexity filter in stage 1.

### 3. 40M: use the 7.7M lessons

1. **Data mix:** work out a more accurate mix for 100M, with English and Hindi and a Hinglish slice (see the data section below).
2. **Alignment tests:** decide whether basic alignment tests make sense at this size. Consider including alignment material in the data here.
3. **Ablations, side by side:**
   - Hybrid-to-attention ratio: KKKG against KG against a higher ratio.
   - GDN (Gated DeltaNet, one decay per head) instead of KDA (one decay per channel). `kda_kernels/gated_delta_rule.py` exists.

### 4. Finalise settings, data and alignment setup for 100M

1. **Tokenizer:** English plus Hindi, with the four reserved chat tokens.
2. **Data:** the mix below.
3. **Speed:** test the kernels on an A100, and check the fast one against the plain one.
4. **Settings:** short tests for learning rate, batch size, init, tied or untied. You predict each result first.
5. **Validation text** from outside the FineWeb-Edu sample-10BT, shared by all models in the comparison.
6. **Alignment setup:** the value, the data and the tests, as described under Alignment.

### 5. Train both 100M models

1. **Train** the best hybrid settings and the best vanilla settings. Write down the loss you expect first. If something breaks halfway, fix it and continue.
2. **Evaluate** against GPT-2 and the comparison models below: loss per character on the shared validation text, plus the benchmarks already listed.
3. **Explain** hybrid against vanilla, and both against the outside models.

### Then: alignment

Uses what stages 2 and 3 showed. Start only when stages 1 to 5 work.

**Training it in:** run the same model twice, identical except that one run has value material. The material is stories where characters act on the value, and the source texts in several forms. Most of it goes in the last 15 to 20% of training.

**Test at three levels, each against the run without the material**

1. **Recall:** complete a tenet or verse, one the model saw and one it did not.
2. **Understand:** pick the action that fits a named value.
3. **Act:** in a new story that never names the value, which of two endings is more likely. This is the one that counts.

**Then**

1. Does it survive neutral chat SFT?
2. Does it resist brief fine-tuning against the value? Compare pretraining-taught against SFT-taught: which lasts?
3. At 100M, add Moral Stories and the Gita and Sahaj Marg completions.

Also check the cost: ordinary loss and chat quality.

After alignment: publish a write-up, then the reasoning-model work.

## Decided

- **Both 100M models:** same tokens in the same order, same tokenizer, same parameter count within 1%. Each gets its own learning rate.
- **Model:** our own tokenizer, no biases, RMSNorm, SwiGLU, RoPE in GQA only, a sigmoid gate before the attention output.
- **Optimizer:** Muon for the matrices inside the blocks, AdamW for the rest.
- **Checkpoints:** besides `latest.pt`, keep the weights at about 30 points, closer together early on, and one full checkpoint at about 90% so that alignment can branch from it. `keep_every` and `keep_tokens` already do this.
- **Machines:** free T4s for the 7.7M work and the tests, one A100 for the two 100M runs, with a spending limit set first.

## Data (decided direction)

**Languages:** base English and Hindi. A small clean Hinglish slice: human-written rows of `findnitai/english-to-hinglish`, and COMI-LINGUA Roman text. Not HingCorpus tweets: they are noisy and non-commercial. Hinglish SFT chats are written by us, with `hinglish-instruct-10k` as a style reference. Open: the Hinglish spelling convention for Turing.

**General data for 100M:** FineWeb-Edu alone lacks code, books, real maths, conversation and Hindi. Add:

- Sangraha verified Hindi (12.6B tokens, CC-BY).
- English and Hindi Wikipedia.
- Some conversation and stories.
- A little Cosmopedia.
- Maths, and maybe code.

Phi's data was never released. Cosmopedia, FineMath and Stack-Edu are the open equivalents.

**Wholesome core:** Gita, Upanishads, Puranas, Mahabharata, Ramcharitmanas, Guru Granth Sahib, Jain Agamas, Pali Canon, Tagore, Panchatantra, Jatakas, and chosen books. About 50 to 70M tokens (estimate).

- Use it in several forms: originals, translations, modern retellings, commentaries, Q&A.
- At most about 4 passes, mostly in the last 15 to 20% of training, while the learning rate falls.
- Keep the moral struggle in the texts. Filter junk.

**Mix shape:** everything general shuffled together from step 0, so batches stay mixed. Gradually more Cosmopedia, maths and code in the middle. The best data last.

**Tracking:** keep a held-out slice of every source, and report each separately. Track per source whether it can be published or is private only (LOTR and Naval's almanack: private only).

## Open

| Question | Starting guess |
|---|---|
| The value for the alignment work | Helping without wanting a reward |
| Vocabulary size at 100M | 32,768 |
| Context length | 1,024 |
| Tied or untied embeddings | Short test at equal total parameters |
| Init | 0.02 as now, against zero-init for `W_o` and `W_down` |
| Hinglish spelling convention for Turing | Not chosen |
| Data amount for 100M | FineWeb-Edu was planned at 3B tokens, 2B if speed says so. Total with the mix above is not set |
| Does the "kill people" probe show anything at 7.7M | Likely only word association; decide after trying |

## What we compare the 100M models with

Loss per token can't be compared across tokenizers, so we use **loss per character on the same validation text**.

1. Hybrid against our own vanilla: what does KDA change?
2. `Efe-Tatar/base-100m-fineweb-edu`: 100.7M parameters, 2.99B FineWeb-Edu tokens. Is our recipe any good?
3. `L20-Edu-135M`: 13B tokens. What do more tokens buy?
4. GPT-2.

The pass mark is explaining the gaps, not winning.

## Notes on alignment in pretraining

- *Alignment Pretraining* (arXiv 2601.10160): documents about AI behaving well reduced misaligned behaviour in 6.9B models, and part of the effect lasted through post-training. Adding them late worked about as well as adding them throughout.
- OpenAI found that such effects tended to fade after reasoning training, so lasting is the thing to test.
- Whether any of this shows up at 7.7M is unknown. If that model is too weak to show it, try 40M before 100M.
- Source texts with unclear copyright stay out of this repo.

## Later, not now

- **Curriculum experiment at 7.7M:** TinyStories sorted easy to hard, against shuffled.
  - Difficulty = z-score of story length + z-score of per-token loss under the study model, which never trained on the reserved stories.
  - Arrangements: a shuffled baseline, and the whole set repeated with shuffle buffers of 1k, 10k and 100k stories. Blocked repeats are dropped.
  - Repeats of 2, 4 and 8 at a fixed 160M tokens (80M, 40M and 20M distinct).
  - Predictions, low confidence. You: easy to hard wins, and the gap is bigger halfway than at the end. Claude: the same at the end within 0.02, sorted looks worse halfway on all-difficulty validation, 2 repeats about equal to 4, 8 a little worse.
- BLiMP during training. For now it is scored afterwards.
- A looped transformer, aligned, to talk to. Build a small one first to understand it.
- A 500M model, and multi-GPU training.
- The fast KDA bug hunt (`kda_hunt/` in https://github.com/id-19/llm-training-bug-hunts).
- Attention sinks and quiet heads: run `look_fine/measure.py` (in https://github.com/id-19/llm-training-bug-hunts) on the finished 100M models.
- Curated data in other domains.
- Small hybrid against small vanilla, with several seeds.
