# Attention sinks in GPT-2 124M: our measurements against Ran-Milo, Ofek & Mendel 2026

We measured the attention sink in pretrained GPT-2 124M, loaded into our own implementation and run on mps with no BOS token. The probes were 20 Alpaca-format validation examples (all starting "Below", 50-76 tokens). The controls were 20 windows of 100 tokens of "The Verdict" starting mid-sentence, and 20 sequences of 100 random tokens. Sink share is the attention on key 0, averaged over second-half queries (t >= T//2), then over heads and sequences. The paper is Ran-Milo, Ofek & Mendel, "A Mechanistic Account of Attention Sinks in GPT-2", arXiv 2604.14722 (April 2026, ACL 2026 short), https://arxiv.org/abs/2604.14722.

Source note: the paper content below was read through a summarizing fetch of the arXiv HTML (v1). Quotes were not checked against the raw text, and the code repo (github.com/YuvMilo/MechanisticAccountofSinks) was not opened. Items marked **(inferred)** or **(not found)** are not confirmed by the paper text.

## Setup differences

| Item | Ours | Theirs |
|---|---|---|
| Model | Pretrained GPT-2 124M in our own implementation | HF `openai-community/gpt2` |
| Data | 20 Alpaca-format val examples, all starting "Below"; plus prose and random-token controls | 300 examples: 100 each from SST-2, GSM8K, HumanEval |
| Length | 50-76 tokens (probes), 100 (controls) | Exactly 40 tokens (examples with fewer are dropped) |
| BOS token | None; position 0 holds the first word | Not found. Intervention (f) zeroes a "BOS token embedding" at position 1 and changes nothing, so token identity is irrelevant for them. Whether `<|endoftext|>` is prepended is unknown |
| Position indexing | 0-indexed | 1-indexed. Their position 1 is our position 0 |
| Layer indexing | 0-indexed | Not stated. Probably 1-indexed (inferred). "Layers 4-11 of 12" would then be our layers 3-10 |
| Sink metric | Attention on key 0, second-half queries, mean over heads, sequences, layers | Average attention on position 1, second-half queries (footnote 7), all heads, layers 4-11. Order of averaging not found |
| Baseline | Layers 4-11 (0-indexed): 0.518. Layers 3-10 (0-indexed): 0.504, computed from our per-layer numbers. Overall: 0.394 | 0.563 ± 0.004 (mean ± 2 SE) |
| Sample size | 20 sequences | 300 sequences |
| Interventions | Input-side replacements, b_q/b_k zeroing, attention blocking, per-component norms | Table 1 interventions (b)-(j); first-layer MLP analysis |

## Where we agree

- **Remove First PE.** Ours: pos_emb[0] := pos_emb[1] leaves 3.1% of the layers 4-11 sink (10 sequences). Theirs: 3.0% (0.017). Same replacement, same metric form. This is a close match. The apparent disagreement from our first mean-replacement run was the vector choice.
- **The position-0 embedding triggers the massive activation.** Ours: with pe0 replaced by pe1, the mean, or pe50, the position-0 norm stays near 60-100 instead of 2,565. Theirs: the positional signal at position 1, after the first-layer MLP, drives the sink. The writer layer still differs (see below).

- **Sink exists at position 0 (their position 1) and is independent of the token.** Ours: swapping the first token among 6 words changes overall share by at most 0.006, and prepending "\n" moves the sink to the new position 0. Theirs: "Nullify BOS Token" leaves 99.7% (0.561 against 0.563). The two tests differ (we swap tokens, they zero the embedding), but both say the sink is positional, not lexical.
- **Zeroing b_q cuts the sink to about 45%.** Ours: layers 4-11 mean 0.240, which is 46% of baseline. Theirs: 0.251, 44.7%. Using their likely layer range (our 3-10) I get 0.214 / 0.504 = 42% from our per-layer numbers (inferred layer mapping). The match is close either way. Metrics are comparable in form. Data and layer range differ, so a 1-4 point gap is not meaningful.
- **A residual sink survives without b_q.** Both find that nullifying b_q does not remove the sink (theirs: limitations section). Ours: layers 5-11 keep 0.20-0.36.
- **The first-layer FFN-style positional route.** They say the first-layer MLP transforms the position-1 PE into a massive-activation vector (EPE). We find massive norm at position 0 but attribute the writer to the layer-2 FFN (see below), so this is only partial agreement.
- **Key-side structure.** Ours: k_0 is a fixed vector per head, and cos(b_q, k_0) is about 0.85 in strong-sink heads and about -0.5 toward other keys. Theirs (Fig. 2): EPE₁W_k is positively aligned with b_q, other positions negatively aligned. Different quantities (we use the actual key k_0, they use EPE₁W_k, which ignores LayerNorm and later layers) but the same sign pattern.

## Where we differ

Ranked by how likely each reason is to matter.

### 1. Replacing the position-0 embedding (resolved)
- **Ours, first measurement:** pos_emb[0] := mean of pos_emb[1:100] left 56% of the sink in layers 4-11 (overall 0.357 against 0.394). The paper's "Remove First PE" leaves 3.0%.
- **Cause:** the replacement vector, not a real disagreement. The paper replaces PE₁ with PE₂ (our pos_emb[1]). With that exact replacement we get 0.016, 3.1% of baseline (first 10 val sequences), against their 3.0%. The mean is an off-distribution input (norm 2.93, against 5.19 for pos_emb[1] and 9.88 for pos_emb[0]).
- **Remaining differences:**
  1. The mean keeps half the sink in layers 2-4 (0.87, 0.78, 0.52) with no massive activation (position-0 norm 63, 75, 91, 101). So part of the sink does not need the massive activation. Why is open.
  2. Zeros keep all of it (104%) and give a partial massive activation (norm 414 and 392 after blocks 2 and 3). Open.
  3. The paper does not test mean or zeros. Its nearest test, "No PE" (all positions), leaves 17.5%.

### 2. Which component writes the massive activation
- **Theirs:** the first layer's MLP turns the position-1 embedding into EPE₁, a vector with massive coordinates at dimensions 138, 378 and 447.
- **Ours (Claude, 15:41, one validation example; the same for three different first words):** each feed-forward writes mostly into its own coordinate. The values written at position 0:

| | d138 | d378 | d447 | other 765 (length) | full length |
|---|---|---|---|---|---|
| input (token + position) | −0.2 | −0.3 | −0.3 | 10.5 | 10.5 |
| layer 0 FFN writes | 91.8 | −64.0 | 35.5 | 28.5 | 121 |
| layer 1 FFN writes | 480.7 | −7.6 | 76.4 | 10.5 | 487 |
| layer 2 FFN writes | 85.9 | 0.1 | 2,326.7 | 4.7 | 2,328 |
| stream after layer 2 | 690 | −73 | 2,469 | 37 | 2,565 |

- **Reading:** we confirm their three coordinates exactly. But layer 0 writes only about 100 into 138 and 378; layer 1 builds up 138 (to about 600); and layer 2 writes nearly all of 447 (2,327), which dominates the final vector (cosine of layer 0's output with the final vector: 0.50; layer 2's: 0.97). The ordinary 765 coordinates stay at length about 37-40 throughout: the massive activation is added on top of normal content. So "the first-layer MLP writes the massive activation" is true for the coordinates' location, not for their size.
- **Likely reason:** their EPE is a static proxy, MLP⁽¹⁾(p₁) + p₁, which captures direction (their cosine above 0.99 at position 1 is with the net positional signal, not with the final stream). We measured the actual per-layer writes.
- **Open:** is it a chain, where each layer reads the previous layer's coordinate and writes the next (layer 2 fires because d138 is large)? Test: remove d138 (or d378) from the stream at position 0 just before layer 2, and see whether layer 2 still writes 447.

### 3. Where the sink forms
- **Ours:** layer 0 has no sink (0.028). It builds over layers 1-3 (0.109, 0.132, 0.315) and peaks in layers 5-11 (0.42-0.62).
- **Theirs:** they exclude layers 1-3 and the last layer and report one average. No per-layer breakdown. We cannot compare layer by layer.

### 4. Role of b_q versus the shared query component
- **Ours:** in layers 5-11 the part of the query shared across positions (W_q applied to the mean LN1 output) is as large as or larger than b_q (top heads: shared 4.33, b_q 3.06). Removing both kills the sink in layers 5-10 but raises it in layers 2-4 (0.68-0.70).
- **Theirs:** b_q is the learned query component. They do not decompose the query into a shared part and a bias, and say nullifying b_q leaves a residual sink without explaining it.
- **Likely reason:** the paper's account is a three-part one (b_q, EPE, W_k). Our shared-query component is the same class of effect as b_q (a position-independent query offset) and may account for the residual (inferred).

### 5. W_k structure
- **Theirs:** zeroing 3 massive-activation W_k columns leaves 65.2% (random 3: 100%).
- **Ours:** not measured. We looked at k_0 directly, not at W_k columns.

## What only we measured

- Per-layer sink shares (0.028 ... 0.601 ... 0.422) and the layer-0 absence.
- Controls on prose and random tokens (the sink stays on both).
- Token 1 gets about 10x less than its even share in layers 3-9. With the mean-PE replacement, token 1 rises to 0.17-0.22 in middle layers.
- Prepending "\n" moves the sink to the new position 0 (0.394), and the old first token drops to 0.005.
- Residual-stream norm per layer at position 0, and the per-component write (layer-2 FFN dominant).
- pos_emb[0] norm 9.88, against 3.49 mean and 5.19 max for positions 1-99.
- k_0 is a fixed vector per head (pairwise cosine 1.000 across sequences, b_k included). Correlation of share with cos(b_q, k_0) across 144 heads is 0.70.
- b_k zeroing changes attention by at most 7.7e-6 (softmax shift invariance, as expected).
- Score margin decomposition (b_q, shared query, token-specific) per layer.
- The off switch: ||v_0 - b_v|| is 7-13% of other positions' value norms (about 4% in the top heads). Zeroing v_0's content changes loss by +0.016 on prose and -0.008 on val.
- Is it load-bearing? Blocking key 0 (queries t >= 1) in layers 2-11: instruction val loss 3.60 to 3.50, prose 3.87 to 6.19. Layers 2-4 only: 3.39 and 4.04. b_q zeroed: val 3.48, prose 4.67. Zeroing b_q changes each attention output by 100-160% of its norm, and the freed attention goes mostly to other tokens.

## What only they measured

- Three datasets (SST-2, GSM8K, HumanEval) with 300 examples.
- Swap EPE (6.2%) and Swap PE (99.0%) between positions 1 and 2.
- No MLP (50.3%) and No PE (17.5%).
- Zero Top-3 W_k (65.2%) and Zero Random W_k (100%).
- EPE definition and its massive coordinates (dims 138, 378, 447).
- Cosine of EPE with the net positional signal (above 0.99 at position 1).
- Source-agnostic score shift Δ (Fig. 1).
- The claim that other architectures produce sinks through different circuits (paper's own framing, not tested by us).

## Replacement test

Same metric, on the first 10 val sequences (baseline n=10: overall 0.397, layers 4-11 0.521). Restores were checked with torch.equal. Position-0 norm is the residual norm after blocks 0-3.

| Condition | Layers 4-11 token-0 share (% of baseline) | Overall | Share on position 1 (L4-11) | Position-0 norm, blocks 0-3 |
|---|---|---|---|---|
| Baseline | 0.521 (100%) | 0.397 | 0.004 | 129, 625, 2565, 2742 |
| A: pos_emb[0] := pos_emb[1] | 0.016 (3.1%) | 0.014 | 0.016 | 60, 67, 81, 94 |
| B: := mean(pos_emb[1:100]) | 0.297 (57%) | 0.366 | 0.132 | 63, 75, 91, 101 |
| C: := zeros | 0.542 (104%) | 0.435 | 0.260 | 62, 68, 414, 392 |
| D: := pos_emb[50] | 0.093 (18%) | 0.197 | 0.315 | 63, 76, 89, 98 |
| E: BOS (50256) prepended | 0.525 | 0.402 | 0.006 | 165, 642, 2579, 2778 |
| E+A: BOS and pos_emb[0] := pos_emb[1] | 0.089 (17%) | 0.069 | 0.061 | 61, 60, 62, 65 |
| E+B: BOS and mean | 0.169 (32%) | 0.229 | 0.156 | not given |

Embedding norms: ||pe0|| 9.88, ||pe1|| 5.19, ||mean|| 2.93, ||pe50|| 3.38. Cosines: cos(pe0, pe1) 0.52, cos(pe0, mean) 0.44, cos(pe0, pe50) 0.37, cos(mean, pe50) 0.95.

Reading:
- A reproduces the paper's "Remove First PE" (3.1% against 3.0%).
- In A, B and D the massive activation never forms. Zeros (C) give only a partial one. So pos_emb[0] is what triggers it.
- Correction to our earlier reading of the mean replacement. We first took the surviving sink as "the layers build the sink, not the embedding". That was wrong. Every replacement except zeros stops the massive activation from forming at all, and the pos_emb[0] input is the trigger. What survives in B (layers 2-4) is a separate, weaker effect.
- D loses the sink but puts share on position 1 (0.315), so the sink moves, as the paper says ("relocates").
- E shows a BOS token changes nothing when the embedding is untouched, so with BOS the model's position-0 token is BOS and the sink stays there.
- E+A leaves 17%, not 3%. If the paper prepends BOS, this differs from their 3.0%. Not found: whether they prepend BOS.

## Open: experiments that would settle each difference

1. **Replacement vector (the 56% against 3% gap).** Settled. pos_emb[0] := pos_emb[1] gives 3.1% on our data. No further run needed.
2. **Data and length.** Repeat the PE₂ replacement and the b_q zeroing on 40-token truncations of SST-2, GSM8K and HumanEval (300 examples). Settles whether "Below"-prefixed Alpaca text or length matters. Low priority now that A matches.
3. **BOS.** E+A leaves 17%, against the paper's 3.0%. Check the repo for whether BOS is prepended. If it is, test why a BOS position keeps 17% (for example, whether the 0.061 on position 1 and the remaining share come from layers 2-4, as in B).
3a. **Why the mean keeps half the sink in layers 2-4 with no massive activation** (B), and **why zeros keep all of it** (C, with a partial massive activation of norm about 400). Try interpolating between pe0 and pe1 (or scaling the mean) and plot sink and position-0 norm against the scale.
4. **Layer indexing.** Recompute our baseline and b_q numbers on layers 3-10 (0-indexed). Done from existing per-layer numbers: 0.504 baseline, about 42% retained (inferred mapping). Check their repo for the layer indexing.
5. **Which FFN writes the massive activation.** Zero the layer-0 FFN, then the layer-2 FFN, at position 0 only, and measure sink and position-0 norm. This separates their "first-layer MLP" story from our layer-2 finding.
6. **Residual sink without b_q.** Zero both b_q and the shared query component (W_q on the mean LN1 output), per layer. We did this for layers 5-10 (sink gone) and layers 2-4 (sink rises). Test whether their residual sink has the same cause.
7. **W_k columns.** Zero the top-3 massive-activation W_k columns in our model. Settles whether their 65.2% reproduces on our data.
8. **Sample size.** Rerun on 300 sequences to see whether the 20-sequence estimates move.
