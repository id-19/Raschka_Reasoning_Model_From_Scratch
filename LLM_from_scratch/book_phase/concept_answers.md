# Concept answers

Closed-book answers to the questions in section 5 of `llm_book_test_out.md`, copied word for word from chat.

## First attempt, 2026-12-07 (questions 1-4)

### 1. Why BPE rather than word-level tokens, and how does it handle unseen words?

BPE breaks up composite words into  cognisable pieces like "choco-milk" into "choco" and "milk"
Moreover, BPE may learn common token patterns across words too, like "I am" may become one token....word level tokenisation would increase the number of tokens, and lose semantic meaning in compoiund words. UNK token is how it handles unseen stuff

### 2. Why are attention scores scaled by sqrt(d_k)?

Large attention scores can cause the softmax to saturate, scaling by root d_k reduces the variance of the raw scores pre-norm back to 1, which then produces more even post-norm attention weights, and leads to more stable training + no vanishing gradient issues

### 3. Why mask with -inf before softmax instead of zeroing weights after it?

We'd have to re-norm again if we zero afterwards, since the scores left will likely be less than 1.....which screws up a lot of things. 
Maskign before means only one norm is required as well

### 4. Where is dropout applied in GPT-2, and is it active at inference?

dropout is applied after the softmax, and it is not active at inference


## Second attempt, 2026-12-08 (question 1)

### 1. Why BPE rather than word-level tokens, and how does it handle unseen words?

BPE is superior because it can learn boundaries by occurrence instead of hard word level boundaries(that may or may not cross semantic boundaries). What I got wrong last time was the UNK token. BPE doesn't use UNK tokens, it breaks unseen words down into known pieces, down even to single bytes if need be


## Ch4 attempt, 2026-12-10 (questions 4-7, answered right after Claude covered the material)

### 4. Where is dropout applied in GPT-2, and is it active at inference?

Dropout is applied internally on the attention weights. It is also applied on the attention layer outputs and the FFN block outputs

### 5. Pre-LN vs post-LN: what changes, and why does pre-LN train more stably?

The layer norm is either on attention outputs(post-ln) and ffn outputs. Or the norm is put before attn and ffn. Pre-LN is more stable because the magn of input to both attn and ffn gets regularised, so different sequences can't have wildly different magintudes

### 6. What problem do residual connections solve?

They stop gradients from vanishing across the model, as models get deeper. Maintains an even flow of gradients regardless of what depth the layer is at

### 7. What does weight tying save, and what does it cost?

It saves params from the input and output vocab,emb lookups.....it costs flexibility, the mapping at both ends becomes identical, even if reversed.


## Ch4 redo, 2026-12-10 (question 5)

### 5. Pre-LN vs post-LN: what changes, and why does pre-LN train more stably?

post LN normalises after res addition.....this means the residual is no longer untouched, so it reduces the gradients' flow through our model.

## Questions 8-12 (2026-12-14, closed book, 15:27-15:35)

8. Temperature modulates the spread of our probabilities, used in softmax. A higher temperature makes the logits -> probs conversion more even, weighting tokens more evenly. As T -> 0, you basically start taking argmaxes of your parameters, as the ones with some weight basically go to infinity, while the others tend to zero. As T -> inf, you start getting basiically even sampling, where every token is equally likely. This is done by probs = smax(logits / T) btw.
9. Only the last token has seen the full sequence and has the complete context, without it, you'd be sampling based on partial data, which would give you incorrect results.
10. Overfitting. Either weight decay, or get a bigger corpus. Another option is mixing the dataset better(this can't be done halfway thru tho)
11. The model doesn't learn on the pred loss in the prompt tokens itself i.e. it doesn't populate gradients based on losses from predicting prompt tokens.
12. Rank controls the size and expressiveness of the adapter matrices i.e. how much complexity they can learn, and the size of the final weight update(bigger r = bigger update generally). B is init to zero to start with zero contri initially
