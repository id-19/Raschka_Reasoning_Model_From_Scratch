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
