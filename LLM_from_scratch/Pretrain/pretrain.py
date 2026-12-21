"""Item 4, part 1: loss + sampling (ch5, Core, Hand-write; item total 45 min target).

AI-written: imports, the tokenizer helpers, signatures, the spec comments, and __main__.
Hand-written (you): calc_loss_batch below, and generate in gen_step1_greedy.py ... gen_step4_eos.py (one file per step).

Part 2 (the training + eval loop) is a bug hunt: ask Claude for that file once these pass.

Spec (from book_phase/llm_book_test_out.md, item 4):
- calc_loss_batch: cross-entropy over every position, with the shift done here.
  The batch is (B, L+1) token ids: one slice of L+1 consecutive tokens per row
  (your item 1 layout). Return a scalar tensor that can be backpropagated.
- generate: autoregressive decoding with context cropping, temperature, top-k, eos.
  - temperature == 0.0 means greedy (argmax).
  - temperature > 0 means sample from the temperature-scaled distribution.
  - top_k: keep only the k largest logits before sampling.
  - eos_id: stop as soon as it is produced (keeping the eos token in the output or
    not is your choice). Only needs to work for batch size 1.
  - context_size: the model only ever sees the last context_size tokens.
  - Returns idx with the new tokens appended: (B, T + n_new).

Done when (this part):
- Initial loss of the untrained 124M model is about ln(50257) = 10.8 (within about 1).
- Greedy decoding is deterministic.
- top_k=1 with temperature > 0 matches greedy.
- With top_k=k, every sampled token is among the top k.

Rules: no AI, no book, no book repo, no old code of your own. PyTorch / tiktoken docs are allowed.
Log start/end time and every lookup (API or concept).

Run the checks from the repo root:  uv run python LLM_from_scratch/Pretrain/test_pretrain.py
"""
import sys
from pathlib import Path

import tiktoken
import torch
import torch.nn.functional as F

# Your item 3 model (it imports your item 2 attention itself).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "GPT2"))
from gpt2_model import GPT_CONFIG_124M, GPTModel  # type: ignore  # noqa: E402


def text_to_token_ids(text, tokenizer):
    """(AI-written) str -> (1, T) LongTensor."""
    ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(ids).unsqueeze(0)


def token_ids_to_text(ids, tokenizer):
    """(AI-written) (1, T) or (T,) LongTensor -> str."""
    return tokenizer.decode(ids.squeeze(0).tolist())


def calc_loss_batch(batch: torch.Tensor, model, device):
    """The training objective for one batch: how badly does the model predict the next token?

    batch:  (B, L+1) LongTensor. Each row is L+1 consecutive token ids cut from the training text,
            e.g. "Every effort moves you forward" -> [A, B, C, D, E] (L+1 = 5, so L = 4).
    model:  your GPTModel. It takes (B, T) token ids and returns (B, T, vocab_size) logits:
            at every position, a score for every possible *next* token.
    device: move the batch here first (the model is already on it).

    Returns a scalar tensor: the average cross-entropy over all B * L predictions.
    It must stay attached to the graph, because the training loop calls .backward() on it.

    Questions to answer before you write it:
    - From one row of L+1 tokens you get L training examples. What does the model see, and
      what is the correct answer at each of those L positions?
    - What shapes does F.cross_entropy accept for its logits and its targets? (API docs are allowed.)

    How part 2 will use it:
        loss = calc_loss_batch(batch, model, device)   # train step
        loss.backward(); optimizer.step()
        val_loss = mean of calc_loss_batch over the val batches; perplexity = exp(val_loss)
    """
    B, L = batch.shape
    L -= 1
    # cross entropy formula = avg(-log(p(correct))
    batch = batch.to(device)
    logits:torch.Tensor = model(batch[:, :-1]) # (B, L, vocab_size)

    logits = logits.view(B * L, -1) # (B*L, vocab_size)
    targets = batch[:, 1:].flatten() # (B*L,)
    logprobs = F.log_softmax(logits, dim=-1)[torch.arange(B * L, device=logits.device), targets]
    # print(logprobs.shape)
    return -logprobs.mean()


# generate is built step by step in gen_step1_greedy.py ... gen_step4_eos.py.
# The latest passing step is imported here; the finished step 4 version is what part 2 uses.
from gen_step4_eos import generate  # type: ignore  # noqa: E402  (final version, all 4 steps pass)


if __name__ == "__main__":
    torch.manual_seed(123)
    tokenizer = tiktoken.get_encoding("gpt2")
    model = GPTModel(GPT_CONFIG_124M).eval()

    batch = torch.randint(0, GPT_CONFIG_124M["vocab_size"], (2, 33))  # (B, L+1)
    # batch = torch.randint(0, GPT_CONFIG_124M["vocab_size"], (2, 8))  # (B, L+1)
    with torch.no_grad():
        loss = calc_loss_batch(batch, model, "cpu")
    print(f"initial loss {loss.item():.3f}  (ln(50257) = {torch.log(torch.tensor(50257.0)).item():.3f})")

    idx = text_to_token_ids("Every effort moves you", tokenizer)
    # out = generate(model, idx, max_new_tokens=10, context_size=GPT_CONFIG_124M["context_length"])
    # print("greedy, untrained:", repr(token_ids_to_text(out, tokenizer)))
