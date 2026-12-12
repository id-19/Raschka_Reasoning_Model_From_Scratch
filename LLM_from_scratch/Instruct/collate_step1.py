"""Item 7, step 1 of 2: the collate function (ch7, Core, Hand-write; item total 45 min target).

AI-written: imports, the signature, this spec, and __main__. You write collate.

The DataLoader hands collate a list of examples. Each example is a plain list of token ids
(prompt + response), and the lengths differ. collate turns them into one training batch.

Behaviour:
- Returns (inputs, targets), two LongTensors of shape (B, T) on `device`.
  T is the length of the longest example in this batch.
- inputs: each row is the example's tokens. The rest of the row is pad_token_id.
- targets: at each position, the token that should come next.
  - After an example's last token, the model should learn to stop: that target is the
    end-of-text token, which is also pad_token_id.
  - Positions after that must not affect the loss. Their target is ignore_index.
- allowed_max_length=n: neither tensor is wider than n. Every target that remains is still
  the true next token. None means no limit.
- The caller's lists are unchanged afterwards (the DataLoader reuses them every epoch).

The loss later is F.cross_entropy(logits.flatten(0, 1), targets.flatten()).

Rules: no AI, no book, no book repo, no old code of your own. PyTorch docs are allowed.

Run (8 checks):  uv run python LLM_from_scratch/Instruct/test_collate.py
"""
import torch


def collate(batch, pad_token_id=50256, ignore_index=-100, allowed_max_length=None, device="cpu"):
    """batch: list of B lists of token ids. Returns (inputs, targets), each (B, T)."""
    max_len = max([len(i) for i in batch])
    if allowed_max_length != None:
        max_len = min(max_len, allowed_max_length)
    inputs = []
    targets = []
    for item in batch:
        if len(item) < max_len:
            temp = torch.cat((torch.tensor(item), pad_token_id * torch.ones((max_len - len(item),)))).to(torch.long)
            inp = temp
            targ = torch.cat((temp[1:], torch.tensor((1,)).fill_(ignore_index)))
            targ = targ.masked_fill(targ == pad_token_id, ignore_index)
            targ[len(item) - 1] = pad_token_id
        else:
            # Equal to max len after slice
            temp = torch.tensor(item[:max_len], dtype=torch.long)
            inp = temp
            targ = torch.cat((temp[1:], torch.tensor((1,)).fill_(pad_token_id if len(item) == max_len else item[max_len])))
        inputs.append(inp)
        targets.append(targ)
    return torch.stack(inputs, dim=0).to(device), torch.stack(targets, dim=0).to(device)


if __name__ == "__main__":
    inputs, targets = collate([[0, 1, 2, 3, 4], [5, 6], [7, 8, 9]])
    print("inputs\n", inputs)
    print("targets\n", targets)
