"""Item 7, step 2 of 2: masking the prompt (ch7, Core, Hand-write). Starts from your step 1 code.

Each example now comes with the length of its prompt: (token_ids, prompt_len). The first
prompt_len tokens are the prompt, and the rest are the response.

Behaviour:
- mask_prompt=True: the loss covers only the model's predictions of the response tokens and
  of the end-of-text token after them. Predictions of prompt tokens must not affect it.
- mask_prompt=False: exactly step 1.
- inputs are the same either way: the model still sees the prompt.
- prompt_len can be 0 (no prompt). With allowed_max_length, the cut can fall inside the prompt.

AI-written: the new signature, unpacking the pairs, and __main__.

Run (14 checks):  uv run python LLM_from_scratch/Instruct/test_collate.py collate_step2
"""
import torch


# Your step 1 code, copied over (only mask_prompt and the (token_ids, prompt_len) pairs added).
def collate(batch, pad_token_id=50256, ignore_index=-100, allowed_max_length=None, mask_prompt=True, device="cpu"):
    """batch: list of B (token_ids, prompt_len) pairs. Returns (inputs, targets), each (B, T)."""
    max_len = max([len(item) for item, _ in batch])
    if allowed_max_length != None:
        max_len = min(max_len, allowed_max_length)
    inputs = []
    targets = []
    for item, prompt_len in batch:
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
        if mask_prompt == True and prompt_len > 0:
            targ[:prompt_len - 1] = ignore_index
        inputs.append(inp)
        targets.append(targ)
    return torch.stack(inputs, dim=0).to(device), torch.stack(targets, dim=0).to(device)


if __name__ == "__main__":
    inputs, targets = collate([([0, 1, 2, 3, 4], 2), ([5, 6], 1), ([7, 8, 9], 2)])
    print("inputs\n", inputs)
    print("targets\n", targets)
