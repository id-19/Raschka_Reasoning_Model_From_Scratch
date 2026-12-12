# Spec: pretraining data (faulty on purpose)

This is a spec bug hunt. Claude planted mistakes in it, and you aren't told how many. Some rules are fine.

For each mistake, write down:
- where it is
- what kind it is: **wrong**, **vague**, **contradictory** or **missing**
- what would go wrong if someone built exactly this
- what the spec should say instead

Use the three questions at the end of the [spec format](../spec_format.md). Write your list at the bottom, before asking Claude anything.

---

## 1. Goal

Turn a set of poems and one chat history into training batches, so that GPT-2 124M can continue its pretraining on them and pick up their style. Instruction fine-tuning comes after this, on the resulting model.

## 2. Given

- `poems`: a list of strings, one per poem, with line breaks.
- `messages`: the chat, oldest first. Each message is `{"sender", "time", "type", "text"}`. `type` is `"text"`, `"media"` or `"system"`.
- The GPT-2 tokenizer from `tiktoken`: 50,257 tokens, ids 0 to 50256. 50256 is the end-of-text token.
- GPT-2's context length is 1,024 tokens.
- `train(...)` from `Instruct/train_instruct.py`. It takes batches of `(inputs, targets)` and averages the loss over targets that aren't -100.

## 3. Interface

**`build_documents(poems, messages)`**
- Returns a list of strings, the documents.
- Changes nothing.

**`save_tokens(documents, path, seed)`**
- Returns the number of tokens written.
- Writes one file of token ids at `path`, replacing any from an earlier run.

**`make_pretrain_loaders(path, batch_size, length, seed)`**
- Returns `train_loader, val_loader`. A batch is `(inputs, targets)`, both int64, shape `(batch_size, length)`, on the CPU.
- Changes nothing on disk.

| Setting | Value |
|---|---|
| `length` | 256 |
| `batch_size` | 8 |
| Validation share | 10% |

## 4. Rules

**Documents**
1. Each poem is one document, with its line breaks kept.
2. Only messages with type `"text"` are used. Each becomes one line: `sender: text`.
3. The chat is cut into conversations. A gap of more than 6 hours between messages starts a new one. Each conversation is one document.
4. The chat text is cleaned properly before it is used.
5. Exact duplicate documents are dropped, keeping the first.

**Tokens**

6. The documents are put in a random order, fixed by a seed, so that poems and conversations are mixed.
7. Each document is tokenized, and they are joined into one long stream with a newline token between documents.
8. The stream is saved as int16, which takes a quarter of the space of int64.

**Windows**

9. The stream is cut into windows of `length` tokens. A new window starts every `length // 2` tokens, so each token is seen in two different contexts.
10. A document is never split across two windows, so the model always sees it whole.
11. `targets` is `inputs` moved along by one: `targets[b, t]` is the token that comes after `inputs[b, t]` in the stream.
12. If the last window is too short, it is padded at the end with token 50256, and its padding targets are set to 50256 too.

**Split**

13. 10% of the windows, picked at random with the fixed seed, go to validation. The rest go to training.
14. The training windows are reshuffled every epoch. The validation windows always come in the same order.

**Privacy**

15. The chat, its token file and any model trained on it stay on this Mac, and git ignores them.

## 5. Out of scope

- Downloading the poems and parsing the chat export.
- The training loop.
- Instruction data.

## 6. Done when

- `make_pretrain_loaders` returns batches of the right shape and type.
- `train(...)` runs on them, and both training and validation loss go down.

---

## Your list

1.
