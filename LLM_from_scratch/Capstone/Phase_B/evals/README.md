# Blind story-completion eval

Third ground-truth measure next to validation loss and Zorro: it reads what the model writes.
Method follows the TinyStories paper (Eldan & Li 2023): the model continues the start of a held-out
story, and a stronger model grades the continuation. Graders never see which checkpoint wrote what.

## Files
- `prompts.py` -> `prompts.json`: 50 beginnings cut from TinyStories validation stories (never training), at a sentence end 30-45% in, seed 0. ftfy repairs mojibake (installed). About 30% of validation stories also occur in train, so candidates whose normalised full text, or normalised first 200 chars, match any train story (8-byte hashes) are skipped.
- `complete.py`: one completion per checkpoint per prompt (temperature 0.8, top-k 50, seed = prompt id, 200 new tokens, stops at end of document). Works for any checkpoint `generate.load_checkpoint` loads; refuses a tokenizer whose hash differs from the one saved in the checkpoint.
- `blind.py`: shuffles all items, writes `blind/batch_N.txt` (~25 items, "ITEM <id>"), `blind/RUBRIC.md`, `blind/key.json` (id -> checkpoint; never give to graders).
- `unblind.py`: joins grades with the key; mean and standard error per score per checkpoint, flag rate, number graded, grader agreement.
- `test_evals.py`: CPU test with a tiny random model.

## Commands (from Phase_B)
```
uv run --no-sync python evals/complete.py --checkpoints runs/a/latest.pt runs/b/latest.pt --out evals/out/run1 [--tokenizer tokenizer.json]
uv run --no-sync python evals/blind.py --completions evals/out/run1/completions.jsonl
# graders (below) write grades_1.jsonl, grades_2.jsonl, ...
uv run --no-sync python evals/unblind.py --dir evals/out/run1 --grades grades_*.jsonl
uv run --no-sync python evals/test_evals.py
```
Use the same tokenizer for every checkpoint in one run (or run once per tokenizer and grade separately).

## How the coordinator runs graders
1. For each `blind/batch_N.txt`, spawn one Claude Haiku subagent. Its brief: read `blind/RUBRIC.md` and that one batch file, grade every item, return one JSON line per item and nothing else. Do not give it key.json, the checkpoint paths, or the completions file.
2. Save each return to `grades_N.jsonl`.
3. Agreement: re-grade about 10% of items with a second grader. Put those items (copy their blocks) in an extra batch file, grade with a fresh Haiku, save as `grades_dup.jsonl`. unblind averages double-graded items and reports mean absolute difference per score.
4. Run unblind.py. Read differences against the standard errors: with 50 prompts per checkpoint, gaps under about two standard errors are noise.

One checkpoint yields 50 graded items (about 2 batches); the double-graded 10% adds about 5 gradings per checkpoint.
