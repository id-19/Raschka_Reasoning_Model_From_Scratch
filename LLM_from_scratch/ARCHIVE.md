# Archive

Files no longer needed for the current plan live in a private Hugging Face dataset: `id19/llm-from-scratch-archive`.
Paths inside it match the repo-relative paths below. Every file was checked by sha256 / size before the local copy was deleted.

| Path (under LLM_from_scratch/) | Size | What it was |
|---|---|---|
| Instruct/runs/gpt2/best.pt | 548 MB | best checkpoint of the book-era GPT-2 instruction fine-tune |
| Instruct/runs/gpt2/inside/start_weights.pt | 498 MB | weights at step 0 of that run (look-inside tracking) |
| Instruct/runs/gpt2/inside/last_weights.pt | 498 MB | weights at the end of that run |
| Instruct/runs/quick/ | 16 MB | small test fine-tune run (best.pt, history, records, loss plot) |
| Capstone/Phase_B/runs/hybrid_tinystories_s0/ | 66 MB | old hybrid TinyStories run (latest.pt, log.jsonl) |
| Capstone/Phase_B/runs/hybrid_colab/ | 67 MB | old Colab hybrid run (latest.pt, log.jsonl; also on Google Drive) |
| Capstone/Phase_B/lessons/ | 196 MB | the whole bug-hunt lessons folder, including private files (LESSON.md, preflight/my_check.py). A public, scrubbed copy is at github.com/id-19/llm-training-bug-hunts |

Note: PLAN_TO_100M.md still mentions `lessons/kda_hunt` and `lessons/look_fine/measure.py`; restore them (or use the GitHub copy) when you reach those steps.

Get any of it back:

```
hf download id19/llm-from-scratch-archive --repo-type dataset --include "PATH" --local-dir <repo root>
```

For example `--include "LLM_from_scratch/Capstone/Phase_B/lessons/*"`.
