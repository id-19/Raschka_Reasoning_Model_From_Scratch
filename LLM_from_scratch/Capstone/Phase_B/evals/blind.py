"""Write blind grading batches from completions.jsonl: no checkpoint names, shuffled across checkpoints.

Run (from Phase_B): uv run --no-sync python evals/blind.py --completions DIR/completions.jsonl
Writes DIR/blind/batch_N.txt, DIR/blind/RUBRIC.md and DIR/blind/key.json (never give key.json to graders).
"""

import argparse
import json
import random
import secrets
from pathlib import Path

HERE = Path(__file__).resolve().parent

RUBRIC = """# Grading rubric: story completions

Each item is the beginning of a short children's story (the PROMPT), then COMPLETION: the text a small
language model wrote to continue it. Grade only the completion, in context of the prompt. You do not know
which model wrote what; do not guess.

Score each from 1 (awful) to 10 (excellent):

- grammar: spelling, grammar, sentence structure.
- consistency: does it stay consistent with the beginning (names, objects, events, who is who)?
- plot: does it go somewhere and end sensibly (a story arc, not just rambling or stopping mid-thought)?
- creativity: is it interesting and not just a bland or copied-sounding continuation?

Flag (a string, "" if none): "not_english" if it is mostly not English, "degenerate" if it loops, repeats
the same phrase, or is junk. An empty completion is "degenerate" with all scores 1.

Output exactly one line of JSON per item, nothing else:
{"id": "<item id>", "grammar": n, "consistency": n, "plot": n, "creativity": n, "flag": "", "note": "<= 15 words"}

## Calibration examples (made up, not from any model)

PROMPT: Tom had a red ball. He liked to throw it high in the air.
COMPLETION: One day the ball landed on the roof. Tom asked his dad for a ladder. His dad climbed up and got it. Tom said thank you and they played together all afternoon.
{"id": "EXAMPLE1", "grammar": 9, "consistency": 9, "plot": 8, "creativity": 5, "flag": "", "note": "clean, coherent, a bit generic"}

PROMPT: Mia found a small cat in the garden. It was cold and hungry.
COMPLETION: Mia went to the shop and her dog Ben was a bird. The cat was a big ball. The sun was blue and Mia ate the house. Then it was nice.
{"id": "EXAMPLE2", "grammar": 6, "consistency": 2, "plot": 1, "creativity": 2, "flag": "", "note": "grammatical sentences but contradicts itself, no plot"}

PROMPT: Sam and Lily went to the park to fly a kite.
COMPLETION: the the kite kite the the and and they they went went went went went went went
{"id": "EXAMPLE3", "grammar": 1, "consistency": 1, "plot": 1, "creativity": 1, "flag": "degenerate", "note": "repeated words, no sentences"}
"""


def make_batches(rows, prompts, out: Path, per_batch=25, seed=0):
    rng = random.Random(seed)
    used, items, key = set(), [], {}
    for r in rows:
        while True:
            item_id = secrets.token_hex(3)
            if item_id not in used:
                used.add(item_id)
                break
        key[item_id] = {"checkpoint": r["checkpoint"], "prompt_id": r["prompt_id"]}
        items.append((item_id, prompts[r["prompt_id"]], r["completion"]))
    rng.shuffle(items)
    blind = out / "blind"
    blind.mkdir(parents=True, exist_ok=True)
    n_batches = max(1, round(len(items) / per_batch))
    for b in range(n_batches):
        chunk = items[b::n_batches]
        text = "\n\n".join(f"ITEM {i}\nPROMPT: {p}\nCOMPLETION: {c}" for i, p, c in chunk) + "\n"
        (blind / f"batch_{b + 1}.txt").write_text(text)
    (blind / "RUBRIC.md").write_text(RUBRIC)
    (blind / "key.json").write_text(json.dumps(key, indent=1))
    return n_batches, len(items)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--completions", required=True)
    p.add_argument("--prompts", default=str(HERE / "prompts.json"))
    p.add_argument("--per-batch", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    comp = Path(args.completions)
    rows = [json.loads(line) for line in comp.read_text().splitlines() if line.strip()]
    prompts = {x["id"]: x["prompt"] for x in json.loads(Path(args.prompts).read_text())}
    n_b, n_i = make_batches(rows, prompts, comp.parent, args.per_batch, args.seed)
    print(f"{n_i} items in {n_b} batches under {comp.parent / 'blind'}")


if __name__ == "__main__":
    main()
