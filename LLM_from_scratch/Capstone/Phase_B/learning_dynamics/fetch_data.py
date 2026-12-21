"""Download the grammar test set into learning_dynamics/data/ (a few MB, once).

Zorro (Huebner et al. 2021, the BabyBERTa paper): github.com/phueb/Zorro, sentences/babyberta -> data/zorro.jsonl
  Zorro's files are lower-case with spaced punctuation, and list pairs as (ungrammatical, grammatical) on
  consecutive lines. Here the spacing before punctuation is removed and the first letter is capitalised.
Each line: {"uid", "term", "good", "bad"}.

Run from Phase_B: uv run --no-sync python -m learning_dynamics.fetch_data
"""
import json
import re
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
ZORRO = "https://raw.githubusercontent.com/phueb/Zorro/master/sentences/babyberta/"
ZORRO_FILES = """agreement_determiner_noun-across_1_adjective agreement_determiner_noun-between_neighbors
agreement_subject_verb-across_prepositional_phrase agreement_subject_verb-across_relative_clause
agreement_subject_verb-in_question_with_aux agreement_subject_verb-in_simple_question anaphor_agreement-pronoun_gender
argument_structure-dropped_argument argument_structure-swapped_arguments argument_structure-transitive binding-principle_a
case-subjective_pronoun ellipsis-n_bar filler-gap-wh_question_object filler-gap-wh_question_subject irregular-verb
island-effects-adjunct_island island-effects-coordinate_structure_constraint local_attractor-in_question_with_aux
npi_licensing-matrix_question npi_licensing-only_npi_licensor quantifiers-existential_there quantifiers-superlative""".split()


def tidy(sentence: str) -> str:
    sentence = re.sub(r" ([.?!,])", r"\1", sentence.strip())
    return sentence[:1].upper() + sentence[1:]


def fetch_zorro() -> list[dict]:
    rows = []
    for name in ZORRO_FILES:
        lines = urllib.request.urlopen(f"{ZORRO}{name}.txt", timeout=60).read().decode().splitlines()
        term = re.split(r"[-]", name)[0]
        for bad, good in zip(lines[0::2], lines[1::2]):
            rows.append({"uid": name, "term": term, "good": tidy(good), "bad": tidy(bad)})
    return rows


def main() -> None:
    DATA.mkdir(exist_ok=True)
    for name, rows in [("zorro", fetch_zorro())]:
        (DATA / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{name}: {len(rows):,} pairs, {len({r['uid'] for r in rows})} phenomena")


if __name__ == "__main__":
    main()
