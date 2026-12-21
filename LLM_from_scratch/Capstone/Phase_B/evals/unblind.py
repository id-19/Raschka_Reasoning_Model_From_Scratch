"""Join grades with key.json: per checkpoint mean and standard error of each score, flag rate, number graded.

Run (from Phase_B): uv run --no-sync python evals/unblind.py --dir DIR --grades g1.jsonl g2.jsonl ...
An item graded by two or more graders is averaged for the table; grader agreement is reported separately.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

SCORES = ["grammar", "consistency", "plot", "creativity"]


def read_grades(paths):
    by_id = defaultdict(list)
    for path in paths:
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                g = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" in g and all(isinstance(g.get(s), (int, float)) for s in SCORES):
                by_id[str(g["id"])].append(g)
    return by_id


def mean_se(xs):
    n = len(xs)
    m = sum(xs) / n
    se = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n) if n > 1 else float("nan")
    return m, se


def summarize(key, by_id):
    per_ckpt = defaultdict(list)
    unknown = [i for i in by_id if i not in key]
    for item_id, grades in by_id.items():
        if item_id not in key:
            continue
        row = {s: sum(g[s] for g in grades) / len(grades) for s in SCORES}
        row["flag"] = sum(1 for g in grades if g.get("flag")) / len(grades)
        per_ckpt[key[item_id]["checkpoint"]].append(row)
    summary = {}
    for ckpt, rows in per_ckpt.items():
        entry = {"n_graded": len(rows)}
        for s in SCORES + ["flag"]:
            m, se = mean_se([r[s] for r in rows])
            entry[s] = {"mean": m, "se": se}
        entry["flag_rate"] = entry["flag"]["mean"]
        summary[ckpt] = entry
    pairs = [g for g in by_id.values() if len(g) >= 2]
    agreement = {"n_double_graded": len(pairs)}
    for s in SCORES:
        diffs = [abs(g[0][s] - g[1][s]) for g in pairs]
        agreement[s] = sum(diffs) / len(diffs) if diffs else None
    return {"checkpoints": summary, "agreement": agreement, "unknown_ids": unknown}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dir", required=True)
    p.add_argument("--grades", nargs="+", required=True)
    args = p.parse_args()
    d = Path(args.dir)
    key = json.loads((d / "blind" / "key.json").read_text())
    result = summarize(key, read_grades(args.grades))
    (d / "grades_summary.json").write_text(json.dumps(result, indent=1))
    print(f"{'checkpoint':40s} {'n':>4s} " + " ".join(f"{s:>16s}" for s in SCORES) + "  flag%")
    for ckpt, e in result["checkpoints"].items():
        cells = " ".join(f"{e[s]['mean']:8.2f} +-{e[s]['se']:5.2f}" for s in SCORES)
        print(f"{ckpt[-40:]:40s} {e['n_graded']:4d} {cells}  {100 * e['flag_rate']:5.1f}")
    a = result["agreement"]
    if a["n_double_graded"]:
        print(f"agreement ({a['n_double_graded']} items graded twice), mean abs diff: "
              + ", ".join(f"{s} {a[s]:.2f}" for s in SCORES))
    if result["unknown_ids"]:
        print(f"warning: {len(result['unknown_ids'])} graded ids not in key.json")


if __name__ == "__main__":
    main()
