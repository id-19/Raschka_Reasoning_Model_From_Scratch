"""Settings files for the follow-ups on the winning sweep run. Run from Phase_B:

uv run --no-sync python -m ablations.followups --from ablations/lr_2e-3_wu2.json [--out-dir ablations/followups] [--clean]

Writes two files, each the winner with only the seeds changed:
  <winner>_s1, _s2                 model seed and data seed 1, 2; the same raw data
With --clean (optional, off by default) also three more:
  <winner>_clean_s0, _s1, _s2      the same seeds on deduplicated and cleaned data
Same steps, batch, learning rate and schedule as the winner. The deduplicated files come from
data_check/dedup_files.py. The train / validation split is the same for raw and cleaned data.
"""
import argparse
import json
from pathlib import Path

DEDUP = "/content/tinystories_dedup/train-*.parquet"


def followups(winner: dict, name: str, clean_too: bool = False) -> dict[str, dict]:
    """File stem -> settings."""
    out = {}
    for clean, seeds in [(False, (1, 2))] + ([(True, (0, 1, 2))] if clean_too else []):
        for seed in seeds:
            s = json.loads(json.dumps(winner))
            label = f"{name}_{'clean_' if clean else ''}s{seed}"
            s["out"] = f"runs/followup_{label}"
            s["pretrain"].update(seed=seed, data_seed=seed)
            if clean:
                s["data"] = [{"source": DEDUP, "weight": 1.0}]
                s["transform"] = "data_check.hooks:clean"
                s["skip"] = "data_check.hooks:drop_bad"
            out[label] = s
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="winner", required=True, help="the winner's settings file, ablations/<winner>.json")
    parser.add_argument("--out-dir", default="ablations/followups")
    parser.add_argument("--clean", action="store_true", help="also the three runs on deduplicated and cleaned data")
    args = parser.parse_args()
    path = Path(args.winner)
    files = followups(json.loads(path.read_text()), path.stem, args.clean)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    for label, settings in files.items():
        (Path(args.out_dir) / f"{label}.json").write_text(json.dumps(settings, indent=1) + "\n")
        print(f"{args.out_dir}/{label}.json  ->  {settings['out']}")


if __name__ == "__main__":
    main()
