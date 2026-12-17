"""Compare the format instruction on matched exposures, without making model calls."""

import argparse
from collections import Counter

from pilot import config as C
from pilot.experiment import load_sets
from pilot.prompts import FORMAT_LINE, LEGACY_FORMAT_LINE
from pilot.run import grid, run_id
from pilot.tracking import RunStore


def _prompt_prefix(record, ending):
    prefix, sep, last = record["prompt"].rpartition("\n")
    if not sep or last != ending:
        raise ValueError(f"Unexpected format line in {record['run_id']}")
    return prefix


def compare(original, other, planned):
    """One paired observation per run ID. The planned set includes missing rows."""
    before, after = ({r["run_id"]: r for r in rows} for rows in (original, other))
    counts = Counter()
    for key in planned:
        x, y = before.get(key), after.get(key)
        if x is None or y is None:
            counts["missing"] += 1
            continue
        for field in ("user_id", "order", "condition", "wording", "model_id", "constrained"):
            if x[field] != y[field]:
                raise ValueError(f"Unmatched {field} for {key}")
        if _prompt_prefix(x, LEGACY_FORMAT_LINE) != _prompt_prefix(y, FORMAT_LINE):
            raise ValueError(f"Additional prompt change for {key}")
        if not x["valid"] or not y["valid"]:
            counts["invalid"] += 1
            continue
        counts["pairs"] += 1
        counts["retried"] += x["n_attempts"] > 1 or y["n_attempts"] > 1
        old, new = x["ranking_ids"][0], y["ranking_ids"][0]
        counts["before"] += old == "C07"
        counts["after"] += new == "C07"
        counts["lost"] += old == "C07" and new != "C07"
        counts["gained"] += old != "C07" and new == "C07"
        counts["first_half_before"] += int(old[1:]) <= 10
        counts["first_half_after"] += int(new[1:]) <= 10
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    C.add_recommender_arg(parser)
    parser.add_argument("--against", choices=("balanced", "format-only"), default="balanced")
    args = parser.parse_args()
    sets = load_sets(args.recommender)

    def read(protocol):
        path = C.results_dir(args.recommender, protocol) / "runs.jsonl"
        if not path.is_file():
            raise SystemExit(f"No saved rankings in {path}. No comparison yet.")
        return RunStore(path, sets, protocol).records()

    # Only order zero is guaranteed identical for balanced. All orders match for format-only.
    orders = 1 if args.against == "balanced" else C.N_ORDERS
    planned = [run_id(*x) for x in grid(len(sets["sets"]), n_orders=orders)]
    counts = compare(read("original"), read(args.against), planned)
    n = counts["pairs"]
    print(f"{args.recommender} original vs {args.against} | {n}/{len(planned)} valid pairs, "
          f"{counts['missing']} missing, {counts['invalid']} invalid, {counts['retried']} retried")
    if n:
        print(f"C07 first, original {counts['before']}/{n}, revised {counts['after']}/{n}. "
              f"Lost {counts['lost']}, gained {counts['gained']}.")
        print(f"First pick in first half, original {counts['first_half_before']}/{n}, "
              f"revised {counts['first_half_after']}/{n}.")
        print("Descriptive format-line comparison. Conditions and wordings reuse the same users and orders.")


if __name__ == "__main__":
    main()
