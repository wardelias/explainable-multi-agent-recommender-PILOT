"""Compare the two trials on MovieLens 32M: films labelled C01 to C20 against A to T. No model calls.

    python -m pilot.compare_ids    # both trials -> results/main_ml32m/ids_comparison.md

Why: with C01 to C20 the first place always went to the first ten films shown in the first trial,
and to C01-C09 in all 320 pilot answers. C10 is among the first ten films too, but was never first
in the pilots. That points at the digits: an ID is written digit by digit, so the first digit
chooses between groups of films and not between films. A letter is one token.

Both trials ask the same user with the same film orders, wordings and personas, so each answer has
a partner. The rule for the experiment was written before the second trial. Use letters when
  1. every answer is valid,
  2. films shown at places 10 to 20 get at least 28% of first places (half of their fair share, 55%),
  3. the popularity sentence still brings less popular films.
Otherwise keep the numbers and look for another cause.
"""

import argparse
from pathlib import Path

import numpy as np

from pilot import analysis32m, run32m
from pilot.metrics import rbo


def decide(letters: dict) -> tuple[str, list[tuple[str, bool]]]:
    """The rule above, applied to the analysis of the letters trial."""
    health = letters["health"]
    checks = [("every answer is valid", health["valid"] == health["planned_calls"]),
              ("places 10 to 20 get at least 28% of first places", 1 - letters["position"]["first_1_to_9"] >= 0.28),
              ("the popularity sentence brings less popular films", letters["checks"]["niche"]["mean"] < 0)]
    return ("letters" if all(ok for _, ok in checks) else "numbers"), checks


def report(records: dict[str, list[dict]], sets: dict) -> str:
    out = {ids: analysis32m.analyse(rows, sets) for ids, rows in records.items()}
    cell = lambda r: (r["condition"], r["set_idx"], r["order_idx"], r["wording"])  # noqa: E731
    numbers = {cell(r): r["ranking"] for r in records["numbers"] if r["valid"]}
    pairs = [(numbers[cell(r)], r["ranking"]) for r in records["letters"] if r["valid"] and cell(r) in numbers]
    rows = [
        ("Valid answers", lambda o: f"{o['health']['valid']} of {o['health']['planned_calls']}"),
        ("Seconds per answer (median)", lambda o: f"{o['health']['median_s']:.1f}"),
        ("First places from places 1 to 9 (fair share 45%)", lambda o: f"{o['position']['first_1_to_9']:.0%}"),
        ("First places from places 10 to 20 (fair share 55%)", lambda o: f"{1 - o['position']['first_1_to_9']:.0%}"),
        ("All picks from places 1 to 9 (fair share 45%)", lambda o: f"{o['position']['picks_1_to_9']:.0%}"),
        ("Order noise: 1 - RBO of one persona at two film orders", lambda o: f"{o['order_noise']:.2f}"),
        *[(f"Extra distance, {analysis32m.NAMES[s]}", lambda o, s=s: f"{o['effects'][s]['mean']:.3f}") for s in out["letters"]["effects"]],
        ("Popularity sentence: change in percentile points", lambda o: f"{o['checks']['niche']['mean']:.1f}"),
    ]
    choice, checks = decide(out["letters"])
    md = ["# Film IDs: C01 to C20 or A to T", "",
          f"One trial user, same film orders, wordings and personas in both trials ({len(pairs)} pairs of answers).", "",
          "| | C01 to C20 | A to T |", "|---|---:|---:|"]
    md += [f"| {name} | {value(out['numbers'])} | {value(out['letters'])} |" for name, value in rows]
    md += ["", f"The two trials share {np.mean([len(set(a) & set(b)) for a, b in pairs]):.1f} of 10 films per answer "
           f"(1 - RBO {np.mean([1 - rbo(a, b) for a, b in pairs]):.2f}).", "",
           "## Which IDs for the experiment?", "", "The rule was written before the second trial. Use letters when all three hold:", ""]
    md += [f"- {'yes' if ok else 'no'}: {name}" for name, ok in checks]
    return "\n".join([*md, "", f"**Result: {choice}.**", ""])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=run32m.RESULTS_DIR, help="folder with the answers of both trials")
    folder = ap.parse_args(argv).out
    sets = run32m.load_sets()
    records = {ids: run32m.Store(run32m.answers_file(folder, True, ids), sets, ids).records() for ids in run32m.PROMPT_VERSIONS}
    missing = [run32m.answers_file(folder, True, ids).name for ids, rows in records.items() if not rows]
    if missing:
        raise SystemExit(f"Missing in {folder}: {', '.join(missing)}. Both trials are needed.")
    text = report(records, sets)
    (folder / "ids_comparison.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
