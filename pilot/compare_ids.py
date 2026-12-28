"""Does the label of a film decide first place? Trial 1 (C01 to C20) against trial 2 (A to T).

    python -m pilot.compare_ids    # both trials -> results/main_ml32m/ids_comparison.md, no model calls

Why: in all 320 pilot answers and in all of trial 1, first place went to one of C01 to C09. C10 was
never first. That pointed at the digits: an ID is written digit by digit, so the first digit chooses
between groups of films and not between films. A letter is one token. So trial 2 asked the same user
the same questions with the films labelled A to T.

The rule for the experiment was written before trial 2. Use letters when
  1. every answer is valid,
  2. films shown at places 10 to 20 get at least 28% of first places (half of their fair share, 55%),
  3. the popularity sentence still brings less popular films.
Otherwise keep the numbers and look for another cause.

The result was "numbers": with letters, places 10 to 20 got no first place either. So the place in
the list decides, whatever the label, and the experiment rotates its film orders (pilot/run32m.py).
"""

import argparse
from pathlib import Path

import numpy as np

from pilot import analysis32m, run32m
from pilot.metrics import rbo

TRIALS = {"numbers": "trial1", "letters": "trial2"}


def cell(record: dict) -> tuple:
    return tuple(record[k] for k in ("condition", "set_idx", "order_idx", "wording"))


def low_first(out: dict) -> float:
    """Share of first places that went to places 10 to 20 of the shown list."""
    first = out["position"]["first_by_place"]
    return sum(n for place, n in first.items() if place >= 10) / sum(first.values())


def wins_again(records: list[dict]) -> dict[str, tuple[int, int]]:
    """How often the winner in one film order also wins in another one, by its place there."""
    answers = {cell(r): r for r in records if r["valid"]}
    count = {"1 to 9": [0, 0], "10 to 20": [0, 0]}
    for (condition, user, order, wording), r in answers.items():
        for other in answers.values():
            if cell(other) == (condition, user, other["order_idx"], wording) and other["order_idx"] != order:
                group = count["1 to 9" if other["order"].index(r["ranking"][0]) < 9 else "10 to 20"]
                group[0] += other["ranking"][0] == r["ranking"][0]
                group[1] += 1
    return {place: tuple(n) for place, n in count.items()}


def decide(letters: dict) -> tuple[str, list[tuple[str, bool]]]:
    """The rule above, applied to the analysis of the letters trial."""
    health = letters["health"]
    checks = [("every answer is valid", health["valid"] == health["planned_calls"]),
              ("places 10 to 20 get at least 28% of first places", low_first(letters) >= 0.28),
              ("the popularity sentence brings less popular films", letters["checks"]["niche"]["mean"] < 0)]
    return ("letters" if all(ok for _, ok in checks) else "numbers"), checks


def report(records: dict[str, list[dict]], sets: dict) -> str:
    out = {ids: analysis32m.analyse(rows, sets, TRIALS[ids]) for ids, rows in records.items()}
    again = {ids: wins_again(rows) for ids, rows in records.items()}
    numbers = {cell(r): r["ranking"] for r in records["numbers"] if r["valid"]}
    pairs = [(numbers[cell(r)], r["ranking"]) for r in records["letters"] if r["valid"] and cell(r) in numbers]
    rows = [
        ("Valid answers", lambda i: f"{out[i]['health']['valid']} of {out[i]['health']['planned_calls']}"),
        ("Seconds per answer (median)", lambda i: f"{out[i]['health']['median_s']:.1f}"),
        ("First places from places 1 to 9 of the list", lambda i: f"{1 - low_first(out[i]):.0%}"),
        ("First places from places 10 to 20", lambda i: f"{low_first(out[i]):.0%}"),
        *[(f"A winner wins again when another film order shows it at places {place}",
           lambda i, place=place: "{} of {} times".format(*again[i][place])) for place in ("1 to 9", "10 to 20")],
        ("Order noise: 1 - RBO of one persona at two film orders", lambda i: f"{out[i]['order_noise']:.2f}"),
        *[(f"Extra distance, {analysis32m.NAMES[s]}", lambda i, s=s: f"{out[i]['effects'][s]['mean']:.3f}") for s in out["letters"]["effects"]],
        ("Popularity sentence: change in percentile points", lambda i: f"{out[i]['checks']['niche']['mean']:.1f}"),
    ]
    choice, checks = decide(out["letters"])
    md = ["# Film IDs: C01 to C20 or A to T", "",
          f"One trial user, same film orders, wordings and personas in both trials ({len(pairs)} pairs of answers).", "",
          "| | C01 to C20 | A to T |", "|---|---:|---:|"]
    md += [f"| {name} | {value('numbers')} | {value('letters')} |" for name, value in rows]
    md += ["", f"The same question put the same film first in {sum(a[0] == b[0] for a, b in pairs)} of {len(pairs)} pairs. "
           f"The two lists share {np.mean([len(set(a) & set(b)) for a, b in pairs]):.1f} of 10 films "
           f"(1 - RBO {np.mean([1 - rbo(a, b) for a, b in pairs]):.2f}).", "",
           "## Which IDs for the experiment?", "", "The rule was written before the second trial. Use letters when all three hold:", ""]
    md += [f"- {'yes' if ok else 'no'}: {name}" for name, ok in checks]
    return "\n".join([*md, "", f"**Result: {choice}.**", ""])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=run32m.RESULTS_DIR, help="folder with the answers of both trials")
    folder = ap.parse_args(argv).out
    sets = run32m.load_sets()
    records = {ids: run32m.Store(folder, run, sets).records() for ids, run in TRIALS.items()}
    missing = [f"{TRIALS[ids]}.jsonl" for ids, rows in records.items() if not rows]
    if missing:
        raise SystemExit(f"Missing in {folder}: {', '.join(missing)}. Both trials are needed.")
    text = report(records, sets)
    (folder / "ids_comparison.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
