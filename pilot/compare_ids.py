"""Compare the two trials on MovieLens 32M: films labelled C01 to C20 against A to T. No model calls.

    python -m pilot.compare_ids    # both trials -> results/main_ml32m/ids_comparison.md

Why: with C01 to C20 the first place always went to one of C01 to C09, in all 320 pilot answers and
in all 108 answers of the first trial. C10 is next in the list and was never first, while C08 and
C09 were first 28 times in the pilots. That points at the digits: an ID is written digit by digit,
so the first digit chooses between groups of films and not between films. A letter is one token.

The second trial asks the same user with the same film orders, wordings and personas, so each answer
has a partner in the first trial. Then it shows the lists of wording A upside down. A film at place 3
moves to place 18, so over a list and its upside-down version every film is in the lower half (places
11 to 20) exactly once. If only the film matters, the lower half gets 50% of first places, whichever
films the model likes. The rule for the experiment: use letters when
  1. every answer is valid,
  2. the lower half gets at least 25% of first places over these pairs of lists (half of its fair share),
  3. the popularity sentence still brings less popular films.
Otherwise keep the numbers. If only 2 fails, the place in the list matters whatever the label, and the
experiment needs film orders that take every film through every part of the list (four rotated orders).

Part 2 was changed on 28 December, before anyone had read an answer to the second trial. It asked for
28% of first places from places 10 to 20 of the three shuffled orders. The raw answers of the first
trial showed that this was unfair: the film that won 71 of 108 times is at place 4, 5 and 2 in the
three orders. With the same winners and no effect of the label at all, the share would be 15%.
"""

import argparse
from pathlib import Path

import numpy as np

from pilot import analysis32m, run32m
from pilot.metrics import rbo


def cell(record: dict) -> tuple:
    return tuple(record[k] for k in ("condition", "set_idx", "order_idx", "wording"))


def lower_half(records: list[dict], mirrored: list[dict]) -> dict:
    """What films at places 11 to 20 get, over the lists that were shown both ways up."""
    upright = {cell(r): r for r in records if r["valid"]}
    pairs = [(upright[cell(r)], r) for r in mirrored if r["valid"] and cell(r) in upright]
    low = [[r["order"].index(film) >= 10 for film in r["ranking"]] for pair in pairs for r in pair]
    return {"pairs": len(pairs), "first": float(np.mean([x[0] for x in low])) if low else 0.0,
            "picks": float(np.mean(low)) if low else 0.0,
            "same_winner": sum(a["ranking"][0] == b["ranking"][0] for a, b in pairs)}


def decide(letters: dict, half: dict, planned_pairs: int) -> tuple[str, list[tuple[str, bool]]]:
    """The rule above, applied to the analysis of the letters trial and its upside-down lists."""
    health = letters["health"]
    checks = [("every answer is valid", health["valid"] == health["planned_calls"] and half["pairs"] == planned_pairs),
              ("the lower half of the list gets at least 25% of first places", half["first"] >= 0.25),
              ("the popularity sentence brings less popular films", letters["checks"]["niche"]["mean"] < 0)]
    return ("letters" if all(ok for _, ok in checks) else "numbers"), checks


def report(records: dict[str, list[dict]], mirrored: list[dict], sets: dict) -> str:
    """mirrored: the upside-down lists of the letters trial."""
    out = {ids: analysis32m.analyse(rows, sets) for ids, rows in records.items()}
    numbers = {cell(r): r["ranking"] for r in records["numbers"] if r["valid"]}
    pairs = [(numbers[cell(r)], r["ranking"]) for r in records["letters"] if r["valid"] and cell(r) in numbers]
    half = lower_half(records["letters"], mirrored)
    rows = [
        ("Valid answers", lambda o: f"{o['health']['valid']} of {o['health']['planned_calls']}"),
        ("Seconds per answer (median)", lambda o: f"{o['health']['median_s']:.1f}"),
        ("First places from places 1 to 9", lambda o: f"{o['position']['first_1_to_9']:.0%}"),
        ("First places from places 10 to 20", lambda o: f"{1 - o['position']['first_1_to_9']:.0%}"),
        ("Order noise: 1 - RBO of one persona at two film orders", lambda o: f"{o['order_noise']:.2f}"),
        *[(f"Extra distance, {analysis32m.NAMES[s]}", lambda o, s=s: f"{o['effects'][s]['mean']:.3f}") for s in out["letters"]["effects"]],
        ("Popularity sentence: change in percentile points", lambda o: f"{o['checks']['niche']['mean']:.1f}"),
    ]
    planned = len(list(run32m.grid(sets, "dry_run", mirrored=True)))
    choice, checks = decide(out["letters"], half, planned)
    md = ["# Film IDs: C01 to C20 or A to T", "",
          f"One trial user, same film orders, wordings and personas in both trials ({len(pairs)} pairs of answers).", "",
          "| | C01 to C20 | A to T |", "|---|---:|---:|"]
    md += [f"| {name} | {value(out['numbers'])} | {value(out['letters'])} |" for name, value in rows]
    md += ["", f"The two trials share {np.mean([len(set(a) & set(b)) for a, b in pairs]):.1f} of 10 films per answer "
           f"(1 - RBO {np.mean([1 - rbo(a, b) for a, b in pairs]):.2f}).", "",
           "## Does the place in the list decide?", "",
           f"{half['pairs']} of {planned} lists with letters were also shown upside down, so every film was in the lower half exactly once. "
           "If only the film mattered, the lower half would get 50%.", "",
           f"- First places from the lower half: {half['first']:.0%}",
           f"- All picks from the lower half: {half['picks']:.0%}",
           f"- The same film came first both ways up: {half['same_winner']} of {half['pairs']} times", "",
           "## Which IDs for the experiment?", "",
           "The rule was fixed before anyone had read an answer to the second trial. Use letters when all three hold:", ""]
    md += [f"- {'yes' if ok else 'no'}: {name}" for name, ok in checks]
    if [ok for _, ok in checks] == [True, False, True]:
        md += ["", "The place in the list matters whatever the label, so the experiment needs four rotated film orders."]
    return "\n".join([*md, "", f"**Result: {choice}.**", ""])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=run32m.RESULTS_DIR, help="folder with the answers of both trials")
    folder = ap.parse_args(argv).out
    sets, answers, missing = run32m.load_sets(), {}, []
    for ids, check in (("numbers", ""), ("letters", ""), ("letters", "mirrored")):
        path = run32m.answers_file(folder, True, ids, check)
        answers[ids, check] = run32m.Store(path, sets, ids, check == "mirrored").records()
        missing += [] if answers[ids, check] else [path.name]
    if missing:
        raise SystemExit(f"Missing in {folder}: {', '.join(missing)}. The comparison needs both trials.")
    text = report({ids: answers[ids, ""] for ids in run32m.PROMPT_VERSIONS}, answers["letters", "mirrored"], sets)
    (folder / "ids_comparison.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
