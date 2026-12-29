"""Which model and which question for the experiment? Trials 1 and 3 against the three versions of trial 4.

    python -m pilot.compare_prompts    # -> results/main_ml32m/prompts_comparison.md, no model calls

Why: in trial 3 the bigger model (9B) hardly followed the popularity sentence. Told to like little-known
films instead of well-known ones, it replaced 1.25 of ten films, and the list did not become less popular
(-0.1 percentile points; the 4B model in trial 1: 3.15 films and -8.7 points). So the four agents gave
nearly the same list, and votes and explanations have nothing to show. Yet all 64 reasons that it
wrote for a taste in little-known films mention that taste.

Two things may stand in the way. The question names the user's favourite genres, and every film shows
its genres, so genres are easy to follow. How popular a film is, the model has to guess. Trial 4 asks the
same 144 questions in three other ways:
  * trial4_ratings:   every film shows how many viewers rated it (a check the work plan already names),
  * trial4_no_genres: without the line that names the favourite genres,
  * trial4_both:      both changes.

The rule was written before trial 4. A version works when
  1. every answer is valid,
  2. the popularity sentence lowers the average popularity of the ten films by at least half the gap
     between the most and the least mainstream quarter of real users,
  3. it replaces at least twice as many films as the favourite colour, which should change nothing.
The experiment asks the 9B model with the first version that works, in the order above: the first one
keeps every part of the question in the work plan. If none works, it asks the 4B model with the
question as it is.
"""

import argparse
import itertools
from pathlib import Path

import numpy as np

from pilot import analysis32m, run32m
from pilot import config as C
from pilot.compare_ids import low_first

VERSIONS = {"trial4_ratings": "number of ratings shown", "trial4_no_genres": "favourite genres left out",
            "trial4_both": "both changes"}
COLUMNS = {"trial1": "4B, as it is", "trial3": "9B, as it is", **{run: f"9B, {how}" for run, how in VERSIONS.items()}}


def shared_by_agents(records: list[dict]) -> float:
    """How many of ten films two of the four agents have in common, on average."""
    cells: dict = {}
    for r in records:
        if r["valid"] and analysis32m.EXPLAINED.get(analysis32m.code_of(r)) in C.DEMO_AGENTS:
            cells.setdefault((r["set_idx"], r["order_idx"], r["wording"]), []).append(set(r["ranking"]))
    return float(np.mean([len(a & b) for lists in cells.values() for a, b in itertools.combinations(lists, 2)]))


def replaced(out: dict, slot: str) -> float:
    return 10 - out["flip_means"][slot]["films_kept"]


def works(out: dict) -> list[tuple[str, bool]]:
    """The rule above for one version of the question."""
    health, half_gap = out["health"], out["real_user_gap"] / 2
    return [("every answer is valid", health["valid"] == health["planned_calls"]),
            (f"the list gets at least {half_gap:.1f} points less popular", out["checks"]["niche"]["mean"] <= -half_gap),
            ("the popularity sentence replaces at least twice as many films as the colour",
             replaced(out, "niche") >= 2 * replaced(out, "colour"))]


def decide(outs: dict[str, dict]) -> str | None:
    """The run whose model and question the experiment takes, or None while trial 4 is unfinished."""
    if not all(run in outs and outs[run]["health"]["calls"] == outs[run]["health"]["planned_calls"] for run in VERSIONS):
        return None
    return next((run for run in VERSIONS if all(ok for _, ok in works(outs[run]))), "trial1")


def report(records: dict[str, list[dict]], sets: dict) -> str:
    outs = {run: analysis32m.analyse(rows, sets, run) for run, rows in records.items()}
    rows = [
        ("Valid answers", lambda r: f"{outs[r]['health']['valid']} of {outs[r]['health']['planned_calls']}"),
        ("Seconds per answer (median)", lambda r: f"{outs[r]['health']['median_s']:.1f}"),
        *[(f"Films of ten replaced by the sentence: {analysis32m.NAMES[s]}", lambda r, s=s: f"{replaced(outs[r], s):.2f}") for s in C.SLOTS],
        ("Little-known instead of well-known: change in popularity (percentile points)", lambda r: f"{outs[r]['checks']['niche']['mean']:.1f}"),
        ("Films of ten that two of the four agents share", lambda r: f"{shared_by_agents(records[r]):.1f}"),
        ("First places from places 10 to 20 of the list (fair: 55%)", lambda r: f"{low_first(outs[r]):.0%}"),
    ]
    md = ["# Which model and which question for the experiment?", "",
          "One trial user and the same 20 films in every column. The 4B model saw them in three shuffled orders, the 9B model in four rotated ones.", "",
          "| | " + " | ".join(COLUMNS[r] for r in outs) + " |", "|---|" + "---:|" * len(outs)]
    md += [f"| {name} | " + " | ".join(value(r) for r in outs) + " |" for name, value in rows]
    md += ["", "## The rule", "", "Written before trial 4. A version of the question works when all three hold, and the experiment takes the first one that works.", ""]
    for run, how in VERSIONS.items():
        md.append(f"- {how[0].upper() + how[1:]}: " + ("no answers yet" if run not in outs else "; ".join(f"{name}: {'yes' if ok else 'no'}" for name, ok in works(outs[run]))))
    choice = decide(outs)
    md += ["", "**Result: " + ("open until trial 4 is complete.**" if choice is None else
                               "the 4B model with the question as it is.**" if choice == "trial1" else f"the 9B model, {VERSIONS[choice]}.**"), ""]
    return "\n".join(md)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=run32m.RESULTS_DIR, help="folder with new answers; the saved trials are read from the repository")
    folder = ap.parse_args(argv).out
    sets, records = run32m.load_sets(), {}
    for run in COLUMNS:
        rows = run32m.Store(folder, run, sets).records() or run32m.Store(run32m.RESULTS_DIR, run, sets).records()
        if rows:
            records[run] = rows
    text = report(records, sets)
    (folder / "prompts_comparison.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
