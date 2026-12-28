"""The comparison of the two trials and the rule that picks the film IDs for the experiment."""

import numpy as np
import pytest
from test_analysis32m import planted

from pilot import compare_ids, run32m
from pilot import analysis32m as A


def first_from_the_top(records):
    """What the pilots showed: the best film among C01-C09 always comes first."""
    out = []
    for r in records:
        best = next(m for m in r["ranking"] if r["order"].index(m) < 9)
        out.append({**r, "ranking": [best] + [m for m in r["ranking"] if m != best]})
    return out


@pytest.fixture(scope="module")
def trials():
    sets = run32m.load_sets()
    fair = planted(sets, "dry_run")
    return sets, first_from_the_top(fair), fair


def test_letters_are_chosen_when_every_film_can_come_first(trials):
    sets, stuck, fair = trials
    text = compare_ids.report({"numbers": stuck, "letters": fair}, sets)
    assert "**Result: letters.**" in text and "nan" not in text.lower()
    assert "| First places from places 1 to 9 (fair share 45%) | 100% |" in text
    assert "108 pairs of answers" in text


@pytest.mark.parametrize("spoil", ["same problem", "invalid answer", "popularity sentence fails"])
def test_numbers_stay_when_the_rule_is_not_met(trials, spoil):
    sets, stuck, fair = trials
    letters = {"same problem": stuck,
               "invalid answer": [{**fair[0], "valid": False, "ranking": None}, *fair[1:]],
               "popularity sentence fails": planted(sets, "dry_run", niche_works=False)}[spoil]
    choice, checks = compare_ids.decide(A.analyse(letters, sets))
    assert choice == "numbers" and [ok for _, ok in checks] == [spoil != "invalid answer", spoil != "same problem",
                                                               spoil != "popularity sentence fails"]


def test_an_unfinished_second_trial_does_not_decide(trials):
    sets, _, fair = trials
    assert compare_ids.decide(A.analyse(fair[:90], sets))[0] == "numbers"


def test_both_trials_are_needed(tmp_path):
    with pytest.raises(SystemExit, match="dry_run.jsonl, dry_run_letters.jsonl"):
        compare_ids.main(["--out", str(tmp_path)])
