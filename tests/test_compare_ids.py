"""The comparison of trials 1 and 2 and the rule that picked the film IDs for the experiment."""

import pytest
from test_analysis32m import planted

from pilot import analysis32m as A
from pilot import compare_ids, run32m


def first_from_the_top(records):
    """What the pilots and both trials showed: the best film among the first nine always comes first."""
    out = []
    for r in records:
        best = next(m for m in r["ranking"] if r["order"].index(m) < 9)
        out.append({**r, "ranking": [best] + [m for m in r["ranking"] if m != best]})
    return out


@pytest.fixture(scope="module")
def trials():
    sets = run32m.load_sets()
    fair = planted(sets, "trial2")
    return sets, first_from_the_top(fair), fair


def test_letters_are_chosen_when_every_film_can_come_first(trials):
    sets, stuck, fair = trials
    text = compare_ids.report({"numbers": stuck, "letters": fair}, sets)
    assert "**Result: letters.**" in text and "nan" not in text.lower()
    assert "| First places from places 1 to 9 of the list | 100% |" in text and "108 pairs of answers" in text


@pytest.mark.parametrize("spoil", ["same problem", "invalid answer", "popularity sentence fails"])
def test_numbers_stay_when_the_rule_is_not_met(trials, spoil):
    sets, stuck, fair = trials
    letters = {"same problem": stuck,
               "invalid answer": [{**fair[0], "valid": False, "ranking": None}, *fair[1:]],
               "popularity sentence fails": planted(sets, "trial2", niche_works=False)}[spoil]
    choice, checks = compare_ids.decide(A.analyse(letters, sets, "trial2"))
    assert choice == "numbers" and [ok for _, ok in checks] == [spoil != "invalid answer", spoil != "same problem",
                                                               spoil != "popularity sentence fails"]


def test_wins_again_counts_by_place_in_the_other_order():
    films = list(range(20))
    record = {"condition": "neutral", "set_idx": 0, "wording": "A", "valid": True}
    records = [{**record, "order_idx": 0, "order": films, "ranking": [3, 1]},
               {**record, "order_idx": 1, "order": films[::-1], "ranking": [19, 3]},  # film 3 is at place 17 here
               {**record, "order_idx": 2, "order": films[2:] + films[:2], "ranking": [3, 5]}]  # and at place 2 here
    assert compare_ids.wins_again(records) == {"1 to 9": (2, 2), "10 to 20": (0, 4)}


def test_the_real_trials_keep_the_numbers(tmp_path):
    """The saved report is current, and letters did not solve the problem."""
    for run in ("trial1", "trial2"):
        (tmp_path / f"{run}.jsonl").write_bytes((run32m.RESULTS_DIR / f"{run}.jsonl").read_bytes())
    compare_ids.main(["--out", str(tmp_path)])
    text = (tmp_path / "ids_comparison.md").read_text(encoding="utf-8")
    assert text == (run32m.RESULTS_DIR / "ids_comparison.md").read_text(encoding="utf-8")
    assert "**Result: numbers.**" in text and "| 0 of 47 times | 0 of 44 times |" in text


def test_both_trials_are_needed(tmp_path):
    with pytest.raises(SystemExit, match="trial1.jsonl, trial2.jsonl"):
        compare_ids.main(["--out", str(tmp_path)])
