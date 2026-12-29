"""The comparison of the models and questions, and the rule that picks them for the experiment."""

import pytest
from test_analysis32m import planted

from pilot import analysis32m as A
from pilot import compare_prompts as P
from pilot import run32m


@pytest.fixture(scope="module")
def answers():
    """For each version of trial 4: answers that follow the popularity sentence, or do not."""
    sets = run32m.load_sets()
    return sets, {run: {works: planted(sets, run, niche_works=works) for works in (True, False)} for run in P.VERSIONS}


@pytest.mark.parametrize("works, choice", [
    ((True, True, True), "trial4_ratings"), ((False, True, True), "trial4_no_genres"),
    ((False, False, True), "trial4_both"), ((False, False, False), "trial1")])
def test_the_first_version_that_works_is_taken(answers, works, choice):
    sets, planted_by = answers
    records = {run: planted_by[run][ok] for run, ok in zip(P.VERSIONS, works)}
    outs = {run: A.analyse(rows, sets, run) for run, rows in records.items()}
    assert P.decide(outs) == choice
    text = P.report(records, sets)
    assert ("the 4B model with the question as it is" if choice == "trial1" else P.VERSIONS[choice] + ".**") in text.split("**Result")[1]
    assert "nan" not in text.lower()


def test_each_part_of_the_rule_can_fail(answers):
    sets, planted_by = answers
    good = planted_by["trial4_ratings"][True]
    spoiled = {0: [{**good[0], "valid": False, "ranking": None}, *good[1:]], 1: planted_by["trial4_ratings"][False],
               2: planted(sets, "trial4_ratings", shuffles={"colour": 4.0})}  # a favourite colour that changes the list
    for part, records in spoiled.items():
        checks = [ok for _, ok in P.works(A.analyse(records, sets, "trial4_ratings"))]
        assert checks == [i != part for i in range(3)]


def test_nothing_is_decided_before_trial_4_is_complete(answers):
    sets, planted_by = answers
    records = {run: planted_by[run][True] for run in P.VERSIONS}
    records["trial4_both"] = records["trial4_both"][:143]
    assert P.decide({run: A.analyse(rows, sets, run) for run, rows in records.items()}) is None
    assert "open until trial 4 is complete" in P.report({"trial4_ratings": records["trial4_ratings"]}, sets)


def test_shared_films_by_hand():
    agents = {"0000": [1, 2, 3], "0110": [1, 2, 4], "1010": [1, 2, 3], "1100": [7, 8, 9]}
    slots = list(P.C.SLOTS)
    levels = lambda code: {s: next(v for v in P.C.ATTRIBUTES[s] if (v == P.C.REFERENCE[s]) == (bit == "0")) for s, bit in zip(slots, code)}  # noqa: E731
    codes = [A.code_of({"levels": P.C.CONDITIONS[a]}) for a in P.C.DEMO_AGENTS]
    records = [{"valid": True, "condition": "x", "levels": levels(code), "set_idx": 0, "order_idx": 0, "wording": "A", "ranking": films}
               for code, films in zip(codes, agents.values())]
    assert P.shared_by_agents(records) == (2 + 3 + 0 + 2 + 0 + 0) / 6


def test_the_saved_report_is_current(tmp_path):
    P.main(["--out", str(tmp_path)])
    text = (tmp_path / "prompts_comparison.md").read_text(encoding="utf-8")
    assert text == (run32m.RESULTS_DIR / "prompts_comparison.md").read_text(encoding="utf-8")
    assert "| 3.15 | 1.25 |" in text and "| -8.7 | -0.1 |" in text and "| 6.4 | 9.0 |" in text
