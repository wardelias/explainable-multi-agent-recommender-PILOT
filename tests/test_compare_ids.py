"""The comparison of the two trials and the rule that picks the film IDs for the experiment."""

import json

import pytest
from test_analysis32m import planted

from pilot import analysis32m as A
from pilot import compare_ids, run32m

FAVOURITE = 140160  # Descendants (2015): first in 71 of the 108 answers of the first trial, at place 4, 5 and 2


def upside_down(records):
    """The same preferences on the lists turned upside down, so the place has no effect."""
    return [{**r, "order": r["order"][::-1]} for r in records if r["wording"] == "A"]


def first_from_the_top(records):
    """What the pilots and the first trial showed: the best film among C01-C09 always comes first."""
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


def decide(letters, mirrored, sets):
    choice, checks = compare_ids.decide(A.analyse(letters, sets), compare_ids.lower_half(letters, mirrored), 54)
    return choice, [ok for _, ok in checks]


def test_letters_are_chosen_when_the_film_decides(trials):
    sets, stuck, fair = trials
    text = compare_ids.report({"numbers": stuck, "letters": fair}, upside_down(fair), sets)
    assert "**Result: letters.**" in text and "nan" not in text.lower() and "rotated" not in text
    assert "| First places from places 1 to 9 | 100% |" in text and "108 pairs of answers" in text
    for line in ("54 of 54 lists", "First places from the lower half: 50%", "All picks from the lower half: 50%", "54 of 54 times"):
        assert line in text


def test_a_favourite_that_is_always_near_the_top_does_not_count_against_letters(trials):
    """It did under the first version of the rule, which looked at the three shuffled orders only."""
    sets, _, fair = trials
    letters = [{**r, "ranking": [FAVOURITE] + [m for m in r["ranking"] if m != FAVOURITE][:9]} for r in fair]
    assert A.analyse(letters, sets)["position"]["first_1_to_9"] == 1
    assert decide(letters, upside_down(letters), sets) == ("letters", [True, True, True])


def test_numbers_stay_when_the_place_decides(trials):
    sets, stuck, fair = trials
    turned = first_from_the_top(upside_down(fair))
    assert decide(stuck, turned, sets) == ("numbers", [True, False, True])
    text = compare_ids.report({"numbers": stuck, "letters": stuck}, turned, sets)
    assert "First places from the lower half: 0%" in text and "four rotated film orders" in text


@pytest.mark.parametrize("spoil, result", [
    ("an invalid answer", [False, True, True]), ("an invalid upside-down answer", [False, True, True]),
    ("unfinished", [False, True, True]), ("no upside-down lists", [False, False, True]),
    ("the popularity sentence fails", [True, True, False])])
def test_numbers_stay_when_the_rule_is_not_met(trials, spoil, result):
    sets, _, fair = trials
    turned, invalid = upside_down(fair), {"valid": False, "ranking": None}
    letters, mirrored = {
        "an invalid answer": ([{**fair[-1], **invalid}, *fair[:-1]], turned),
        "an invalid upside-down answer": (fair, [{**turned[0], **invalid}, *turned[1:]]),
        "unfinished": (fair[:90], turned[:40]),
        "no upside-down lists": (fair, []),
        "the popularity sentence fails": (lambda r: (r, upside_down(r)))(planted(sets, "dry_run", niche_works=False))}[spoil]
    assert decide(letters, mirrored, sets) == ("numbers", result)


def test_command_line(tmp_path):
    class FakeLLM:
        model_id, constrained, hardware = "fake", True, "stand-in"

        def generate(self, messages, schema=None, max_new_tokens=200):
            ids = schema["properties"]["ranking"]["items"]["enum"]
            text = json.dumps({"ranking": ids[len(messages[1]["content"]) % 9:][:10], "rationale": "x", "key_trait": "none"})
            return {"text": text, "prompt_tokens": 1, "output_tokens": 1, "seconds": 0.0, "constrained": True}

    folder = ["--out", str(tmp_path)]
    with pytest.raises(SystemExit, match="dry_run.jsonl, dry_run_letters.jsonl, dry_run_letters_mirrored.jsonl"):
        compare_ids.main(folder)
    for extra in ([], ["--ids", "letters"], ["--ids", "letters", "--mirrored"]):
        run32m.run(run32m.arguments(["--dry-run", "--model", "fake", "--no-mlflow", *folder, *extra]), lambda model: FakeLLM())
    compare_ids.main(folder)
    text = (tmp_path / "ids_comparison.md").read_text(encoding="utf-8")
    assert "First places from the lower half: 0%" in text and "**Result: numbers.**" in text  # it only reads the top
