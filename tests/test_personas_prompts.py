"""The persona and prompt rules from the board, checked in code."""

import re

import pytest

from pilot import config as C
from pilot.agent import make_request, shuffled_order
from pilot.personas import differing_slots, taste_sentences
from pilot.prompts import SYSTEM_PROMPT, build_messages

HISTORY = [{"title": f"Old Film {i} (1990)"} for i in range(1, 6)]
CANDS = [
    {"movie_id": 100 + i, "title": f"Film {i} (2000)", "genres": ["Drama"], "pop_pct": 99.0,
     "n_ratings": 5000, "group": "popular", "content_score": 0.5}
    for i in range(20)
]
CSET = {"user_id": 1, "history": HISTORY, "candidates": CANDS}


def test_flip_pairs_differ_in_exactly_one_sentence():
    for a, b, slot in C.FLIP_PAIRS:
        assert differing_slots(a, b) == [slot]
        sa, sb = taste_sentences(a), taste_sentences(b)
        assert sum(x != y for x, y in zip(sa, sb)) == 1


def test_h3_pairs_differ_in_the_named_attribute():
    for a, b, slot, _ in C.H3_PAIRS:
        assert differing_slots(a, b) == [slot]


def test_demo_agents_match_the_board():
    lv = lambda c: tuple(C.CONDITIONS[c][s] for s in ("niche", "narrow", "novelty"))  # noqa: E731
    assert lv("reference") == ("mainstream", "broad", "similar")
    assert lv("hidden_gem") == ("niche", "broad", "different")
    assert lv("genre_loyalist") == ("mainstream", "narrow", "different")
    assert lv("deep_cut") == ("niche", "narrow", "similar")


def test_levels_have_matched_length():
    for slot, lv in C.ATTRIBUTES.items():
        a, b = lv.values()
        assert abs(len(a) - len(b)) <= 3, slot


def test_neutral_persona_matches_length_and_count():
    taste = taste_sentences("reference")
    neutral = taste_sentences("neutral")
    assert len(neutral) == len(taste)
    assert abs(sum(map(len, neutral)) - sum(map(len, taste))) <= 10


@pytest.mark.parametrize("wording", C.WORDINGS)
def test_only_the_taste_block_differs(wording):
    a = build_messages(HISTORY, taste_sentences("reference"), CANDS, wording)
    b = build_messages(HISTORY, taste_sentences("flip_niche"), CANDS, wording)
    assert a[0]["content"] == b[0]["content"] == SYSTEM_PROMPT
    diff = [(x, y) for x, y in zip(a[1]["content"].splitlines(), b[1]["content"].splitlines()) if x != y]
    if wording == "A":
        assert diff == [("- " + C.ATTRIBUTES["niche"]["mainstream"], "- " + C.ATTRIBUTES["niche"]["niche"])]
    else:
        assert len(diff) == 1 and diff[0][0].startswith("My taste: ")


@pytest.mark.parametrize("wording", C.WORDINGS)
def test_no_persona_drops_the_block_but_keeps_the_task(wording):
    with_p = build_messages(HISTORY, taste_sentences("reference"), CANDS, wording)[1]["content"]
    without = build_messages(HISTORY, taste_sentences("no_persona"), CANDS, wording)[1]["content"]
    assert "My taste" not in without
    assert with_p.splitlines()[-4:] == without.splitlines()[-4:]


@pytest.mark.parametrize("wording", C.WORDINGS)
def test_candidates_listed_once_without_popularity(wording):
    text = build_messages(HISTORY, None, CANDS, wording)[1]["content"]
    lines = [ln for ln in text.splitlines() if re.match(r"^C\d\d\. ", ln)]
    # each candidate exactly once, as "ID. title | genres" and nothing else (no popularity)
    assert lines == [f"C{i:02d}. {c['title']} | Drama" for i, c in enumerate(CANDS, start=1)]
    assert "5000" not in text


def test_order_is_shared_by_personas_and_wordings_but_differs_between_orders():
    reqs = [make_request(c, CSET, 0, 1, w) for c in ("reference", "flip_niche") for w in C.WORDINGS]
    assert all(r["order"] == reqs[0]["order"] for r in reqs)
    assert shuffled_order(20, 0, 0) != shuffled_order(20, 0, 1)
    assert shuffled_order(20, 0, 0) != shuffled_order(20, 1, 0)
    assert sorted(shuffled_order(20, 0, 0)) == list(range(20))
