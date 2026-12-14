"""Data prep rules (needs MovieLens 1M in data/: python -m pilot.download_data)."""

import pytest

from pilot import config as C

pytestmark = pytest.mark.skipif(not (C.DATA_DIR / "ratings.dat").exists(),
                                reason="run python -m pilot.download_data first")


@pytest.fixture(scope="module")
def prepared():
    from pilot.data import prepare

    return prepare()


@pytest.fixture(scope="module")
def ratings():
    from pilot.data import load_ratings

    return load_ratings()


def test_readable_titles():
    from pilot.data import readable_title

    assert readable_title("Matrix, The (1999)") == "The Matrix (1999)"
    assert readable_title("Toy Story (1995)") == "Toy Story (1995)"


def test_each_set_has_10_popular_and_10_long_tail(prepared):
    for s in prepared["sets"]:
        groups = [c["group"] for c in s["candidates"]]
        assert groups.count("popular") == 10 and groups.count("long_tail") == 10
        for c in s["candidates"]:
            if c["group"] == "popular":
                assert c["pop_pct"] >= C.POPULAR_PCT
            else:
                assert c["pop_pct"] <= C.LONG_TAIL_PCT and c["n_ratings"] >= C.MIN_RATINGS


def test_candidates_are_new_to_the_user_and_history_is_liked(prepared, ratings):
    for s in prepared["sets"]:
        seen = set(ratings.loc[ratings.user_id == s["user_id"], "movie_id"])
        assert not seen & {c["movie_id"] for c in s["candidates"]}
        assert len(s["history"]) == C.HISTORY_LEN
        liked = ratings[(ratings.user_id == s["user_id"]) & (ratings.rating >= 4)]
        assert {h["movie_id"] for h in s["history"]} <= set(liked.movie_id)
        assert s["quartile"] in ("Q2", "Q3")


def test_candidates_sorted_by_content_score_and_seeded(prepared):
    from pilot.data import prepare

    for s in prepared["sets"]:
        scores = [c["content_score"] for c in s["candidates"]]
        assert scores == sorted(scores, reverse=True)
    again = prepare()
    assert [c["movie_id"] for c in again["sets"][0]["candidates"]] == \
           [c["movie_id"] for c in prepared["sets"][0]["candidates"]]


def test_calibration_gap_is_positive(prepared):
    q = prepared["calibration"]["mean_pop_pct_by_quartile"]
    assert q["Q1"] < q["Q2"] < q["Q3"] < q["Q4"]
    assert prepared["calibration"]["gap_Q4_minus_Q1"] > 0
