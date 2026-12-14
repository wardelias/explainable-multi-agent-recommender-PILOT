import pytest

from pilot.v1.data import DATA_DIR, load_movies, pick_candidates, readable_title
from pilot.v1.personas import MAINSTREAM_LEVELS, build_messages, persona_text


def test_personas_differ_in_exactly_one_sentence():
    a, b = persona_text("mainstream"), persona_text("niche")
    diff = [(x, y) for x, y in zip(a.split(". "), b.split(". ")) if x != y]
    assert len(diff) == 1


def test_persona_levels_have_matched_length():
    words = [len(s.split()) for s in MAINSTREAM_LEVELS.values()]
    chars = [len(s) for s in MAINSTREAM_LEVELS.values()]
    assert words[0] == words[1]
    assert abs(chars[0] - chars[1]) <= 3


def test_readable_title():
    assert readable_title("Matrix, The (1999)") == "The Matrix (1999)"
    assert readable_title("Alien (1979)") == "Alien (1979)"


needs_data = pytest.mark.skipif(not DATA_DIR.exists(), reason="run python -m pilot.download_data first")


@needs_data
def test_candidates_are_a_fixed_popular_and_less_known_mix():
    movies = load_movies()
    c1, c2 = pick_candidates(movies), pick_candidates(movies)
    assert list(c1.movie_id) == list(c2.movie_id)  # same seed -> same candidates
    assert len(c1) == 20 and c1.movie_id.is_unique
    assert (c1.group == "popular").sum() == 10
    popular = c1[c1.group == "popular"]
    less_known = c1[c1.group == "less_known"]
    assert popular.n_ratings.min() > less_known.n_ratings.max()


@needs_data
def test_prompt_lists_every_candidate_once():
    candidates = pick_candidates(load_movies())
    prompt = build_messages("niche", candidates)[1]["content"]
    for movie_id in candidates.movie_id:
        assert prompt.count(f"\n{movie_id} | ") == 1
