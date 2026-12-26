"""pilot.data32m on a small synthetic copy of the ml-32m files."""

import numpy as np
import pandas as pd
import pytest

from pilot import data32m


@pytest.fixture
def folder(tmp_path):
    rng = np.random.default_rng(0)
    n_films, n_users = 800, 300
    weight = 1 / np.arange(1, n_films + 1) ** 0.6
    rows = []
    for user in range(1, n_users + 1):
        films = rng.choice(n_films, size=rng.integers(60, 200), replace=False, p=weight / weight.sum())
        for t, film in enumerate(films):
            rows.append((user, film + 1, float(rng.integers(2, 11)) / 2, 1000 + t))
    pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"]).to_csv(
        tmp_path / "ratings.csv", index=False)
    pd.DataFrame({"movieId": range(1, n_films + 1),
                  "title": [f"Film {i}, The (1999)" for i in range(1, n_films + 1)],
                  "genres": ["Drama|Comedy", "Drama", "(no genres listed)", "Action"] * (n_films // 4)}).to_csv(tmp_path / "movies.csv", index=False)
    return tmp_path


def fake_embed(movies):
    v = np.random.default_rng(1).normal(size=(len(movies), 8))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_lists_are_balanced_unseen_and_reproducible(folder):
    pytest.importorskip("implicit")
    a = data32m.prepare(folder, n_lists=3, n_dry_run=1, min_ratings=20, embed_fn=fake_embed)
    b = data32m.prepare(folder, n_lists=3, n_dry_run=1, min_ratings=20, embed_fn=fake_embed)
    assert a["sets"] == b["sets"]
    assert [s["role"] for s in a["sets"]] == ["experiment"] * 3 + ["dry_run"]
    assert len({s["user_id"] for s in a["sets"]}) == 4
    ratings = pd.read_csv(folder / "ratings.csv")
    for s in a["sets"]:
        ids = [c["movie_id"] for c in s["candidates"]]
        assert len(set(ids)) == 20
        assert sum(c["group"] == "popular" for c in s["candidates"]) == 10
        assert not set(ids) & set(ratings[ratings.userId == s["user_id"]].movieId)
        assert all(c["n_ratings"] >= 20 for c in s["candidates"])
        assert s["candidates"][0]["title"].startswith("The Film")
        counts = list(s["liked_genres"].values())
        assert counts == sorted(counts, reverse=True)
        assert set(s["liked_genres"]) == {"Drama", "Comedy", "Action"}
        assert s["liked_genres"]["Drama"] >= s["liked_genres"]["Comedy"]
