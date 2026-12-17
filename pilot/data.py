"""Data prep on MovieLens 1M (board frame 1, "Data prep" + "Recommender").

What this builds, step by step:
  1. Popularity percentile of every rated film (share of films with fewer ratings).
  2. User mainstreaminess = mean popularity percentile of the films a user rated,
     split into quartiles Q1 (least mainstream) .. Q4. The gap between the Q4 and
     Q1 users is the "calibration gap" that hypothesis H4 compares against.
  3. Film embeddings: a small sentence-embedding model on "title | genres".
  4. Seed users: users in the middle quartiles (Q2-Q3) with 50-300 ratings whose
     5 most recent liked films (>= 4 stars) mix popular and less popular films.
     Those 5 films are the shared history in the prompt.
  5. Score unseen movies by history cosine (original) or by collaborative
     filtering (--recommender als). Retain cosine for the novelty metric in
     both cases. Only the chosen recommender selects movies and breaks ties.
  6. 20 candidates per seed user: 10 popular (percentile >= 90) + 10 long-tail
     (percentile <= 50, >= 20 ratings), none of which the user has rated. Inside
     each pool, draw one film per stratum from the recommender's top 150.
"""

import argparse
import json
import re

import numpy as np
import pandas as pd

from pilot import config as C


def readable_title(title: str) -> str:
    """MovieLens stores 'Matrix, The (1999)'; the model knows 'The Matrix (1999)'."""
    match = re.match(r"^(.*), (The|A|An|Les|La|Le|L'|Il|El|Das|Der|Die) (\(\d{4}\))$", title)
    if match:
        name, article, year = match.groups()
        sep = "" if article.endswith("'") else " "
        return f"{article}{sep}{name} {year}"
    return title


def load_ratings() -> pd.DataFrame:
    # ratings.dat is "user::movie::rating::time"; splitting on ":" leaves empty columns.
    return pd.read_csv(
        C.DATA_DIR / "ratings.dat", sep=":", header=None, usecols=[0, 2, 4, 6],
        names=["user_id", "movie_id", "rating", "timestamp"],
    )


def load_movies(ratings: pd.DataFrame) -> pd.DataFrame:
    movies = pd.read_csv(
        C.DATA_DIR / "movies.dat", sep="::", engine="python",
        names=["movie_id", "title", "genres"], encoding="latin-1",
    )
    counts = ratings.groupby("movie_id").size().rename("n_ratings")
    movies = movies.join(counts, on="movie_id", how="inner")  # drop never-rated films
    movies["title"] = movies["title"].map(readable_title)
    movies["genres"] = movies["genres"].str.split("|")
    # Percentile: 100 = most rated film, ~0 = least rated.
    movies["pop_pct"] = movies["n_ratings"].rank(pct=True, method="average") * 100
    return movies.set_index("movie_id").sort_values("n_ratings", ascending=False)


def user_profiles(ratings: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    r = ratings.join(movies["pop_pct"], on="movie_id")
    users = r.groupby("user_id").agg(
        n_ratings=("movie_id", "size"), mainstreaminess=("pop_pct", "mean")
    )
    users["quartile"] = pd.qcut(users["mainstreaminess"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    return users


def calibration_gap(users: pd.DataFrame) -> dict:
    """How far apart real least- and most-mainstream users are (H4 yardstick)."""
    by_q = users.groupby("quartile", observed=True)["mainstreaminess"].mean()
    return {
        "mean_pop_pct_by_quartile": {q: round(float(v), 2) for q, v in by_q.items()},
        "gap_Q4_minus_Q1": round(float(by_q["Q4"] - by_q["Q1"]), 2),
    }


def film_text(row) -> str:
    return f"{row.title} | {', '.join(row.genres)}"


def film_embeddings(movies: pd.DataFrame) -> np.ndarray:
    """Unit-length embeddings, one row per film in `movies` order; cached on disk."""
    C.CACHE_DIR.mkdir(exist_ok=True)
    path = C.CACHE_DIR / "film_embeddings_ml1m.npz"
    if path.exists():
        cached = np.load(path)
        if np.array_equal(cached["movie_id"], movies.index.to_numpy()):
            return cached["emb"]
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(C.EMBED_MODEL_ID, device="cpu")
    texts = [film_text(row) for row in movies.itertuples()]
    emb = model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
