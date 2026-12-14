"""Load MovieLens 1M and choose the 20 candidate movies for the pilot.

Popularity of a movie = how many ratings it has in MovieLens 1M.
The 20 candidates are a fixed, seeded mix of:
  * 10 popular movies     : drawn from the 200 most-rated movies (>= ~1,000 ratings each)
  * 10 less-known movies  : drawn from movies with 20-150 ratings
The mix guarantees the "niche" persona has niche movies to pick, and the
"mainstream" persona has popular ones. No recommender model is used in the pilot.
"""

import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "ml-1m"

POPULAR_TOP_N = 200
LESS_KNOWN_MIN_RATINGS = 20
LESS_KNOWN_MAX_RATINGS = 150


def readable_title(title: str) -> str:
    """MovieLens stores 'Matrix, The (1999)'; the model knows it as 'The Matrix (1999)'."""
    match = re.match(r"^(.*), (The|A|An) (\(\d{4}\))$", title)
    if match:
        name, article, year = match.groups()
        return f"{article} {name} {year}"
    return title


def load_movies(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """One row per rated movie: movie_id, title, genres, year, n_ratings, popularity_rank."""
    movies = pd.read_csv(
        data_dir / "movies.dat",
        sep="::",
        engine="python",
        names=["movie_id", "title", "genres"],
        encoding="latin-1",
    )
    # ratings.dat is "user::movie::rating::time"; splitting on ":" leaves empty columns in between.
    ratings = pd.read_csv(
        data_dir / "ratings.dat", sep=":", header=None, usecols=[0, 2, 4, 6],
        names=["user_id", "movie_id", "rating", "timestamp"],
    )
    counts = ratings.groupby("movie_id").size().rename("n_ratings").reset_index()

    movies = movies.merge(counts, on="movie_id", how="inner")  # drop never-rated movies
    movies["title"] = movies["title"].map(readable_title)
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(int)
    movies["genres"] = movies["genres"].str.replace("|", ", ")
    movies = movies.sort_values("n_ratings", ascending=False).reset_index(drop=True)
    movies["popularity_rank"] = movies.index + 1  # 1 = most rated
    return movies


def pick_candidates(movies: pd.DataFrame, n_each: int = 10, seed: int = 42) -> pd.DataFrame:
    """Return 2 * n_each candidate movies with a 'group' column (popular / less_known)."""
    popular_pool = movies[movies["popularity_rank"] <= POPULAR_TOP_N]
    less_known_pool = movies[
        movies["n_ratings"].between(LESS_KNOWN_MIN_RATINGS, LESS_KNOWN_MAX_RATINGS)
    ]
    popular = popular_pool.sample(n_each, random_state=seed).assign(group="popular")
    less_known = less_known_pool.sample(n_each, random_state=seed).assign(group="less_known")
    return pd.concat([popular, less_known]).reset_index(drop=True)
