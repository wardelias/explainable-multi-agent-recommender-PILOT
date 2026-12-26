"""Data preparation for the main experiment on MovieLens 32M.

    python -m pilot.data32m              # download, train ALS, build the candidate lists

Writes results/data_ml32m/candidate_sets.json. The sampling rule is the pilot's
(pilot.data.build_candidate_set): 10 popular + 10 long-tail films per user.

One difference from the 1M pilot: films need at least 50 ratings, and popularity
percentiles are computed among those films. Over the whole 32M catalogue the
bottom half has only a handful of ratings per film.
"""

import argparse
import hashlib
import json
import urllib.request
import zipfile

import pandas as pd

from pilot import config as C
from pilot import data as D

URL = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"
RAW_DIR = C.ROOT / "data" / "raw"
OUT_PATH = C.ROOT / "results" / "data_ml32m" / "candidate_sets.json"
MIN_RATINGS = 50
N_LISTS = 10  # work plan: ten candidate lists
N_DRY_RUN = 1  # work plan: the full trial run uses a separate user


def download() -> None:
    """Fetch and unpack ml-32m, checked against the MD5 GroupLens publishes."""
    target = RAW_DIR / "ml-32m"
    if (target / "ratings.csv").exists():
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / "ml-32m.zip"
    if not zip_path.exists():
        print(f"Downloading {URL} ...", flush=True)
        urllib.request.urlretrieve(URL, zip_path)
    with urllib.request.urlopen(URL + ".md5") as response:
        published = response.read().decode()
    digest = hashlib.md5()
    with zip_path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() not in published:
        raise SystemExit(f"MD5 mismatch for {zip_path}. Delete it and run again.")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(RAW_DIR)


def load(folder, min_ratings: int = MIN_RATINGS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ratings and films in the column names the pilot code uses."""
    ratings = pd.read_csv(
        folder / "ratings.csv",
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"},
    ).rename(columns={"userId": "user_id", "movieId": "movie_id"})
    counts = ratings.groupby("movie_id").size().rename("n_ratings")
    movies = pd.read_csv(folder / "movies.csv").rename(columns={"movieId": "movie_id"})
    movies = movies.set_index("movie_id").join(counts[counts >= min_ratings], how="inner")
    movies.index.name = "movie_id"
    movies["title"] = movies["title"].str.strip().map(D.readable_title)
    movies["genres"] = movies["genres"].str.split("|")
    movies["pop_pct"] = movies["n_ratings"].rank(pct=True, method="average") * 100
    movies = movies.sort_values("n_ratings", ascending=False)
    return ratings[ratings.movie_id.isin(movies.index)], movies


def embed(movies: pd.DataFrame):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(C.EMBED_MODEL_ID)
    texts = [D.film_text(row) for row in movies.itertuples()]
    return model.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=True)


def liked_genres(ratings: pd.DataFrame, movies: pd.DataFrame, user) -> dict:
    """How often each genre appears among the films the user rated 4 or higher."""
    liked = ratings[(ratings.user_id == user) & (ratings.rating >= C.HISTORY_MIN_RATING)]
    genres = movies.loc[liked.movie_id, "genres"].explode()
    counts = genres[genres != "(no genres listed)"].value_counts()
    return dict(sorted(((g, int(n)) for g, n in counts.items()), key=lambda kv: (-kv[1], kv[0])))


def prepare(folder, n_lists: int = N_LISTS, n_dry_run: int = N_DRY_RUN,
            min_ratings: int = MIN_RATINGS, embed_fn=embed) -> dict:
    from pilot.als import fit_scores

    ratings, movies = load(folder, min_ratings)
    users = D.user_profiles(ratings, movies)
    chosen = D.pick_seed_users(ratings, movies, users, n_lists + n_dry_run, C.DATA_SEED)
    print(f"Training ALS on {len(ratings):,} ratings ...", flush=True)
    scores, params = fit_scores(ratings, chosen)
    emb = embed_fn(movies)
    sets = []
    for i, user in enumerate(chosen):
        s = D.build_candidate_set(ratings, movies, emb, user, C.DATA_SEED + i, scores[user])
        s["role"] = "experiment" if i < n_lists else "dry_run"
        s["quartile"] = str(users.loc[user, "quartile"])
        s["mainstreaminess"] = round(float(users.loc[user, "mainstreaminess"]), 2)
        s["liked_genres"] = liked_genres(ratings, movies, user)
        sets.append(s)
    return {
        "recommender": "als", "dataset": "ml-32m", "als": params,
        "sampling": {"seed": C.DATA_SEED, "min_ratings": min_ratings,
                     "top_k_per_pool": C.STRATA_TOP_K, "popular_pct_min": C.POPULAR_PCT,
                     "tail_pct_max": C.LONG_TAIL_PCT},
        "n_films": len(movies), "n_users": len(users), "n_ratings": len(ratings),
        "calibration": D.calibration_gap(users),
        "sets": sets,
    }


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    download()
    out = prepare(RAW_DIR / "ml-32m")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"Saved {OUT_PATH}: {len(out['sets'])} lists, {out['n_films']:,} films")


if __name__ == "__main__":
    main()
