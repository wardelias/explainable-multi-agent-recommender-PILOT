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
  5. Content score of a film for a user = cosine similarity between the film and
     the mean of the user's history embeddings. The board uses ALS here; the pilot
     uses this simpler score for the same two jobs: choosing candidates and
     breaking Borda ties.
  6. 20 candidates per seed user: 10 popular (percentile >= 90) + 10 long-tail
     (percentile <= 50, >= 20 ratings), none of which the user has rated. Inside
     each pool, the top-150 films by content score are cut into 10 strata and one
     film is drawn per stratum, so the list mixes close and distant films (needed
     for the novelty and breadth attributes to have something to act on).
"""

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
    np.savez(path, movie_id=movies.index.to_numpy(), emb=emb)
    return emb


def recent_liked(ratings: pd.DataFrame, user_id: int, n: int) -> list[int]:
    liked = ratings[(ratings.user_id == user_id) & (ratings.rating >= C.HISTORY_MIN_RATING)]
    return liked.sort_values("timestamp").tail(n)["movie_id"].tolist()  # oldest -> newest


def pick_seed_users(ratings, movies, users, n_users, seed) -> list[int]:
    eligible = users[
        users["quartile"].isin(["Q2", "Q3"])
        & users["n_ratings"].between(C.SEED_USER_MIN_RATINGS, C.SEED_USER_MAX_RATINGS)
    ].index.to_numpy()
    rng = np.random.default_rng(seed)
    chosen = []
    for user_id in rng.permutation(eligible):
        history = recent_liked(ratings, int(user_id), C.HISTORY_LEN)
        pct = movies.loc[history, "pop_pct"]
        # "mixed popularity": at least one popular and at least two less popular films
        if len(history) == C.HISTORY_LEN and (pct >= C.POPULAR_PCT).sum() >= 1 and (pct < 75).sum() >= 2:
            chosen.append(int(user_id))
        if len(chosen) == n_users:
            return chosen
    raise RuntimeError("not enough eligible seed users")


def content_scores(movies, emb, history_ids) -> pd.Series:
    pos = movies.index.get_indexer(history_ids)
    centroid = emb[pos].mean(axis=0)
    centroid /= np.linalg.norm(centroid)
    return pd.Series(emb @ centroid, index=movies.index, name="content_score")


def stratified_pick(pool: pd.DataFrame, n: int, top_k: int, rng) -> pd.DataFrame:
    ranked = pool.sort_values("content_score", ascending=False).head(top_k)
    strata = np.array_split(np.arange(len(ranked)), n)
    picks = [ranked.index[rng.choice(s)] for s in strata]
    return pool.loc[picks]


def build_candidate_set(ratings, movies, emb, user_id, seed) -> dict:
    history = recent_liked(ratings, user_id, C.HISTORY_LEN)
    seen = set(ratings.loc[ratings.user_id == user_id, "movie_id"])
    scored = movies.assign(content_score=content_scores(movies, emb, history))
    pool = scored[(scored["n_ratings"] >= C.MIN_RATINGS) & ~scored.index.isin(seen)]
    rng = np.random.default_rng(seed)
    popular = stratified_pick(pool[pool.pop_pct >= C.POPULAR_PCT], C.N_POPULAR, C.STRATA_TOP_K, rng)
    tail = stratified_pick(pool[pool.pop_pct <= C.LONG_TAIL_PCT], C.N_LONG_TAIL, C.STRATA_TOP_K, rng)
    cands = pd.concat([popular.assign(group="popular"), tail.assign(group="long_tail")])
    cands = cands.sort_values("content_score", ascending=False)  # = the recommender's ranking

    def film(mid, row, **extra):
        return {
            "movie_id": int(mid), "title": row.title, "genres": list(row.genres),
            "n_ratings": int(row.n_ratings), "pop_pct": round(float(row.pop_pct), 2), **extra,
        }

    return {
        "user_id": user_id,
        "history": [film(m, scored.loc[m]) for m in history],
        "candidates": [
            film(m, row, group=row.group, content_score=round(float(row.content_score), 4))
            for m, row in cands.iterrows()
        ],
    }


def prepare(n_sets: int = C.N_CANDIDATE_SETS, seed: int = C.DATA_SEED) -> dict:
    """Run the whole data prep; returns a JSON-able dict (also used by the analysis)."""
    ratings = load_ratings()
    movies = load_movies(ratings)
    users = user_profiles(ratings, movies)
    emb = film_embeddings(movies)
    seed_users = pick_seed_users(ratings, movies, users, n_sets, seed)
    sets = [build_candidate_set(ratings, movies, emb, u, seed + i) for i, u in enumerate(seed_users)]
    for s in sets:
        s["quartile"] = str(users.loc[s["user_id"], "quartile"])
        s["mainstreaminess"] = round(float(users.loc[s["user_id"], "mainstreaminess"]), 2)
    return {
        "n_films": len(movies),
        "n_users": len(users),
        "n_ratings": len(ratings),
        "popular_min_ratings": int(movies.loc[movies.pop_pct >= C.POPULAR_PCT, "n_ratings"].min()),
        "long_tail_max_ratings": int(movies.loc[movies.pop_pct <= C.LONG_TAIL_PCT, "n_ratings"].max()),
        "calibration": calibration_gap(users),
        "sets": sets,
    }


def film_vectors(movie_ids) -> dict[int, np.ndarray]:
    """Embeddings for given films (analysis: distance from history)."""
    ratings = load_ratings()
    movies = load_movies(ratings)
    emb = film_embeddings(movies)
    pos = movies.index.get_indexer(list(movie_ids))
    return {int(m): emb[p] for m, p in zip(movie_ids, pos)}


if __name__ == "__main__":
    out = prepare()
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    (C.OUT_DIR / "candidate_sets.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != "sets"}, indent=1))
    for s in out["sets"]:
        print(f"\nuser {s['user_id']} ({s['quartile']}), history:")
        for h in s["history"]:
            print(f"   {h['title']:<50} pct {h['pop_pct']:5.1f}")
        for c in s["candidates"]:
            print(f"   {c['group']:<9} {c['title'][:48]:<48} pct {c['pop_pct']:5.1f}  score {c['content_score']:.3f}  {', '.join(c['genres'])}")
