"""Fit one implicit-feedback ALS model for the whole MovieLens 1M pilot."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from pilot import config as C


def positive_matrix(ratings: pd.DataFrame) -> tuple[csr_matrix, pd.Index, pd.Index]:
    """Return users × movies, with explicit maps back to MovieLens IDs.

    Ratings below four give no positive signal. The candidate filter still
    excludes *all* rated films. A user or film without likes has no factors.
    """
    likes = ratings.loc[ratings.rating >= C.HISTORY_MIN_RATING, ["user_id", "movie_id"]]
    if likes.empty:
        raise ValueError("ALS needs at least one positive rating")
    u, users = pd.factorize(likes.user_id, sort=True)
    i, movies = pd.factorize(likes.movie_id, sort=True)
    matrix = csr_matrix((np.ones(len(likes), dtype=np.float32), (u, i)),
                        shape=(len(users), len(movies)))
    # CSR merges repeated pairs. Give each pair the same weight once.
    matrix.data.fill(C.ALS_CONFIDENCE)
    return matrix, users, movies


def fit_scores(ratings: pd.DataFrame, seed_users: list[int]) -> tuple[dict[int, pd.Series], dict]:
    """Score only the requested users after fitting on all positive interactions."""
    import implicit
    from implicit.cpu.als import AlternatingLeastSquares

    matrix, users, movies = positive_matrix(ratings)
    rows = users.get_indexer(seed_users)
    if (rows < 0).any():
        missing = [u for u, row in zip(seed_users, rows) if row < 0]
        raise ValueError(f"No positive training ratings for seed users {missing}")
    params = {
        "factors": C.ALS_FACTORS, "iterations": C.ALS_ITERATIONS,
        "regularization": C.ALS_REGULARIZATION, "random_state": C.ALS_SEED,
        "alpha": 1.0, "num_threads": 1, "use_cg": True,
    }
    # Fixed CPU and BLAS thread counts keep these small solves reproducible.
    with threadpool_limits(limits=1, user_api="blas"):
        model = AlternatingLeastSquares(**params)
        model.fit(matrix, show_progress=False)
        scores = model.user_factors[rows] @ model.item_factors.T
    if not np.isfinite(scores).all():
        raise FloatingPointError("ALS generated non-finite scores")
    by_user = {u: pd.Series(row, index=movies, name="als_score")
               for u, row in zip(seed_users, scores)}
    metadata = {
        "solver": "implicit.cpu.als.AlternatingLeastSquares", "version": implicit.__version__,
        **params, "positive_rating_min": C.HISTORY_MIN_RATING,
        "confidence": C.ALS_CONFIDENCE, "positive_pairs": matrix.nnz,
        "users_with_likes": len(users), "movies_with_likes": len(movies),
    }
    return by_user, metadata
