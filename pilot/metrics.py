"""How similar are two top-10 lists?

Jaccard@10   ignores order: shared items / all distinct items.
             Two lists sharing 5 of 10 items -> 5 / 15 = 0.33.
RBO (p=0.9)  Rank-Biased Overlap (Webber et al. 2010). Looks at the overlap at
             depth 1, 2, ..., 10 and weights the top of the list more. With
             p = 0.9 the first 10 ranks carry ~86% of the total weight.
Both are 1.0 for identical lists and 0.0 for lists with nothing in common.
"""


def jaccard(a: list, b: list) -> float:
    set_a, set_b = set(a), set(b)
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


def rbo(a: list, b: list, p: float = 0.9) -> float:
    """Extrapolated RBO for two rankings of the same length k (Webber et al. 2010, eq. 32).

    RBO_ext = (X_k / k) * p^k  +  (1 - p) / p * sum_{d=1..k} (X_d / d) * p^d
    where X_d = number of items the two lists share in their top d.
    """
    if len(a) != len(b):
        raise ValueError("this RBO version expects two lists of the same length")
    k = len(a)
    if k == 0:
        return 1.0
    seen_a, seen_b = set(), set()
    overlap = 0
    weighted_sum = 0.0
    for depth, (item_a, item_b) in enumerate(zip(a, b), start=1):
        # update overlap X_d incrementally
        if item_a == item_b:
            overlap += 1
        else:
            overlap += (item_a in seen_b) + (item_b in seen_a)
        seen_a.add(item_a)
        seen_b.add(item_b)
        weighted_sum += (overlap / depth) * p**depth
    return (overlap / k) * p**k + (1 - p) / p * weighted_sum


# ------------------------------------------------------------------ per list
# Board, frame "Experiment" -> metrics per list: mean popularity, genre spread,
# distance from history.  `films` maps movie_id -> candidate dict from data prep.


def mean_pop_pct(ranking: list, films: dict) -> float:
    """Mean popularity percentile of the films in the list (100 = most rated film)."""
    return sum(films[m]["pop_pct"] for m in ranking) / len(ranking)


def n_popular(ranking: list, films: dict) -> int:
    return sum(films[m]["group"] == "popular" for m in ranking)


def genre_spread(ranking: list, films: dict) -> int:
    """Number of distinct MovieLens genres in the list (lower = narrower)."""
    return len({g for m in ranking for g in films[m]["genres"]})


def dist_from_history(ranking: list, films: dict) -> float:
    """1 - mean cosine similarity between each film and the user's history centroid."""
    return 1 - sum(films[m]["content_score"] for m in ranking) / len(ranking)


def list_metrics(ranking: list, films: dict) -> dict:
    return {
        "mean_pop_pct": mean_pop_pct(ranking, films),
        "n_popular": n_popular(ranking, films),
        "genre_spread": genre_spread(ranking, films),
        "dist_from_history": dist_from_history(ranking, films),
    }


# ------------------------------------------------------------------ per pair
# Board -> metrics per pair: 1 - RBO, Jaccard@10, popularity shift.


def pair_metrics(a: list, b: list, films: dict) -> dict:
    r = rbo(a, b)
    return {
        "jaccard": jaccard(a, b),
        "rbo": r,
        "disagreement": 1 - r,
        "pop_shift": mean_pop_pct(b, films) - mean_pop_pct(a, films),
    }
