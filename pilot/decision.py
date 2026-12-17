"""Decision rule (board frame 1): Borda count in code, ties broken by the
recommender score (ALS or history cosine), then ascending MovieLens ID.

Every agent gives its top-10 independently. A film at rank r gets 11 - r points
(rank 1 -> 10 points, rank 10 -> 1 point, not listed -> 0). The joint top-10 is
the 10 films with the most points. No LLM is involved in this step, so the
decision is fully transparent and can be recomputed for any subset of agents,
which is what the Shapley values below need.
"""

from itertools import combinations
from math import factorial

TOP_K = 10


def borda(lists: dict[str, list], tie_score: dict, k: int = TOP_K) -> list[dict]:
    """All films that any agent listed, sorted by Borda points (then recommender score)."""
    points: dict = {}
    voters: dict = {}
    for agent, ranking in lists.items():
        for r, item in enumerate(ranking[:k], start=1):
            points[item] = points.get(item, 0) + (k + 1 - r)
            voters.setdefault(item, {})[agent] = r
    order = sorted(points, key=lambda m: (-points[m], -tie_score.get(m, 0.0), m))
    return [{"movie_id": m, "points": points[m], "ranks": voters[m]} for m in order]


def joint_top(lists: dict[str, list], tie_score: dict, k: int = TOP_K) -> list:
    return [row["movie_id"] for row in borda(lists, tie_score, k)[:k]]


def shapley(players: list, value) -> dict:
    """Exact Shapley values; `value` maps a frozenset of players to a number."""
    n = len(players)
    cache: dict = {}

    def v(s):
        if s not in cache:
            cache[s] = value(s)
        return cache[s]

    result = {}
    for p in players:
        others = [q for q in players if q != p]
        total = 0.0
        for size in range(n):
            weight = factorial(size) * factorial(n - size - 1) / factorial(n)
            for subset in combinations(others, size):
                s = frozenset(subset)
                total += weight * (v(s | {p}) - v(s))
        result[p] = total
    return result


def agent_shapley(lists: dict[str, list], tie_score: dict, k: int = TOP_K) -> dict:
    """How much of the joint top-10 each agent is responsible for.

    v(S) = |BordaTop10(agents in S) ∩ JointTop10(all agents)| / 10, v(∅) = 0.
    With 4 agents this needs 2^4 = 16 Borda runs; the values add up to v(all) = 1.
    """
    joint = set(joint_top(lists, tie_score, k))

    def value(s):
        if not s:
            return 0.0
        return len(set(joint_top({a: lists[a] for a in s}, tie_score, k)) & joint) / k

    return shapley(list(lists), value)


def leave_one_out(lists: dict[str, list], tie_score: dict, k: int = TOP_K) -> dict:
    """Counterfactual per agent: what enters / leaves the joint top-10 without it."""
    joint = joint_top(lists, tie_score, k)
    out = {}
    for agent in lists:
        rest = {a: l for a, l in lists.items() if a != agent}
        without = joint_top(rest, tie_score, k)
        out[agent] = {
            "removed": [m for m in joint if m not in without],
            "added": [m for m in without if m not in joint],
        }
    return out
