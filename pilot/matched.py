"""Conditional swaps for two personas, with the same orders in both distance terms.

For orders i and j, swapping one order exchanges the between and within
distances. Swapping both leaves the difference unchanged. Consequently
delta(i,j) under a swap pattern is delta(i,j) * sign[i] * sign[j].
This avoids enumerating per-block permutations before choosing a method.
"""

import math
from dataclasses import dataclass

import numpy as np

from pilot import config as C
from pilot.metrics import rbo


@dataclass
class _Block:
    n: int
    i: np.ndarray
    j: np.ndarray
    between: np.ndarray
    within: np.ndarray


def pair_distances(left, right, a, b):
    """Average both directions. Each order must contain both personas."""
    between = (2 - rbo(left[a], right[b]) - rbo(left[b], right[a])) / 2
    within = (2 - rbo(left[a], right[a]) - rbo(left[b], right[b])) / 2
    return between, within


def _plan(lists, a, b, joint, n_sets, n_orders, wordings):
    sets = sorted({s for s, _, _ in lists}) if n_sets is None else range(n_sets)
    groups = [wordings] if joint else [(w,) for w in wordings]
    blocks = []
    missing = skipped = stranded = 0
    for s in sets:
        for group in groups:
            orders = []
            for o in range(n_orders):
                if all(a in lists.get((s, o, w), {}) and b in lists.get((s, o, w), {}) for w in group):
                    orders.append(o)
                else:
                    missing += 1
            if len(orders) < 2:
                skipped += 1
                stranded += len(orders)
                continue
            i, j = np.triu_indices(len(orders), 1)
            distances = [
                [pair_distances(lists[s, orders[x], w], lists[s, orders[y], w], a, b)
                 for x, y in zip(i, j)]
                for w in group
            ]
            between, within = np.mean(distances, axis=0).T
            blocks.append(_Block(len(orders), i, j, between, within))
    return blocks, {
        "blocks": len(blocks), "skipped_blocks": skipped, "incomplete_orders": missing,
        "stranded_orders": stranded, "included_orders": sum(block.n for block in blocks),
        "excluded_orders": missing + stranded,
    }


def matched_test(lists, a, b, rng, n_perm=200_000, *, joint=False, n_sets=None,
                 n_orders=None, wordings=None):
    """One-sided conditional test, weighted equally over eligible blocks.

    Supply the planned grid to count wholly absent sets as well. Independent
    blocks are (set, wording), or just set when sharing a swap across wordings.
    Joint blocks use the intersection of complete orders across wordings.
    A set corresponds to one seed user in this design.
    """
    n_orders = C.N_ORDERS if n_orders is None else n_orders
    wordings = C.WORDINGS if wordings is None else tuple(wordings)
    if a == b or n_perm < 1 or not wordings or n_orders < 1:
        raise ValueError("Need distinct labels, positive budget, orders and wordings")
    if any(o < 0 or o >= n_orders or w not in wordings or s < 0 or
           (n_sets is not None and s >= n_sets) for s, o, w in lists):
        raise ValueError("Observation outside the planned grid")
    plan, counts = _plan(lists, a, b, joint, n_sets, n_orders, wordings)
    if not plan:
        return dict(counts, mode="unavailable", assignments=0, draws=0, hits=0,
                    between=math.nan, within=math.nan, effect=math.nan, p=math.nan)

    between = float(np.mean([x.between.mean() for x in plan]))
    within = float(np.mean([x.within.mean() for x in plan]))
    observed = between - within
    total = math.prod(1 << x.n for x in plan)
    exact = total <= n_perm
    draws = min(total, n_perm)
    hits = 0
    # Work in small batches even if a block has 20 orders or a grid has 80 bits.
    # Bit shifts are only used for the small exact case.
    for start in range(0, draws, 2048):
        batch = min(2048, draws - start)
        if exact:
            k = np.arange(start, start + batch, dtype=np.int64)[:, None]
        values = np.zeros(batch)
        for x in plan:
            if exact:
                bits = (k >> np.arange(x.n)) & 1
                k = k >> x.n
            else:
                bits = rng.integers(0, 2, size=(batch, x.n), dtype=np.int8)
            signs = 1 - 2 * bits
            contributions = (signs[:, x.i] * signs[:, x.j]) * (x.between - x.within)
            values += contributions.mean(axis=1)
        hits += int(np.count_nonzero(values / len(plan) >= observed - 1e-12))
    p = hits / draws if exact else (hits + 1) / (draws + 1)
    return dict(counts, mode="exact" if exact else "monte_carlo", assignments=total,
                draws=draws, hits=hits, between=between, within=within, effect=observed, p=p)
