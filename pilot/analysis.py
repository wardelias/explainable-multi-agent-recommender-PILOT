"""Analysis of the board-aligned pilot (board frame 2: metrics, statistics, H1-H5).

Usage:  python -m pilot.analysis      (reads results/pilot/*.jsonl, writes summary.md + analysis.json)

Order of the analysis follows the board: manipulation checks first, then the
noise floor, then the hypotheses. It works on partial data too (e.g. while the
grid is still running): every number uses the cells that exist.

Pair types (the vocabulary used everywhere below):
  * noise floor     - same persona, same candidate set and wording, other order
  * same-order pair - two personas that differ in one sentence, same set/order/wording
  * diff-order pair - the same two personas, but at two different orders
"""

import argparse
import itertools
import json
from collections import Counter

import numpy as np
import pandas as pd

from pilot import config as C
from pilot.experiment import fingerprint, load_sets
from pilot.explain import condition_with_flips, explain_cell
from pilot.matched import matched_test, pair_distances
from pilot.metrics import jaccard, list_metrics, pair_metrics, rbo
from pilot.personas import differing_slots
from pilot.tracking import RunStore

RNG_SEED = 2024
N_PERM = 200_000
N_BOOT = 5_000
TOST_MARGIN = 0.10
CLAIM_THRESHOLD = 0.10  # an explanation "claims" a sentence mattered if its Shapley part of 1-RBO >= 0.10
# TOST_MARGIN: the placebo counts as "at the noise floor" if between-minus-within 1-RBO is within +-0.10
SLOT_METRIC = {  # manipulation check: which list metric each sentence should move, and which way
    "niche": ("mean_pop_pct", "down"),
    "narrow": ("genre_spread", "down"),
    "novelty": ("dist_from_history", "up"),
    "colour": (None, None),
}


# ------------------------------------------------------------------ loading
def load(recommender: str = "content", protocol: str = "original"):
    sets = load_sets(recommender)
    films = {i: {c["movie_id"]: c for c in s["candidates"]} for i, s in enumerate(sets["sets"])}
    runs = RunStore(C.results_dir(recommender, protocol) / "runs.jsonl", sets, protocol).records()
    lists = {}  # (set, order, wording) -> {condition: ranking}
    for r in runs:
        if r["valid"]:
            lists.setdefault((r["set_idx"], r["order_idx"], r["wording"]), {})[r["condition"]] = r["ranking"]
    return sets, films, runs, lists


def cells_with(lists, *conds):
    return sorted(k for k, v in lists.items() if all(c in v for c in conds))


def blocks(lists):
    return sorted({(s, w) for s, _, w in lists})


# ------------------------------------------------------------------ pair tables
PAIR_COLS = ["set", "order", "wording", "jaccard", "rbo", "disagreement", "pop_shift"]


def pairs_df(rows=()) -> pd.DataFrame:
    """Pair table that keeps its columns even when there are no pairs yet."""
    return pd.DataFrame(list(rows), columns=PAIR_COLS)


def noise_floor(lists, films, cond):
    rows = []
    for s, w in blocks(lists):
        orders = sorted(o for (s2, o, w2), v in lists.items() if (s2, w2) == (s, w) and cond in v)
        for i, j in itertools.combinations(orders, 2):
            rows.append({"set": s, "wording": w, **pair_metrics(lists[(s, i, w)][cond], lists[(s, j, w)][cond], films[s])})
    return pairs_df(rows)


def same_order_pairs(lists, films, a, b):
    rows = []
    for s, o, w in cells_with(lists, a, b):
        rows.append({"set": s, "order": o, "wording": w,
                     **pair_metrics(lists[(s, o, w)][a], lists[(s, o, w)][b], films[s])})
    return pairs_df(rows)


def diff_order_pairs(lists, films, a, b):
    rows = []
    for s, w in blocks(lists):
        la = {o: v[a] for (s2, o, w2), v in lists.items() if (s2, w2) == (s, w) and a in v}
        lb = {o: v[b] for (s2, o, w2), v in lists.items() if (s2, w2) == (s, w) and b in v}
        for i, j in itertools.product(la, lb):
