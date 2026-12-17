"""Compare optimized swaps against direct reranking and the frozen V1 grid."""

import itertools
import math

import numpy as np
import pytest

from pilot import analysis as A
from pilot.matched import matched_test
from pilot.metrics import rbo


def rng():
    return np.random.default_rng(63)


def grid(n_sets=1, orders=4, wordings=("A",)):
    return {(s, i, w): {"a": list(range(i, i + 10)), "b": list(range(10 - i, 20 - i))}
            for s in range(n_sets) for i in range(orders) for w in wordings}


def brute(lists):
    """Explicit swaps, independent of the sign-product implementation."""
    values = []
    for choice in itertools.product((0, 1), repeat=len(lists)):
        orders = [([v["a"], v["b"]][::(-1 if swap else 1)]) for swap, v in zip(choice, lists.values())]
        between, within = [], []
        for left, right in itertools.combinations(orders, 2):
            for i, j in itertools.product(range(2), repeat=2):
                (within if i == j else between).append(1 - rbo(left[i], right[j]))
        values.append(np.mean(between) - np.mean(within))
    return values[0], sum(x >= values[0] - 1e-12 for x in values) / len(values)


@pytest.mark.parametrize("orders", [2, 3, 4])
def test_two_value_api_agrees_with_brute_force(orders):
    lists = grid(orders=orders)
    effect, p = A.label_permutation_test(lists, "a", "b", rng())
    assert (effect, p) == pytest.approx(brute(lists))


def test_exact_v1_both_wording_assumptions():
    _, _, runs, lists = A.load()
    assert len(runs) == 160
    _, report = A.analyse()
    tests = report["h1"]["matched_tests"]
    # Numerators in the full 65,536 and 256 assignment spaces.
    targets = {
        "niche":     (16,   4, 4 / 4096,   0.0625),
        "novelty":   (96,   4, 18 / 4096,  0.0625),
        "narrow":    (7568, 28, 473 / 4096, 0.15625),
        "colour":    (1792, 20, 224 / 4096, 0.15625),
    }
    for a, b, name in A.C.FLIP_PAIRS:
        h, j, adj, joint_adj = targets[name]
        main, joint = tests[name]["separate"], tests[name]["joint"]
        assert main["mode"] == joint["mode"] == "exact"
        assert (main["hits"], main["draws"], main["p"], main["holm"]) == (h, 65536, h/65536, adj)
        assert (joint["hits"], joint["draws"], joint["p"], joint["holm"]) == (j, 256, j/256, joint_adj)
        assert main["effect"] == pytest.approx(A.order_pair_contrasts(lists, a, b).mean())
        assert main["effect"] == pytest.approx(joint["effect"])
    novelty = next(row for row in report["h1"]["rows"] if row["attribute"] == "novelty")
    assert novelty["p vs placebo (Holm)"] == pytest.approx(0.21920776)
    assert report["position"]["top1_from_first_half"] == 1
    assert report["position"]["c07_top1_rate"] == 38 / 160
    assert report["position"]["max_slot_top1_id"] == "C03"


def test_incomplete_and_wholly_absent_orders_and_set_are_counted():
    lists = grid()
    del lists[0, 2, "A"]["b"]
    del lists[0, 3, "A"]
    result = matched_test(lists, "a", "b", rng(), n_sets=2, wordings=("A",))
    assert result["blocks"] == result["skipped_blocks"] == 1
    assert result["incomplete_orders"] == result["excluded_orders"] == 6
    assert (result["effect"], result["p"]) == pytest.approx(brute(grid(orders=2)))
    assert result["draws"] == 4
    del lists[0, 1, "A"]["a"]
    result = matched_test(lists, "a", "b", rng(), n_sets=1, wordings=("A",))
    assert result["mode"] == "unavailable"
    assert result["incomplete_orders"] == 3 and result["stranded_orders"] == 1
    assert result["excluded_orders"] == 4 and result["draws"] == 0
    assert math.isnan(result["p"]) and math.isnan(result["effect"])


def test_joint_requires_complete_intersection_and_equal_block_weight():
    lists = grid(wordings=("A", "B"))
    del lists[0, 2, "A"]["b"]
    del lists[0, 3, "B"]["a"]
    main = matched_test(lists, "a", "b", rng())
    joint = matched_test(lists, "a", "b", rng(), joint=True)
    assert main["draws"] == 2**6 and main["excluded_orders"] == 2
    assert joint["draws"] == 4 and joint["excluded_orders"] == 2
    assert joint["effect"] == pytest.approx(brute(grid(orders=2))[0])
    del lists[0, 3, "A"]
    main = matched_test(lists, "a", "b", rng())
    assert main["effect"] == pytest.approx(main["between"] - main["within"])
    assert main["effect"] == pytest.approx((brute(grid(orders=2))[0] + brute(grid(orders=3))[0])/2)


@pytest.mark.parametrize("n, orders, joint, space", [
    (10, 4, False, 16**20), (10, 4, True, 2**40), (2, 20, False, 2**80)
])
def test_large_grids_use_bounded_monte_carlo(n, orders, joint, space):
    lists = grid(n, orders, ("A", "B"))
    kw = dict(n_perm=127, n_sets=n, n_orders=orders, joint=joint)
    result = matched_test(lists, "a", "b", rng(), **kw)
    assert result["assignments"] == space
    assert result["mode"] == "monte_carlo"
    assert result["draws"] == 127
    assert result["p"] == (1 + result["hits"]) / 128
    assert result == matched_test(lists, "a", "b", rng(), **kw)


def test_missing_estimate_keeps_planned_holm_family():
    result = A.holm({"a": 0.02, "b": math.nan, "c": 0.5, "d": 0.8})
    assert math.isnan(result["b"]) and result["a"] == pytest.approx(0.08)
