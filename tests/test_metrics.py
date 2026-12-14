import random

import pytest

from pilot.metrics import jaccard, rbo

A = list(range(10))


def test_jaccard_known_values():
    assert jaccard(A, A) == 1.0
    assert jaccard(A, list(range(10, 20))) == 0.0
    assert jaccard(A, list(range(5, 15))) == pytest.approx(5 / 15)  # 5 shared of 15 distinct
    assert jaccard(A, A[::-1]) == 1.0  # order does not matter


def test_rbo_bounds():
    assert rbo(A, A) == pytest.approx(1.0)
    assert rbo(A, list(range(10, 20))) == pytest.approx(0.0)


def test_rbo_cares_about_order_and_weights_the_top():
    reversed_a = A[::-1]
    assert rbo(A, reversed_a) < 1.0  # same items, different order
    # Swapping the top two items costs more than swapping the bottom two.
    swap_top = [1, 0] + A[2:]
    swap_bottom = A[:8] + [9, 8]
    assert rbo(A, swap_top) < rbo(A, swap_bottom)


def test_rbo_symmetric():
    rng = random.Random(0)
    for _ in range(50):
        a, b = rng.sample(range(20), 10), rng.sample(range(20), 10)
        assert rbo(a, b) == pytest.approx(rbo(b, a))


def test_rbo_matches_reference_package():
    rbo_pkg = pytest.importorskip("rbo")
    rng = random.Random(1)
    for _ in range(50):
        a, b = rng.sample(range(20), 10), rng.sample(range(20), 10)
        expected = rbo_pkg.RankingSimilarity(a, b).rbo_ext(p=0.9)
        assert rbo(a, b, p=0.9) == pytest.approx(expected)
