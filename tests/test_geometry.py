from itertools import combinations

import numpy as np
import pytest
from scipy.optimize import linprog

from chfs2.geometry import delta_ch, hull_vectors


def test_intervals_and_shared_endpoint():
    x = np.array([[0], [1], [2], [2], [3], [4]])
    y = ["a"] * 3 + ["b"] * 3
    assert delta_ch(x, y) == pytest.approx(4 / 6)
    np.testing.assert_array_equal(hull_vectors(x, y)[2:4], np.ones((2, 2)))


def test_affine_span_and_singletons():
    # (1, 0.5) projects inside the segment but is not on the same line.
    x = [[0, 0], [2, 2], [2, 2], [1, 1], [1, 0.5], [1, 0.5]]
    y = [1, 1, 1, 2, 3, 3]
    hv = hull_vectors(x, y)
    np.testing.assert_array_equal(hv[3], [True, True, False])
    np.testing.assert_array_equal(hv[4], [False, False, True])
    assert delta_ch(x, y) == pytest.approx(5 / 6)


def test_missing_rows_count_against_score():
    x = [[np.nan], [2], [3], [np.nan]]
    y = [1, 1, 2, 3]
    assert delta_ch(x, y) == 0.5
    assert not hull_vectors(x, y)[[0, 3]].any()
    assert delta_ch(np.full((4, 2), np.nan), y) == 0


@pytest.mark.parametrize("backend", ["auto", "halfspace", "lp"])
def test_closed_triangle_and_multiple_hulls(backend):
    x = [[0, 0], [0, 2], [2, 0], [0, 0], [1, 1], [0.4, 0.5], [0, 0], [1, 1.1]]
    y = [1, 1, 1, 2, 2, 2, 3, 3]
    hv = hull_vectors(x, y, backend=backend)
    assert hv[0].all()
    np.testing.assert_array_equal(hv[:, 0], [1, 1, 1, 1, 1, 1, 1, 0])
    assert delta_ch(x, y, backend=backend) == (hv.sum(axis=1) == 1).mean()


@pytest.mark.parametrize("d", [2, 3, 4, 6])
def test_independent_barycentric_reference(d):
    x = np.random.default_rng(d).integers(-2, 3, (24, d))
    y = np.repeat(np.arange(3), 8)
    hv = hull_vectors(x, y)
    for i, q in enumerate(x):
        for j in range(3):
            points = x[y == j]
            sol = linprog(
                np.zeros(8),
                A_eq=np.vstack((points.T, np.ones(8))),
                b_eq=np.r_[q, 1],
                method="highs",
            )
            assert hv[i, j] == sol.success
    assert delta_ch(x, y) == (hv.sum(axis=1) == 1).mean()


def test_monotonicity_scaling_and_dependent_features():
    x = np.random.default_rng(0).normal(size=(45, 4))
    y = np.arange(45) % 3
    score = {s: delta_ch(x[:, s], y) for n in range(1, 5) for s in combinations(range(4), n)}
    for s in score:
        for sub in combinations(s, len(s) - 1):
            if sub:
                assert score[sub] <= score[s]
    assert delta_ch(x * [1e-120, -2, 1e80, 3], y) == delta_ch(x, y)
    assert delta_ch(np.c_[x, x[:, 0], np.ones(45)], y) == delta_ch(x, y)
    assert delta_ch(np.ones_like(x), y) == 0


@pytest.mark.parametrize(
    "x,y", [([[1], [np.inf]], [0, 1]), ([[1], [2]], [1, 1]), ([[1], [2]], [0])]
)
def test_invalid_data(x, y):
    with pytest.raises(ValueError):
        delta_ch(x, y)
