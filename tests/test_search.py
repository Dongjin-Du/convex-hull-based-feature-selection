from itertools import combinations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from chfs2 import CHFSSelector, classifier, delta_ch, rank_subsets, subset_count
from chfs2.baselines import (
    FilterSettings,
    mmd_squared,
    relief_weights,
    sample_classes,
    sinkhorn_cost,
)
from chfs2.validation import stratified_splits


@pytest.fixture
def xy():
    rng = np.random.default_rng(233)
    x = rng.normal(size=(36, 5))
    y = np.repeat(["low", "medium", "high"], 12)
    x[:, 2] += np.repeat([-2, 0, 2], 12)
    return x, y


def test_enumeration_and_parallel_top_m(xy):
    x, y = xy
    all_candidates = rank_subsets(x, y, 2, sizes="up_to")
    assert len(all_candidates) == subset_count(5, 2, "up_to") == 15
    assert all(c.score == delta_ch(x[:, c.features], y) for c in all_candidates)
    assert all_candidates[:3] == rank_subsets(x, y, 2, sizes="up_to", top_m=3, n_jobs=2)
    assert all_candidates[0] == rank_subsets(x, y, 2)[0]


def test_ties_and_budget(xy):
    x, y = xy
    ranked = rank_subsets(np.ones_like(x), y, 3, sizes="up_to")
    assert [r.features for r in ranked[:10]] == list(combinations(range(5), 3))
    assert subset_count(40, 4) == 91390
    for kwargs in [
        dict(k=2, top_m=11),
        dict(k=0),
        dict(k=6),
        dict(k=1, sizes="all"),
        dict(k=1, n_jobs=0),
        dict(k=1, method="unknown"),
    ]:
        with pytest.raises(ValueError):
            rank_subsets(x, y, **kwargs)


def test_selector_matches_manual_inner_cv(xy):
    x, y = xy
    estimator = classifier("knn")
    selector = CHFSSelector(k=2, top_m=4, cv=3, estimator=estimator)
    with pytest.raises(NotFittedError):
        selector.transform(x)
    selected = selector.fit_transform(x, y)
    scores = []
    for c in rank_subsets(x, y, 2)[:4]:
        cv = StratifiedKFold(3, shuffle=True, random_state=42)
        scores.append(cross_val_score(estimator, x[:, c.features], y, cv=cv, scoring="accuracy"))
    np.testing.assert_allclose(scores, [v.scores for v in selector.validation_])
    winner = selector.ranking_[np.argmax(np.mean(scores, axis=1))]
    np.testing.assert_array_equal(selected, x[:, winner.features])
    assert selector.get_feature_names_out().tolist() == [f"x{i}" for i in winner.features]
    assert not hasattr(estimator[-1], "classes_")
    assert not hasattr(clone(selector), "support_")
    assert len(selector.set_params(top_m=0).fit(x, y).validation_) == 0
    assert make_pipeline(selector, estimator).fit(x, y).predict(x).shape == y.shape


def test_grouped_splits(xy):
    x, y = xy
    groups = np.arange(len(y)) // 2
    for part in stratified_splits(y, 3, 42, groups):
        assert not set(groups[part.train]) & set(groups[part.test])
    CHFSSelector(2, top_m=2, cv=3).fit(x, y, groups=groups)
    with pytest.raises(ValueError, match="groups"):
        stratified_splits(y, 3, 42, y)
    with pytest.raises(ValueError, match="samples per class"):
        stratified_splits(y, 13, 42)


def test_closed_form_distances():
    a = np.zeros((3, 2))
    b = np.tile([3.0, 4.0], (3, 1))
    mmd, sigma = mmd_squared(a, b)
    assert sigma == 5
    assert mmd == pytest.approx(2 * (1 - np.exp(-0.5)))
    cost, eps = sinkhorn_cost(a, b, FilterSettings())
    assert eps == 0.25
    assert cost == pytest.approx(5)
    assert sinkhorn_cost(a, a, FilterSettings()) == (0.0, 0.0)
    assert mmd_squared(a, a) == (0.0, 0.0)
    assert mmd_squared(np.eye(2), np.eye(2))[0] < 0
    with pytest.raises(ValueError, match="at least two"):
        mmd_squared(a[:1], b)


def test_pairwise_average_and_training_subsample(xy):
    x, y = xy
    rows = sample_classes(y, 5, 11)
    assert all(len(i) == 5 for i in rows)
    ranking = rank_subsets(x, y, 2, method="mmd", seed=11, settings=FilterSettings(sample_cap=5))
    for c in ranking:
        pairwise = [
            mmd_squared(x[i][:, c.features], x[j][:, c.features]) for i, j in combinations(rows, 2)
        ]
        assert c.score == pytest.approx(np.mean([m for m, _ in pairwise]))
        assert c.parameters == tuple(s for _, s in pairwise)


def test_relief_identifies_signal_and_excludes_self():
    x = np.c_[np.repeat([0, 1, 2], 4), np.ones(12)]
    y = x[:, 0].astype(int)
    weights, k = relief_weights(x, y, 100)
    assert k == 2
    np.testing.assert_allclose(weights, [2 / 3, 0])
    assert rank_subsets(x, y, 1, method="relieff")[0].features == (0,)
    weights, _ = relief_weights(np.array([[0], [1], [0], [1]], float), np.array([0, 0, 1, 1]), 1)
    assert weights[0] == -1


def test_missingness_is_subset_specific(xy):
    x, y = xy
    x[:5, 0] = np.nan
    x[7:10, 1] = np.nan
    for item in rank_subsets(x, y, 2):
        assert item.score == delta_ch(x[:, item.features], y)


def test_slow_sinkhorn_matches_reference_cost():
    # Symmetric two-point problem: probabilities proportional to exp(-C/epsilon).
    a = np.array([[0.0], [2.0]])
    settings = FilterSettings(sinkhorn_factor=1.0)
    value, epsilon = sinkhorn_cost(a, a, settings)
    assert value == pytest.approx(2 / (1 + np.exp(2 / epsilon)))
    # Previously slow to converge with unaccelerated Sinkhorn updates.
    from chfs2.data import synthetic

    data = synthetic("moons", per_class=12, noise_features=1)
    x = data.X[:, 1:2]
    a, b = x[data.y == 0], x[data.y == 1]
    cost, _ = sinkhorn_cost(a, b, FilterSettings())
    reverse, _ = sinkhorn_cost(b, a, FilterSettings())
    assert cost == pytest.approx(reverse, abs=1e-6)
    with pytest.raises(ArithmeticError, match="converge"):
        sinkhorn_cost(a, b, FilterSettings(sinkhorn_steps=1, sinkhorn_tol=1e-13))
