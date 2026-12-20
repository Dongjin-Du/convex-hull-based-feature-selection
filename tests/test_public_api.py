"""Compatibility between the public package and the research workflow."""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.svm import SVC

import chfs2
from convex_feature_select import CHFSSelector, ConvexHullFeatureSelector, delta_ch, rank_subsets
from convex_feature_select.metric import _points_in_hull, hull_vectors


def test_old_and_new_rankings_agree():
    X, y = load_iris(return_X_y=True)
    ranking = rank_subsets(X, y, n_features_to_select=2)
    assert ranking == [(item.features, item.score) for item in chfs2.rank_subsets(X, y, 2)]
    assert all(delta_ch(X, y, cols) == score for cols, score in ranking)
    assert hull_vectors(X, y).dtype == np.int8
    assert CHFSSelector is chfs2.CHFSSelector
    assert tuple(CHFSSelector(k=2).fit(X, y).selected_features_) == ranking[0][0]


def test_legacy_cap_and_custom_scorer():
    X, y = load_iris(return_X_y=True)
    sel = ConvexHullFeatureSelector(2, top_m=2, estimator=SVC(), max_subsets=2, scoring="f1_macro")
    sel.fit(X, y)
    assert {cols for cols, _ in sel.ranking_} == {(0, 1), (0, 2)}
    assert np.isfinite(sel.cv_score_)
    assert isinstance(sel.selected_features_, tuple)


def test_legacy_projection_rejects_off_line_points():
    points = np.array([[0, 0], [1, 1], [2, 2]])
    queries = np.array([[1, 1], [1, 0.5]])
    np.testing.assert_array_equal(_points_in_hull(queries, points), [1, 0])
