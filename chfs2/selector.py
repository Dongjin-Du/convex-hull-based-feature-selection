"""Scikit-learn transformer for model-agnostic or two-stage CH selection."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from .geometry import Backend, labeled
from .search import Sizes, rank_subsets
from .validation import Partition, classifier, stratified_splits, validate_candidates


class CHFSSelector(SelectorMixin, BaseEstimator):
    """Select features by ΔCH and optionally by inner validation accuracy.

    With top_m=0 select the first ranked subset directly. Otherwise compare the
    top_m subsets using a clone of estimator (default: scaled RBF SVM) per fit.
    Use inside an outer cross-validation loop to estimate predictive performance.
    """

    n_features_in_: int

    def __init__(
        self,
        k: int = 2,
        *,
        top_m: int = 0,
        sizes: Sizes = "exact",
        estimator: BaseEstimator | None = None,
        cv: int = 4,
        random_state: int = 42,
        n_jobs: int = 1,
        tol: float = 1e-10,
        backend: Backend = "auto",
    ):
        self.k = k
        self.top_m = top_m
        self.sizes = sizes
        self.estimator = estimator
        self.cv = cv
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.tol = tol
        self.backend = backend

    def fit(self, X, y, *, groups=None):
        """Fit from training rows only. Group labels govern inner splits."""
        X, y = validate_data(self, X, y, dtype=np.float64)
        X, y = labeled(X, y)
        if not isinstance(self.top_m, Integral) or isinstance(self.top_m, bool) or self.top_m < 0:
            raise ValueError("top_m must be a non-negative integer")
        partitions = []
        if self.top_m:
            splits = stratified_splits(y, self.cv, self.random_state, groups)
            partitions = [Partition.take(X, y, split) for split in splits]
        ranking = rank_subsets(
            X,
            y,
            self.k,
            sizes=self.sizes,
            top_m=max(1, self.top_m),
            n_jobs=self.n_jobs,
            seed=self.random_state,
            tol=self.tol,
            backend=self.backend,
        )
        evaluations = []
        chosen = ranking[0].features
        if self.top_m:
            model = self.estimator if self.estimator is not None else classifier("svm")
            evaluations = list(
                validate_candidates((r.features for r in ranking), partitions, model)
            )
            chosen = max(evaluations, key=lambda trial: trial.mean).features

        self.ranking_ = ranking
        self.validation_ = evaluations
        self.selected_features_ = np.asarray(chosen, dtype=int)
        self.support_ = np.isin(np.arange(self.n_features_in_), self.selected_features_)
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "support_")
        return self.support_.copy()

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        return tags
