"""Reusable stratified partitions and classifier-dependent subset comparison."""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from numbers import Integral
from time import perf_counter
from typing import Literal

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.validation import check_array, check_consistent_length

from .geometry import Matrix
from .search import Subset

Model = Literal["svm", "rf", "knn"]


def classifier(model: Model, seed: int = 42) -> BaseEstimator:
    """Create a fresh estimator; preprocessing is part of each fit."""
    if model == "svm":
        return make_pipeline(
            StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed)
        )
    if model == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, n_jobs=1))
    if model == "rf":
        return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
    raise ValueError(f"Unknown classifier {model!r}")


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    test: np.ndarray


def stratified_splits(
    y: np.ndarray, folds: int, seed: int, groups: np.ndarray | None = None
) -> list[Split]:
    """Require valid folds instead of silently reducing the requested fold count."""
    y = np.asarray(y)
    if isinstance(folds, bool) or not isinstance(folds, Integral) or folds < 2:
        raise ValueError("The number of folds must be an integer >= 2")
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2 or np.min(counts) < folds:
        raise ValueError(f"Need at least two classes and {folds} samples per class")
    if groups is not None:
        groups = check_array(groups, dtype=None, ensure_2d=False)
        check_consistent_length(y, groups)
        if groups.ndim != 1 or any(np.unique(groups[y == c]).size < folds for c in classes):
            raise ValueError(f"Need a 1D group vector with at least {folds} groups per class")
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    else:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    result = []
    for train, test in splitter.split(np.zeros(len(y)), y, groups):
        if any(np.unique(y[idx]).size != len(classes) for idx in (train, test)):
            raise ValueError("A split omits a class. Check groups, seed or number of folds.")
        result.append(Split(train, test))
    return result


@dataclass(frozen=True)
class Partition:
    """A training set and a disjoint evaluation set after any signal processing."""

    X_train: Matrix
    y_train: np.ndarray
    X_eval: Matrix
    y_eval: np.ndarray

    @classmethod
    def take(cls, X: Matrix, y: np.ndarray, split: Split) -> "Partition":
        return cls(X[split.train], y[split.train], X[split.test], y[split.test])

    def evaluate(self, estimator: BaseEstimator, columns: Subset) -> tuple[float, np.ndarray]:
        model = clone(estimator)
        model.fit(self.X_train[:, columns], self.y_train)
        predicted = model.predict(self.X_eval[:, columns])
        return float(accuracy_score(self.y_eval, predicted)), predicted


@dataclass(frozen=True, slots=True)
class Validation:
    features: Subset
    scores: tuple[float, ...]
    mean: float
    seconds: float


def validate_candidates(
    candidates: Iterable[Subset],
    partitions: Sequence[Partition],
    estimator: BaseEstimator,
) -> Iterator[Validation]:
    """Yield in input order so first maximum wins ties and prefixes can be shared."""
    if not partitions:
        raise ValueError("Inner validation requires at least one split")
    for features in candidates:
        started = perf_counter()
        scores = tuple(part.evaluate(estimator, features)[0] for part in partitions)
        yield Validation(features, scores, float(np.mean(scores)), perf_counter() - started)
