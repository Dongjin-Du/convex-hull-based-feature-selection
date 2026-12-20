"""Deterministic, exact subset enumeration with optional bounded top-m storage."""

from collections.abc import Iterator
from dataclasses import dataclass
from heapq import nsmallest
from itertools import combinations
from math import comb, isfinite
from numbers import Integral
from typing import Literal

import numpy as np
from joblib import Parallel, delayed, parallel_config
from numpy.typing import ArrayLike

from .baselines import FilterSettings, pairwise_score, relief_weights, sample_classes
from .geometry import Backend, HullData, Matrix, _validate_geometry, labeled

Subset = tuple[int, ...]
Sizes = Literal["exact", "up_to"]
Method = Literal["ch", "sinkhorn", "mmd", "relieff"]


@dataclass(frozen=True, slots=True)
class Candidate:
    """Zero-based column indices and filter score; parameters follow class-pair order."""

    features: Subset
    score: float
    parameters: tuple[float, ...] = ()

    def sort_key(self) -> tuple[float, int, Subset]:
        # Prefer larger sets on ΔCH plateaus, ensuring a common top-1 with exact k.
        return -self.score, -len(self.features), self.features


def _sizes(d: int, k: int, sizes: Sizes) -> range:
    if isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k <= d:
        raise ValueError(f"k must be an integer from 1 to n_features={d}")
    if sizes not in ("exact", "up_to"):
        raise ValueError("sizes must be 'exact' or 'up_to'")
    return range(k if sizes == "exact" else 1, k + 1)


def subset_count(d: int, k: int, sizes: Sizes = "exact") -> int:
    return sum(comb(d, n) for n in _sizes(d, k, sizes))


def subsets(d: int, k: int, sizes: Sizes = "exact") -> Iterator[Subset]:
    """Breadth first, then lexicographic order, without materializing the search space."""
    for width in _sizes(d, k, sizes):
        yield from combinations(range(d), width)


@dataclass
class Scorer:
    X: Matrix
    y: np.ndarray
    method: Method
    settings: FilterSettings
    seed: int
    tol: float
    backend: Backend

    def __post_init__(self) -> None:
        if self.method == "ch":
            self.hulls = HullData.prepare(self.X, self.y)
        elif self.method == "relieff":
            self.weights, self.neighbors = relief_weights(
                self.X, self.y, self.settings.relief_neighbors, self.settings.relief_backend
            )
        elif self.method in ("sinkhorn", "mmd"):
            self.rows = sample_classes(self.y, self.settings.sample_cap, self.seed)
        else:
            raise ValueError(f"Unknown ranking method: {self.method}")

    def __call__(self, cols: Subset) -> Candidate:
        params = ()
        if self.method == "ch":
            mask = self.hulls.memberships(self.tol, self.backend, columns=cols)
            score = float(mask.mean())
        elif self.method == "relieff":
            score = float(self.weights[list(cols)].sum())
            params = (float(self.neighbors),)
        else:
            try:
                score, params = pairwise_score(
                    self.X[:, cols], self.rows, self.method, self.settings
                )
            except ArithmeticError as exc:
                raise ArithmeticError(f"{self.method} on features {cols}: {exc}") from exc
        if not isfinite(score):
            raise ArithmeticError(f"Non-finite {self.method} score on features {cols}")
        return Candidate(cols, score, params)


def rank_subsets(
    X: ArrayLike,
    y: ArrayLike,
    k: int,
    *,
    sizes: Sizes = "exact",
    top_m: int | None = None,
    method: Method = "ch",
    n_jobs: int = 1,
    seed: int = 42,
    settings: FilterSettings | None = None,
    tol: float = 1e-10,
    backend: Backend = "auto",
) -> list[Candidate]:
    """Rank all candidates, retaining only the best top_m when specified.

    Only the CH filter accepts NaN, with the convention described in delta_ch.
    Parallelism is across candidates. Order is independent of worker completion.
    """
    _validate_geometry(tol, backend)
    X, y = labeled(X, y, allow_nan=method == "ch")
    count = subset_count(X.shape[1], k, sizes)
    if top_m is not None and (
        isinstance(top_m, bool) or not isinstance(top_m, Integral) or not 1 <= top_m <= count
    ):
        raise ValueError(f"top_m must be an integer from 1 to {count} or None")
    if not isinstance(n_jobs, Integral) or isinstance(n_jobs, bool) or n_jobs == 0:
        raise ValueError("n_jobs must be a nonzero integer")
    scorer = Scorer(X, y, method, settings or FilterSettings(), seed, tol, backend)
    candidates = subsets(X.shape[1], k, sizes)

    def collect(results: Iterator[Candidate]) -> list[Candidate]:
        if top_m is not None:
            return nsmallest(top_m, results, key=Candidate.sort_key)
        return sorted(results, key=Candidate.sort_key)

    return collect(score_candidates(scorer, candidates, n_jobs))


def score_candidates(
    scorer: Scorer, candidates: Iterator[Subset], n_jobs: int
) -> Iterator[Candidate]:
    """Keep enumeration order so completed chunks can be validated and resumed."""
    if n_jobs == 1 or scorer.method == "relieff":
        yield from map(scorer, candidates)
        return
    with parallel_config(backend="loky", inner_max_num_threads=1):
        workers = Parallel(n_jobs=n_jobs, return_as="generator")
        yield from workers(delayed(scorer)(cols) for cols in candidates)
