"""Tuple-based public API backed by the CHFS2 closed-hull implementation."""

from collections.abc import Sequence
from itertools import islice

import numpy as np

from chfs2.baselines import FilterSettings
from chfs2.geometry import _inside, labeled
from chfs2.geometry import delta_ch as _delta_ch
from chfs2.geometry import hull_vectors as _vectors
from chfs2.search import Scorer, subsets

__all__ = ["delta_ch", "hull_vectors", "rank_subsets"]


def delta_ch(X: np.ndarray, y: np.ndarray, feature_indices: Sequence[int] | None = None) -> float:
    """Return the fraction of rows in exactly one class hull on the requested columns."""
    if feature_indices is not None:
        X = np.asarray(X)[:, list(feature_indices)]
    return _delta_ch(X, y)


def hull_vectors(X_sub: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return binary int8 memberships in sorted class order."""
    return _vectors(X_sub, y).astype(np.int8)


def rank_subsets(
    X: np.ndarray, y: np.ndarray, n_features_to_select: int, *, max_subsets: int | None = None
) -> list[tuple[tuple[int, ...], float]]:
    """Score the first max_subsets combinations, then sort by decreasing ΔCH.

    The cap limits evaluations in lexicographic order. It does not truncate
    an already ranked list. Equal scores keep their enumeration order.
    """
    X, y = labeled(X, y, allow_nan=True)
    candidates = subsets(X.shape[1], n_features_to_select)
    if max_subsets is not None:
        if max_subsets < 1:
            raise ValueError("max_subsets must be positive")
        candidates = islice(candidates, max_subsets)
    scorer = Scorer(X, y, "ch", FilterSettings(), seed=42, tol=1e-10, backend="auto")
    ranked = sorted(map(scorer, candidates), key=lambda r: r.sort_key())
    return [(r.features, r.score) for r in ranked]


def _points_in_hull(query_pts: np.ndarray, hull_pts: np.ndarray) -> np.ndarray:
    """Check both the affine span and the relative hull for degenerate point sets."""
    return _inside(np.asarray(hull_pts, float), np.asarray(query_pts, float), 1e-10, "auto").astype(
        np.int8
    )
