"""Closed convex-hull membership and the training-set ΔCH statistic."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, Delaunay, QhullError
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_X_y

Matrix = NDArray[np.float64]
Backend = Literal["auto", "halfspace", "lp"]


def labeled(X: ArrayLike, y: ArrayLike, *, allow_nan: bool = False) -> tuple[Matrix, np.ndarray]:
    """Validate once before enumerating subsets, retaining the original label type."""
    X, y = check_X_y(X, y, dtype=np.float64, ensure_all_finite="allow-nan" if allow_nan else True)
    check_classification_targets(y)
    if np.unique(y).size < 2:
        raise ValueError("Found only 1 class. At least two classes are required.")
    return X, y


def unit_box(X: Matrix) -> Matrix:
    """Scale each varying coordinate to [0, 1] without overflowing max - min."""
    scale = np.max(np.abs(X), axis=0)
    data = X / np.where(scale > 0, scale, 1.0)
    data -= data.min(axis=0)
    span = data.max(axis=0)
    return data / np.where(span > 0, span, 1.0)


def _by_lp(points: Matrix, queries: Matrix, tol: float) -> NDArray[np.bool_]:
    # Minimize the L-infinity distance to a convex combination of the points.
    # This avoids enumerating facets for high affine rank.
    n = len(points)
    cost = np.r_[np.zeros(n), 1.0]
    bounds = np.column_stack((np.vstack((points.T, -points.T)), -np.ones(2 * points.shape[1])))
    simplex = np.r_[np.ones(n), 0.0][None, :]
    result = np.zeros(len(queries), dtype=bool)
    for i, q in enumerate(queries):
        sol = linprog(
            cost,
            A_ub=bounds,
            b_ub=np.r_[q, -q],
            A_eq=simplex,
            b_eq=[1.0],
            method="highs",
            options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
        )
        if not sol.success:
            raise ArithmeticError(f"Hull feasibility check failed: {sol.message}")
        result[i] = np.max(np.abs(sol.x[:-1] @ points - q)) <= tol
    return result


def _full_rank(points: Matrix, queries: Matrix, tol: float, backend: Backend) -> NDArray[np.bool_]:
    if points.shape[1] == 1:
        return (queries[:, 0] >= np.min(points) - tol) & (queries[:, 0] <= np.max(points) + tol)
    if backend == "lp" or (backend == "auto" and points.shape[1] > 5):
        return _by_lp(points, queries, tol)
    try:
        hull = ConvexHull(points)
    except QhullError:
        return _by_lp(points, queries, tol)
    if backend == "auto":
        try:
            mesh = Delaunay(points[hull.vertices])
            return mesh.find_simplex(queries, tol=tol) >= 0
        except QhullError:
            pass  # A valid hull can have a numerically ill-conditioned triangulation.
    normals, offsets = hull.equations[:, :-1], hull.equations[:, -1]
    # Avoid a potentially enormous n_queries-by-n_facets temporary.
    block = max(1, 1_000_000 // len(offsets))
    result = np.empty(len(queries), dtype=bool)
    for i in range(0, len(queries), block):
        dist = queries[i : i + block] @ normals.T
        dist += offsets
        result[i : i + block] = dist.max(axis=1) <= tol
    return result


def _inside(points: Matrix, queries: Matrix, tol: float, backend: Backend) -> NDArray[np.bool_]:
    """Check membership in the affine span *and* the relative hull."""
    result = np.zeros(len(queries), dtype=bool)
    if len(points) == 0 or len(queries) == 0:
        return result
    possible = np.flatnonzero(
        ((queries >= points.min(axis=0) - tol) & (queries <= points.max(axis=0) + tol)).all(axis=1)
    )
    if not possible.size or points.shape[1] == 1:
        result[possible] = True
        return result

    center = points.mean(axis=0)
    centered = points - center
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    rank = int((singular > np.finfo(float).eps * max(centered.shape) * singular[0]).sum())
    query = queries[possible]
    if rank < points.shape[1]:
        basis = vt[:rank].T
        coordinates = (query - center) @ basis
        residual = query - center - coordinates @ basis.T
        on_span = np.abs(residual).max(axis=1) <= tol
        possible = possible[on_span]
        if rank == 0 or not possible.size:
            result[possible] = True
            return result
        points, query = centered @ basis, coordinates[on_span]
    result[possible] = _full_rank(points, query, tol, backend)
    return result


def _validate_geometry(tol: float, backend: Backend) -> None:
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    if backend not in ("auto", "halfspace", "lp"):
        raise ValueError("backend must be auto, halfspace or lp")


@dataclass(frozen=True)
class HullData:
    """Share label encoding and affine normalization across all candidate subsets."""

    data: Matrix
    inverse: np.ndarray
    n_classes: int
    complete: bool

    @classmethod
    def prepare(cls, X: Matrix, labels: np.ndarray) -> "HullData":
        classes, inverse = np.unique(labels, return_inverse=True)
        complete = not np.isnan(X).any()
        return cls(unit_box(X) if complete else X, inverse, len(classes), complete)

    def memberships(
        self,
        tol: float,
        backend: Backend,
        *,
        columns: tuple[int, ...] | None = None,
        full: bool = False,
    ) -> NDArray[np.bool_]:
        data = self.data if columns is None else self.data[:, columns]
        valid = np.ones(len(data), dtype=bool)
        if not self.complete:
            # Validity depends on the subset. A missing value in an unselected
            # feature must not remove the row or change the normalization.
            valid = ~np.isnan(data).any(axis=1)
            if valid.any():
                data = data.copy()
                data[valid] = unit_box(data[valid])

        # A complete training sample always belongs to its own class hull.
        # For ΔCH alone, one additional membership already proves confusion.
        exclusive = valid.copy()
        if full:
            vectors = np.zeros((len(data), self.n_classes), dtype=bool)
            vectors[valid, self.inverse[valid]] = True
        for i in range(self.n_classes):
            own = valid & (self.inverse == i)
            query = np.flatnonzero((valid if full else exclusive) & ~own)
            if own.any() and query.size:
                inside = _inside(data[own], data[query], tol, backend)
                if full:
                    vectors[query, i] = inside
                else:
                    exclusive[query[inside]] = False
        return vectors if full else exclusive


def hull_vectors(
    X: ArrayLike, y: ArrayLike, *, tol: float = 1e-10, backend: Backend = "auto"
) -> NDArray[np.bool_]:
    """Equation (8). Columns follow np.unique(y). Missing rows have all bits off."""
    _validate_geometry(tol, backend)
    X, y = labeled(X, y, allow_nan=True)
    return HullData.prepare(X, y).memberships(tol, backend, full=True)


def delta_ch(X: ArrayLike, y: ArrayLike, *, tol: float = 1e-10, backend: Backend = "auto") -> float:
    """Equation (9). Fraction in exactly one closed hull, including boundary points.

    Rows with a NaN in the submitted subspace are excluded from hull construction
    and count as confusing in the denominator. Infinities are rejected.
    """
    _validate_geometry(tol, backend)
    X, y = labeled(X, y, allow_nan=True)
    return float(HullData.prepare(X, y).memberships(tol, backend).mean())
