"""Model-independent comparison methods, fitted on the current training fold."""

from dataclasses import dataclass
from itertools import combinations
from math import isfinite

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.special import logsumexp

from .geometry import Matrix, unit_box


@dataclass(frozen=True)
class FilterSettings:
    sample_cap: int | None = 200
    bandwidth: str = "off_diagonal"
    relief_backend: str = "native"
    sinkhorn_backend: str = "native"
    relief_neighbors: int = 100
    sinkhorn_factor: float = 0.05
    sinkhorn_tol: float = 1e-7
    sinkhorn_steps: int = 3000

    def __post_init__(self) -> None:
        if self.bandwidth not in ("off_diagonal", "matrix"):
            raise ValueError("bandwidth must be off_diagonal or matrix")
        if self.relief_backend not in ("native", "skrebate") or self.sinkhorn_backend not in (
            "native",
            "pot",
        ):
            raise ValueError("Unexpected ReliefF or Sinkhorn backend")
        for name in ("relief_neighbors", "sinkhorn_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.sample_cap is not None and (
            type(self.sample_cap) is not int or self.sample_cap < 2
        ):
            raise ValueError("sample_cap must be at least 2")
        for name in ("sinkhorn_factor", "sinkhorn_tol"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


def sample_classes(y: np.ndarray, cap: int | None, seed: int) -> tuple[np.ndarray, ...]:
    """Use the same rows for every candidate subspace and both distance methods."""
    rng = np.random.default_rng(seed)
    rows = []
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        rows.append(
            np.sort(rng.choice(idx, cap, replace=False))
            if cap is not None and len(idx) > cap
            else idx
        )
    return tuple(rows)


def _median_scale(distances: Matrix) -> float:
    median = float(np.median(distances))
    if median == 0:
        positive = distances[distances > 0]
        return float(np.median(positive)) if positive.size else 0.0
    return median


def mmd_squared(a: Matrix, b: Matrix, *, matrix: bool = False) -> tuple[float, float]:
    """Unbiased squared MMD with a Gaussian kernel. Return (estimate, bandwidth)."""
    m, n = len(a), len(b)
    if min(m, n) < 2:
        raise ValueError("Unbiased MMD needs at least two samples in every class")
    distances = np.asarray(pdist(np.vstack((a, b))), dtype=np.float64)
    sigma = float(np.median(squareform(distances))) + 1e-12 if matrix else _median_scale(distances)
    if sigma == 0:
        return 0.0, 0.0
    # squareform leaves zeros on the diagonal, excluding all self pairs.
    kernel = squareform(np.exp(-0.5 * (distances / sigma) ** 2))
    within_a = kernel[:m, :m].sum() / (m * (m - 1))
    within_b = kernel[m:, m:].sum() / (n * (n - 1))
    return float(within_a + within_b - 2 * kernel[:m, m:].mean()), sigma


def _dual_step(log_kernel: Matrix, log_v: Matrix, steps: int, tol: float) -> Matrix:
    """Accelerate slowly converging scaling via the same entropic OT semi-dual."""
    m, n = log_kernel.shape

    def objective(v):
        scores = log_kernel + v
        normalizer = logsumexp(scores, axis=1)
        plan = np.exp(scores - normalizer[:, None]) / m
        return normalizer.mean() - v.mean(), plan.sum(axis=0) - 1 / n

    solution = minimize(
        objective,
        log_v,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": steps, "gtol": tol / n, "ftol": 1e-15},
    )
    return solution.x


def sinkhorn_cost(a: Matrix, b: Matrix, settings: FilterSettings) -> tuple[float, float]:
    """Return transport cost (without entropy) and the pair-specific regularizer."""
    cost = np.asarray(cdist(a, b), dtype=np.float64)
    if settings.sinkhorn_backend == "pot":
        import ot

        epsilon = settings.sinkhorn_factor * float(np.median(cost)) + 1e-12
        source = np.full(len(a), 1 / len(a))
        target = np.full(len(b), 1 / len(b))
        plan = ot.sinkhorn(
            source,
            target,
            cost,
            reg=epsilon,
            numItermax=settings.sinkhorn_steps,
            stopThr=settings.sinkhorn_tol / len(b),
            warn=False,
        )
        error = max(np.abs(plan.sum(1) - source).sum(), np.abs(plan.sum(0) - target).sum())
        if not np.isfinite(error) or error > settings.sinkhorn_tol:
            raise ArithmeticError(
                f"POT marginal error {error}. Increase iterations or use native backend"
            )
        return float((plan * cost).sum()), epsilon
    epsilon = settings.sinkhorn_factor * _median_scale(cost)
    if epsilon == 0:
        return 0.0, 0.0
    m, n = cost.shape
    log_kernel = -cost / epsilon
    # Row shifts are absorbed by u and leave the transport plan invariant.
    log_kernel -= log_kernel.max(axis=1, keepdims=True)
    limit, tol = settings.sinkhorn_steps, settings.sinkhorn_tol
    log_v = np.zeros(n)
    if np.min(log_kernel) > -300:
        kernel = np.exp(log_kernel)
        v = np.ones(n)
        for step in range(min(limit, 200)):
            u = (1 / m) / (kernel @ v)
            v = (1 / n) / (kernel.T @ u)
            v /= v.max()
            if step % 10 == 0:
                u = (1 / m) / (kernel @ v)
                if np.abs(v * (kernel.T @ u) - 1 / n).sum() <= tol:
                    return float(u @ (kernel * cost) @ v), epsilon
        log_v = np.log(v)
    if limit > 200:
        log_v = _dual_step(log_kernel, log_v, limit - 200, tol)
    # Independently verify the marginals. Repeat in log space if needed.
    for step in range(limit):
        scores = log_kernel + log_v
        log_plan = scores - logsumexp(scores, axis=1, keepdims=True) - np.log(m)
        if step % 10 == 0 or step + 1 == limit:
            plan = np.exp(log_plan)
            error = max(np.abs(plan.sum(1) - 1 / m).sum(), np.abs(plan.sum(0) - 1 / n).sum())
            if error <= tol:
                return float((plan * cost).sum()), epsilon
        log_v -= logsumexp(log_plan, axis=0) + np.log(n)
    raise ArithmeticError(
        f"Sinkhorn did not converge (marginal error {error:.3g}). "
        "Check scale, tolerance or step limit."
    )


def pairwise_score(
    X: Matrix, rows: tuple[np.ndarray, ...], method: str, settings: FilterSettings
) -> tuple[float, tuple[float, ...]]:
    """Equal weighting of unordered class pairs. Keep all bandwidths/epsilons."""
    values, parameters = [], []
    for i, j in combinations(rows, 2):
        a, b = X[i], X[j]
        value, parameter = (
            mmd_squared(a, b, matrix=settings.bandwidth == "matrix")
            if method == "mmd"
            else sinkhorn_cost(a, b, settings)
        )
        values.append(value)
        parameters.append(parameter)
    return float(np.mean(values)), tuple(parameters)


def relief_weights(
    X: Matrix, y: np.ndarray, limit: int, backend: str = "native"
) -> tuple[np.ndarray, int]:
    """Range-normalized multiclass ReliefF, using all rows as reference points."""
    classes, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    k = min(limit, int(np.min(counts)) // 2)
    if k < 1:
        raise ValueError("ReliefF needs at least two samples in every class")
    if backend == "skrebate":
        from skrebate import ReliefF

        fitted = ReliefF(n_neighbors=k, n_features_to_select=X.shape[1], n_jobs=1).fit(X, inverse)
        return np.asarray(fitted.feature_importances_, dtype=float), k
    data = unit_box(X)
    weights = np.zeros(X.shape[1])
    # Chunk by reference row to bound memory, even when the per-class cap is large.
    for c in range(len(classes)):
        rows = np.flatnonzero(inverse == c)
        for start in range(0, len(X), 64):
            ref = np.arange(start, min(start + 64, len(X)))
            distance = cdist(data[ref], data[rows], metric="cityblock")
            distance[ref[:, None] == rows] = np.inf
            # Stable ordering resolves equal distances by original sample index.
            near = rows[distance.argsort(axis=1, kind="stable")[:, :k]]
            diff = np.abs(data[ref, None] - data[near]).mean(axis=1)
            priors = counts[c] / (len(X) - counts[inverse[ref]])
            factors = np.where(inverse[ref] == c, -1.0, priors)
            weights += factors @ diff
    return weights / len(X), k
