"""Controlled timing sweeps and reproducible regression of measured costs."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import linregress
from threadpoolctl import threadpool_limits

from .audit import write_json
from .baselines import FilterSettings, pairwise_score, relief_weights, sample_classes
from .data import synthetic
from .geometry import delta_ch
from .report import write_csv

AXES = ("n_per_class", "n_classes", "subset_dim_k")


@dataclass(frozen=True)
class Grid:
    n: tuple[int, ...] = (50, 100, 200, 400, 800, 1600)
    classes: tuple[int, ...] = (2, 3, 4, 5, 6)
    k: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
    evaluations: int = 20
    fixed_n: int = 200
    fixed_classes: int = 3
    fixed_k: int = 3
    features: int = 20

    def __post_init__(self):
        for grid, minimum in ((self.n, 2), (self.classes, 2), (self.k, 1)):
            if len(set(grid)) != len(grid) or len(grid) < 2 or min(grid) < minimum:
                raise ValueError("Every sweep needs at least two distinct valid values")
        if (
            max(*self.k, self.fixed_k) > self.features
            or min(self.fixed_classes, self.fixed_n) < 2
            or min(self.evaluations, self.fixed_k) < 1
        ):
            raise ValueError("Invalid scaling dimensions or repetition count")

    def points(self):
        for n in self.n:
            yield AXES[0], n, n, self.fixed_classes, self.fixed_k
        for c in self.classes:
            yield AXES[1], c, self.fixed_n, c, self.fixed_k
        for k in self.k:
            yield AXES[2], k, self.fixed_n, self.fixed_classes, k


S2_GRID = Grid(
    n=(50, 100, 200, 400, 800), classes=(2, 3, 4, 5), k=(1, 2, 3, 4, 5), fixed_k=2, features=10
)
QUICK_GRID = Grid(n=(50, 100, 200, 400), classes=(2, 3, 4), k=(1, 2, 3, 4), evaluations=8)


def fit_cost(x, y, *, power: bool = True) -> dict:
    """Fit log(t)=slope*log(x)+intercept or t=slope*x+intercept."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (
        x.size < 2
        or x.shape != y.shape
        or np.unique(x).size < 2
        or not np.isfinite([x, y]).all()
        or (x <= 0).any()
        or (y <= 0).any()
    ):
        raise ValueError("Need distinct positive positions and finite, positive timings")
    fit = linregress(np.log(x), np.log(y)) if power else linregress(x, y)
    return dict(
        slope=float(fit.slope),
        intercept=float(fit.intercept),
        r2=float(fit.rvalue**2) if np.ptp(y) > 0 else None,
    )


def exponents(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[r["sweep"], r["method"]].append((r["value"], r["time_per_eval_s"]))
    results = []
    for (sweep, method), series in groups.items():
        series.sort()
        # Preserve the source's upper-grid fitting interval and record its bounds.
        fitted = series[max(0, len(series) // 2 - 1) :]
        x, y = zip(*fitted, strict=True)
        fit = fit_cost(x, y)
        results.append(
            dict(
                sweep=sweep,
                method=method,
                exponent=fit["slope"],
                r2=fit["r2"],
                first=x[0],
                last=x[-1],
                points=len(x),
            )
        )
    return results


def _data(n, c, d, seed, geometry_only):
    if geometry_only:
        data = synthetic("blobs", per_class=n, n_classes=c, seed=seed + 1, noise_features=d - 2)
        return data.X, data.y
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=2.0, size=(c, d))
    return rng.normal(np.repeat(centers, n, axis=0)), np.repeat(np.arange(c), n)


def _measure(X, y, cols, sweep, geometry_only, settings, seed):
    start = perf_counter()
    for s in cols:
        delta_ch(X[:, s], y)
    yield "delta_CH", (perf_counter() - start) / len(cols)
    if geometry_only:
        return
    caps = (
        [None, settings.sample_cap]
        if sweep == AXES[0] and settings.sample_cap is not None
        else [None]
    )
    for cap in caps:
        rows = sample_classes(y, cap, seed)
        suffix = ("_capped" if cap else "_uncapped") if len(caps) == 2 else ""
        for method, label in (("mmd", "MMD"), ("sinkhorn", "Sinkhorn")):
            # Every compared method sees exactly the same random columns.
            start = perf_counter()
            for s in cols:
                pairwise_score(X[:, s], rows, method, settings)
            yield label + suffix, (perf_counter() - start) / len(cols)
    if sweep == AXES[0]:
        start = perf_counter()
        relief_weights(X, y, settings.relief_neighbors, settings.relief_backend)
        yield "ReliefF_fit", perf_counter() - start


def study_scaling(
    out: Path | str,
    *,
    grid: Grid | None = None,
    geometry_only: bool = False,
    settings: FilterSettings | None = None,
    seed: int = 0,
) -> list[dict]:
    """S2 uses matched blobs. The separate all-method study uses random class centers."""
    settings = settings or FilterSettings(bandwidth="matrix")
    grid = grid or (S2_GRID if geometry_only else Grid())
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    spec = {
        "grid": asdict(grid),
        "filters": asdict(settings),
        "seed": seed,
        "geometry_only": geometry_only,
    }
    prefix = "S2_dch" if geometry_only else "scaling"
    write_json(folder / f"{prefix}_settings.json", spec)
    with threadpool_limits(limits=1):
        for sweep, value, n, c, k in grid.points():
            X, y = _data(n, c, grid.features, seed, geometry_only)
            cols = [
                tuple(rng.choice(grid.features, k, replace=False)) for _ in range(grid.evaluations)
            ]
            for method, duration in _measure(X, y, cols, sweep, geometry_only, settings, seed):
                rows.append(
                    dict(
                        sweep=sweep,
                        value=value,
                        method=method,
                        time_per_eval_s=duration,
                        unit="fit" if method == "ReliefF_fit" else "subset",
                    )
                )
    if geometry_only:
        write_csv(
            folder / "S2_dch_scaling.csv",
            [dict(sweep=r["sweep"], value=r["value"], time_s=r["time_per_eval_s"]) for r in rows],
        )
    else:
        write_csv(folder / "scaling_raw.csv", rows)
    write_csv(folder / f"{prefix}_exponents.csv", exponents(rows))
    return rows
