"""Figures generated from actual measurement files or the synthetic generators."""

import csv
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from .data import synthetic
from .scaling import AXES, fit_cost
from .synthetic import KINDS

COLORS = ("#00736E", "#C75420", "#3857A1", "#86539A", "#9C7514", "#596676")
TITLES = ("Samples per class", "Number of classes", "Subset size")
STEMS = ("scaling_n_per_class", "scaling_n_classes", "scaling_subset_size")


def _save(fig, folder, stem):
    for suffix in ("pdf", "png"):
        fig.savefig(folder / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    fig.clear()


def plot_features(out: Path | str, *, seed=0, **options):
    from matplotlib.figure import Figure

    folder = Path(out)
    folder.mkdir(exist_ok=True, parents=True)
    for kind, label in KINDS.items():
        data = synthetic(kind, seed=seed, **options)
        fig = Figure(figsize=(5, 4.6), layout="constrained")
        ax = fig.subplots()
        for i, c in enumerate(np.unique(data.y)):
            color = COLORS[i % len(COLORS)]
            points = data.X[data.y == c, :2]
            ax.scatter(*points.T, s=14, color=color, alpha=0.72, linewidth=0, label=f"Class {c}")
            if np.linalg.matrix_rank(points - points.mean(axis=0)) == 2:
                boundary = points[ConvexHull(points).vertices]
                ax.fill(*boundary.T, color=color, alpha=0.1)
                ax.plot(*np.vstack([boundary, boundary[0]]).T, color=color, lw=1.5)
        ax.set(xlabel="Feature 0", ylabel="Feature 1", aspect="equal")
        ax.legend(frameon=False, fontsize=9)
        _save(fig, folder, f"{label}_features")


def plot_scaling(source: Path | str, out: Path | str, *, classes_affine=False, fit_from=1):
    """Read either runtime_scaling or S2 CSV. No measured values live in this module."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

    with Path(source).open(encoding="utf-8-sig", newline="") as f:
        rows = [
            (
                r["sweep"],
                r.get("method", "delta_CH"),
                float(r["value"]),
                float(r.get("time_per_eval_s") or r["time_s"]),
            )
            for r in csv.DictReader(f)
        ]
    folder = Path(out)
    folder.mkdir(exist_ok=True, parents=True)
    comparison = Figure(figsize=(15, 4.5), layout="constrained")
    panels = comparison.subplots(1, 3)
    for i, sweep in enumerate(AXES):
        methods = sorted({m for s, m, _, _ in rows if s == sweep})
        if "delta_CH" not in methods:
            raise ValueError(f"Missing delta_CH rows for {sweep}")
        for j, method in enumerate(methods):
            points = sorted((v, t) for s, m, v, t in rows if (s, m) == (sweep, method))
            x, y = np.asarray(points).T
            panels[i].loglog(
                x, y, "o-", ms=4, color=COLORS[j % len(COLORS)], label=method.replace("_", " ")
            )
            if method != "delta_CH":
                continue
            power = i == 2 or (i == 1 and not classes_affine)
            mask = x >= (fit_from if i == 2 else 0)
            fit = fit_cost(x[mask], y[mask], power=power)
            xx = np.geomspace(x[mask].min(), x[mask].max(), 200)
            a, b = fit["slope"], fit["intercept"]
            yy = np.exp(b) * xx**a if power else a * xx + b
            fig = Figure(figsize=(4.7, 3.7), layout="constrained")
            ax = fig.subplots()
            if power:
                ax.set(xscale="log", yscale="log")
            ax.plot(x, y, "o", ms=6, color=COLORS[0], label="Measured")
            label = f"Power fit, slope {a:.2f}" if power else "Linear fit"
            if fit["r2"] is not None:
                label += f", $R^2$ = {fit['r2']:.3f}"
            ax.plot(xx, yy, ":", c="#253242", lw=1.8, label=label)
            if i:
                ax.xaxis.set_major_locator(FixedLocator(x))
                ax.xaxis.set_minor_locator(NullLocator())
                ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.set(xlabel=TITLES[i], ylabel="Time per subset (s)")
            ax.grid(which="both", alpha=0.18)
            ax.legend(frameon=False, fontsize=8)
            _save(fig, folder, STEMS[i])
        panels[i].set(xlabel=TITLES[i], ylabel="Seconds per evaluation")
        panels[i].grid(which="both", alpha=0.18)
        panels[i].legend(frameon=False, fontsize=8)
    _save(comparison, folder, "scaling_curves")
