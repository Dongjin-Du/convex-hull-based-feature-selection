"""Experiment specification, exact work counts and reusable split plans."""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .baselines import FilterSettings
from .data import Dataset, load_dataset
from .geometry import Backend, _validate_geometry
from .search import Method, Sizes, subset_count
from .signals import SignalTransform
from .validation import Model, Split, stratified_splits

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


@dataclass(frozen=True)
class Study:
    k: int = 2
    methods: tuple[str, ...] = ("ch", "two_step")
    models: tuple[Model, ...] = ("svm", "rf", "knn")
    top_m: tuple[int, ...] = (10,)
    two_step_sizes: Sizes = "exact"
    baseline_sizes: Sizes = "exact"
    distance_scaling: str = "training"
    chunk_size: int = 128
    outer_folds: int = 5
    inner_folds: int = 4
    seed: int = 42
    n_jobs: int = 1
    tol: float = 1e-10
    backend: Backend = "auto"
    filters: FilterSettings = FilterSettings(bandwidth="matrix")

    def __post_init__(self):
        for key in ("methods", "models", "top_m"):
            values = getattr(self, key)
            if (
                not isinstance(values, (list, tuple))
                or not values
                or len(values) != len(set(values))
            ):
                raise ValueError(f"{key} needs a non-empty array without duplicates")
            object.__setattr__(self, key, tuple(values))
        if set(self.methods) - {
            "ch",
            "ch_all",
            "two_step",
            "wrapper",
            "all_features",
            "mmd",
            "sinkhorn",
            "relieff",
        }:
            raise ValueError(f"Invalid methods: {self.methods}")
        if set(self.models) - {"svm", "knn", "rf"}:
            raise ValueError(f"Invalid models: {self.models}")
        if any(type(m) is not int or m <= 0 for m in self.top_m):
            raise ValueError("Each two_step budget must be a positive integer")
        if any(type(f) is not int or f < 2 for f in (self.outer_folds, self.inner_folds)):
            raise ValueError("Both fold counts must be integers >= 2")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if type(self.n_jobs) is not int or self.n_jobs == 0:
            raise ValueError("n_jobs must be a nonzero integer")
        if self.two_step_sizes not in ("exact", "up_to") or self.baseline_sizes not in (
            "exact",
            "up_to",
        ):
            raise ValueError("Subset sizes must be exact or up_to")
        if type(self.chunk_size) is not int or self.chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if self.distance_scaling not in ("training", "none"):
            raise ValueError("distance_scaling must be training or none")
        _validate_geometry(self.tol, self.backend)

    @property
    def needs_inner(self) -> bool:
        return bool({"two_step", "wrapper"}.intersection(self.methods))

    def screen(self, method: str) -> tuple[Method, Sizes]:
        """Several study arms may use the same ranking within an outer fold."""
        if method == "ch":
            return "ch", "exact"
        if method == "ch_all":
            return "ch", "up_to"
        if method == "two_step":
            return "ch", self.two_step_sizes
        if method in ("mmd", "sinkhorn", "relieff"):
            return method, self.baseline_sizes
        raise ValueError(f"No screen for {method!r}")

    def workload(self, data: Dataset) -> dict:
        """Counts include shared screening and cached prefixes across m values."""
        d = len(data.names)
        exact = subset_count(d, self.k)
        full = subset_count(d, self.k, "up_to")
        rankings = {}
        inner_candidates = 0
        final_fits = 0
        for method in self.methods:
            if method == "wrapper":
                inner_candidates += full if self.baseline_sizes == "up_to" else exact
            elif method != "all_features":
                score, sizes = self.screen(method)
                n = exact if sizes == "exact" else full
                rankings[f"{score}_{sizes}"] = n
                if method == "two_step":
                    if max(self.top_m) > n:
                        raise ValueError(f"top_m exceeds the {n} available candidates")
                    inner_candidates += max(self.top_m)
            final_fits += len(self.top_m) if method == "two_step" else 1
        if "ch_up_to" in rankings and "ch_exact" in rankings:
            del rankings["ch_exact"]
        repeats = len(self.models) * self.outer_folds
        return {
            "rows": len(data.y),
            "features": d,
            "classes": len(np.unique(data.y)),
            "grouped": data.groups is not None,
            "ranked_subsets_per_outer_fold": rankings,
            "inner_model_fits": inner_candidates * self.inner_folds * repeats,
            "final_model_fits": final_fits * repeats,
        }


@dataclass(frozen=True)
class Fold:
    """All indices, including inner split indices, refer to original rows."""

    outer: Split
    inner: tuple[Split, ...]


def plan_folds(data: Dataset, study: Study) -> list[Fold]:
    study.workload(data)
    outer = stratified_splits(data.y, study.outer_folds, study.seed, data.groups)
    folds = []
    for split in outer:
        idx = split.train
        inner = []
        if study.needs_inner:
            groups = None if data.groups is None else data.groups[idx]
            for part in stratified_splits(data.y[idx], study.inner_folds, study.seed, groups):
                inner.append(Split(idx[part.train], idx[part.test]))
        if "knn" in study.models and min(len(p.train) for p in [split, *inner]) < 5:
            raise ValueError("KNN needs at least five training rows per fit")
        folds.append(Fold(split, tuple(inner)))
    return folds


def read_config(path: Path | str) -> tuple[Dataset, Study]:
    """Parse strict TOML; relative input paths are relative to this file."""
    path = Path(path)
    with path.open("rb") as handle:
        config = tomllib.load(handle)
    if "data" not in config or set(config) - {"data", "study", "filters", "signal"}:
        raise ValueError("Expected [data] with optional [study], [filters], [signal]")
    try:
        options: dict[str, Any] = {"bandwidth": "matrix", **config.get("filters", {})}
        if options.get("sample_cap") == "none":
            options["sample_cap"] = None
        study = Study(**config.get("study", {}), filters=FilterSettings(**options))
        signal = SignalTransform(**config["signal"]) if "signal" in config else None
        data = load_dataset(base=path.parent, seed=study.seed, signal=signal, **config["data"])
    except TypeError as exc:
        raise ValueError(f"Invalid configuration: {exc}") from exc
    return data, study
