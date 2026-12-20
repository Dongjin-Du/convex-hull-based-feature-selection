"""Synthetic studies S1 and S3. S2 uses the common scaling engine."""

from math import comb
from pathlib import Path

import numpy as np

from .checkpoints import read
from .data import Dataset, synthetic
from .experiment import run_study
from .protocol import Study
from .report import write_csv
from .search import rank_subsets

KINDS = {"moons": "moons_nonconvex", "blobs": "blobs_convex"}


def geometry_record(data: Dataset, seed: int, label: str) -> dict:
    """Report ties explicitly because the informative pair comes first lexicographically."""
    ranking = rank_subsets(data.X, data.y, 2)
    top = ranking[0]
    ties = [r.features for r in ranking if r.score == top.score]
    return dict(
        seed=seed,
        dataset=label,
        top1_subset=str(top.features),
        true_recovered=top.features == (0, 1),
        max_dch=top.score,
        median_dch=float(np.median([r.score for r in ranking])),
        n_tied=len(ties),
        recovery_uniform_tie=float((0, 1) in ties) / len(ties),
    )


def study_geometry(
    out: Path | str = "synthetic_results", *, n_seeds: int = 10, **geometry
) -> list[dict]:
    if n_seeds < 1:
        raise ValueError("n_seeds must be positive")
    rows = [
        geometry_record(synthetic(kind, seed=seed, **geometry), seed, label)
        for seed in range(n_seeds)
        for kind, label in KINDS.items()
    ]
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "S1_geometry.csv", rows)
    return rows


def study_pipeline(
    out: Path | str = "synthetic_results",
    *,
    m_grid=(5, 10, 20),
    data_seeds=(0,),
    models=("svm", "rf", "knn"),
    outer_folds=5,
    inner_folds=4,
    seed=42,
    k=2,
    **geometry,
) -> list[dict]:
    """Use a single ranked prefix up to m=C(d,k) for the exhaustive reference."""
    folder = Path(out)
    records = []
    for data_seed in data_seeds:
        for kind, label in KINDS.items():
            data = synthetic(kind, seed=data_seed, **geometry)
            count = comb(len(data.names), k)
            study = Study(
                k=k,
                methods=("ch", "two_step", "all_features"),
                models=models,
                top_m=tuple(dict.fromkeys((*m_grid, count))),
                seed=seed,
                outer_folds=outer_folds,
                inner_folds=inner_folds,
            )
            cache = folder / f"s3_{kind}_seed{data_seed}"
            run_study(data, study, cache, resume=cache.exists())
            for fold in range(outer_folds):
                values = read(cache / f"fold_{fold + 1:02d}" / "selections.json")
                row = {"dataset": label, "data_seed": data_seed, "fold": fold}
                for item in values:
                    m = item["top_m"]
                    name = item["model"]
                    cols = tuple(item["features"])
                    if item["method"] == "ch":
                        tag = "single"
                        row.update(top1_subset=str(cols), top1_is_true=cols == (0, 1))
                    elif item["method"] == "all_features":
                        tag = "allfeat"
                    else:
                        tag = "wrapper" if m == count else f"m{m}"
                        row[f"{tag}_{name}_subset"] = str(cols)
                    row[f"{tag}_{name}"] = item["test_accuracy"]
                records.append(row)
    if not records:
        raise ValueError("Specify at least one data seed")
    write_csv(folder / "S3_pipeline.csv", records)
    return records
