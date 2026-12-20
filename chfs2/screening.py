"""Training-only ranking, shared size-k scores, and separately measured T1/T2."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .audit import encode, write_json
from .checkpoints import batches, read
from .geometry import unit_box
from .protocol import Study
from .search import Candidate, Method, Scorer, Sizes, score_candidates, subsets


def _rank(
    folder: Path, method: Method, sizes: Sizes, values: list[Candidate], seconds: float, limit: int
):
    values.sort(key=Candidate.sort_key)
    with (folder / f"ranking_{method}_{sizes}.jsonl").open("w", encoding="utf-8") as file:
        for row in values:
            file.write(encode(asdict(row)) + "\n")
    return {"seconds": seconds, "prefix": [list(item.features) for item in values[:limit]]}


def screen(train: np.ndarray, labels: np.ndarray, study: Study, folder: Path, method: Method):
    """Return prefixes indexed by size policy. Full rankings stay on disk."""
    descriptor = folder / f"screen_{method}.json"
    if descriptor.exists():
        return read(descriptor)
    start = perf_counter()
    X = unit_box(train) if method != "ch" and study.distance_scaling == "training" else train
    scorer = Scorer(X, labels, method, study.filters, study.seed, study.tol, study.backend)
    setup = perf_counter() - start
    if method == "relieff":
        write_json(
            folder / "relieff_weights.json",
            {
                "weights": scorer.weights.tolist(),
                "neighbors": scorer.neighbors,
                "fit_seconds": setup,
            },
        )
    elif method in ("mmd", "sinkhorn"):
        write_json(folder / "sample_rows.json", [r.tolist() for r in scorer.rows])

    def evaluate(cols):
        return [asdict(r) for r in score_candidates(scorer, iter(cols), study.n_jobs)]

    def series(name, k, sizes):
        values = []
        elapsed = 0.0
        stream = subsets(X.shape[1], k, sizes)
        for rows, duration in batches(folder, name, stream, study.chunk_size, evaluate):
            values.extend(
                Candidate(tuple(r["features"]), r["score"], tuple(r["parameters"])) for r in rows
            )
            elapsed += duration
        return values, elapsed

    result = {}
    if method == "ch":
        policies = {study.screen(m)[1] for m in study.methods if m in ("ch", "ch_all", "two_step")}
        lower, t1 = [], 0.0
        if "up_to" in policies and study.k > 1:
            lower, t1 = series("ch_lower", study.k - 1, "up_to")
        exact, t2 = series("ch_exact", study.k, "exact")
        t2 += setup
        limit = max(study.top_m) if "two_step" in study.methods else 1
        result["exact"] = _rank(folder, method, "exact", exact, t2, limit)
        if "up_to" in policies:
            result["up_to"] = _rank(folder, method, "up_to", lower + exact, t1 + t2, limit)
        write_json(
            folder / "dch_times.json",
            {
                "T1_sizes_1_to_km1_s": t1 if "up_to" in policies else None,
                "T2_size_k_s": t2,
                "time_A_untuned_s": t1 + t2 if "up_to" in policies else None,
                "time_B_tuned_s": t2,
            },
        )
    else:
        ranked, elapsed = series(method, study.k, study.baseline_sizes)
        result[study.baseline_sizes] = _rank(
            folder, method, study.baseline_sizes, ranked, elapsed + setup, 1
        )
    write_json(descriptor, result)
    return result
