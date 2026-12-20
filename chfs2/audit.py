"""Portable run records, fold-level checkpoints and derived summaries."""

import hashlib
import json
import platform
from collections import defaultdict
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .data import Dataset
from .protocol import Fold, Study
from .search import Subset


@dataclass(frozen=True)
class Result:
    fold: int
    method: str
    model: str
    top_m: int | None
    features: Subset
    names: tuple[str, ...]
    validation_accuracy: float | None
    test_accuracy: float
    screen_seconds: float
    validation_seconds: float
    final_seconds: float


def encode(record) -> str:
    return json.dumps(record, allow_nan=False, ensure_ascii=False, sort_keys=True)


def write_json(path: Path, record) -> None:
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2))
        f.write("\n")
    Path(f.name).replace(path)


def _indices(split) -> dict:
    return {"train": split.train.tolist(), "test": split.test.tolist()}


def manifest(data: Dataset, study: Study, folds: list[Fold]) -> dict:
    """Resume only with identical input, assignments, settings, code and dependencies."""
    packages = ["numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl"]
    if data.signal and data.signal.wavelet != "ricker":
        packages.append("PyWavelets")
    if "relieff" in study.methods and study.filters.relief_backend == "skrebate":
        packages.append("skrebate")
    if "sinkhorn" in study.methods and study.filters.sinkhorn_backend == "pot":
        packages.append("POT")
    digest = hashlib.sha256()
    for src in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(src.name.encode())
        digest.update(src.read_bytes())
    return {
        "schema": 2,
        "source": data.source,
        "source_sha256": digest.hexdigest(),
        "data_sha256": data.fingerprint(),
        "features": data.names,
        "classes": np.unique(data.y).tolist(),
        "study": asdict(study),
        "signal": asdict(data.signal) if data.signal else None,
        "workload": study.workload(data),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {name: version(name) for name in packages},
        "splits": [
            {"outer": _indices(f.outer), "inner": [_indices(s) for s in f.inner]} for f in folds
        ],
    }


def init_run(folder: Path, info: dict, resume: bool) -> None:
    path = folder / "manifest.json"
    if resume:
        previous = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        # Batch size affects checkpoint frequency, never the candidate order.
        if "study" in previous:
            previous["study"]["chunk_size"] = info["study"]["chunk_size"]
        if encode(previous) != encode(info):
            raise ValueError("No matching run manifest. Use a new output directory.")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        write_json(path, info)


def _stats(values) -> dict:
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}


def summarize(records: list[dict], names: tuple[str, ...]) -> list[dict]:
    grouped = defaultdict(list)
    for row in records:
        grouped[(row["method"], row["model"], row["top_m"])].append(row)
    summary = []
    for (method, model, m), rows in grouped.items():
        counts = np.zeros(len(names), dtype=int)
        for row in rows:
            counts[list(row["features"])] += 1
        summary.append(
            {
                "method": method,
                "model": model,
                "top_m": m,
                "outer_folds": len(rows),
                "test_accuracy": _stats([r["test_accuracy"] for r in rows]),
                "selection_seconds": _stats(
                    [r["screen_seconds"] + r["validation_seconds"] for r in rows]
                ),
                "final_seconds": _stats([r["final_seconds"] for r in rows]),
                "selection_frequency": dict(zip(names, (counts / len(rows)).tolist(), strict=True)),
            }
        )
    return summary
