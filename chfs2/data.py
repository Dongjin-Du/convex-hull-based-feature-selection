"""Local data and an explicitly requested OpenML source."""

import csv
import gzip
import hashlib
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import fetch_openml, load_breast_cancer, load_wine
from sklearn.utils.validation import check_consistent_length

from .geometry import Matrix, labeled
from .signals import SignalTransform
from .validation import Partition, Split


@dataclass(frozen=True)
class Dataset:
    X: Matrix
    y: np.ndarray
    names: tuple[str, ...]
    groups: np.ndarray | None = None
    signal: SignalTransform | None = None
    source: str = "array"

    def __post_init__(self):
        X, y = labeled(self.X, self.y)
        object.__setattr__(self, "X", X)
        object.__setattr__(self, "y", y)
        if self.signal and X.shape[1] < self.signal.scales:
            raise ValueError("Too few raw time columns for requested scales")
        expected = self.signal.scales if self.signal else X.shape[1]
        if len(self.names) != expected or len(set(self.names)) != expected:
            raise ValueError("Need one unique name per output feature")
        if self.groups is not None:
            check_consistent_length(self.groups, y)
            groups = np.asarray(self.groups)
            if groups.ndim != 1:
                raise ValueError("groups must be one-dimensional")
            object.__setattr__(self, "groups", groups)

    def partition(self, split: Split) -> Partition:
        part = Partition.take(self.X, self.y, split)
        if not self.signal:
            return part
        train, labels = self.signal.training(part.X_train, part.y_train)
        return Partition(train, labels, self.signal.extract(part.X_eval), part.y_eval)

    def fingerprint(self) -> str:
        """Include row order, names, labels, groups and raw features in the run identity."""
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(self.X, dtype="<f8").tobytes())
        for sequence in [self.X.shape, self.names, self.y, self.groups]:
            digest.update(
                repr(None if sequence is None else np.asarray(sequence).tolist()).encode()
            )
            digest.update(b"\0")
        return digest.hexdigest()


def synthetic(
    kind: str,
    *,
    per_class: int = 200,
    noise_features: int = 8,
    seed: int = 0,
    n_classes: int = 3,
    noise: float = 0.08,
    radius: float = 2.0,
    spacing: float = 1.0,
    separation: float = 4.0,
) -> Dataset:
    """Matched interlocking arcs and Gaussian controls from synthetic_studies.py."""
    if any(type(n) is not int or n < 2 for n in (per_class, n_classes)):
        raise ValueError("Require per_class >= 2 and n_classes >= 2")
    if type(noise_features) is not int or noise_features < 0:
        raise ValueError("noise_features must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(n_classes), per_class)
    if kind == "blobs":
        theta = np.linspace(0, 2 * np.pi, n_classes, endpoint=False)
        centers = np.column_stack((np.cos(theta), np.sin(theta))) * separation / 2
        location = np.repeat(centers, per_class, axis=0)
        X = rng.normal(location, 0.6)
    elif kind == "moons":
        t = np.tile(np.linspace(0, np.pi, per_class), n_classes)
        x = radius * np.cos(t) + y * spacing
        height = radius * np.sin(t)
        z = np.where(y % 2 == 0, height, -height + radius / 2)
        X = np.column_stack((x, z)) + rng.normal(0, noise, (len(y), 2))
    else:
        raise ValueError("Synthetic kind must be blobs or moons")
    extra = rng.normal(size=(len(y), noise_features))
    names = ("x", "y", *(f"noise_{i + 1}" for i in range(noise_features)))
    return Dataset(np.column_stack([X, extra]), y, names, source=f"{kind}:seed={seed}")


def gen_waveform(n: int = 5000, seed: int = 42) -> tuple[Matrix, np.ndarray]:
    """Breiman generator used by the source as an alternative to OpenML."""
    rng = np.random.default_rng(seed)
    peaks = np.maximum(6 - np.abs(np.arange(1, 22) - np.array([[11], [7], [15]])), 0)
    y = rng.integers(0, 3, n)
    u = rng.uniform(0, 1, (n, 1))
    left, right = np.array([[0, 1], [0, 2], [1, 2]])[y].T
    base = u * peaks[left] + (1 - u) * peaks[right]
    return np.column_stack([base + rng.normal(size=(n, 21)), rng.normal(size=(n, 19))]), y


def load_npz(path: Path) -> Dataset:
    """Read the original cache/<dataset>.npz without enabling pickle."""
    with np.load(path, allow_pickle=False) as z:
        if not {"X", "y"}.issubset(z.files):
            raise ValueError(f"Expected X and y in {path}")
        X, y = z["X"], z["y"]
        source = str(z["source"].item()) if "source" in z else "unknown"
        names = (
            tuple(map(str, z["names"]))
            if "names" in z
            else tuple(f"x{i}" for i in range(X.shape[1]))
        )
        groups = z.get("groups", None)
    return Dataset(X, y, names, groups, source=f"npz:{path.name}:{source}")


def save_npz(data: Dataset, path: Path | str) -> None:
    if data.signal:
        raise ValueError("Cache raw signal data as CSV to preserve the transformation protocol")
    arrays: dict[str, Any] = dict(
        X=data.X, y=data.y, names=np.asarray(data.names), source=np.asarray(data.source)
    )
    if data.groups is not None:
        arrays["groups"] = data.groups
    if any(arr.dtype.hasobject for arr in arrays.values()):
        raise ValueError("Object arrays cannot be cached. Convert labels to strings first")
    with Path(path).open("xb") as file:
        np.savez_compressed(file, **arrays)


def _column(key: int | str, names: list[str]) -> int:
    if isinstance(key, str) and key in names:
        return names.index(key)
    if type(key) is int and -len(names) <= key < len(names):
        return key % len(names)
    raise ValueError(f"Invalid column {key!r}")


def load_csv(
    path: Path | str,
    *,
    header: bool = True,
    target: str | int = -1,
    group: str | int | None = None,
    drop: tuple[str | int, ...] = (),
    delimiter: str = ",",
    signal: SignalTransform | None = None,
) -> Dataset:
    """Read a local delimited file. Labels and group IDs are preserved as strings."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    if type(header) is not bool or len(delimiter) != 1 or not isinstance(drop, (tuple, list)):
        raise ValueError("Check header, delimiter and drop settings")
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        rows = [[v.strip() for v in r] for r in csv.reader(handle, delimiter=delimiter) if r]
    if not rows:
        raise ValueError(f"Empty file: {path}")
    names = rows.pop(0) if header else [f"x{i}" for i in range(len(rows[0]))]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("CSV column names must be unique and nonempty")
    if not rows or any(len(row) != len(names) for row in rows):
        raise ValueError("CSV must have data and a consistent number of columns")
    y_col = _column(target, names)
    g_col = None if group is None else _column(group, names)
    excluded = {_column(col, names) for col in drop}
    if y_col == g_col or y_col in excluded or g_col in excluded:
        raise ValueError("target, group and drop columns must be disjoint")
    features = [i for i in range(len(names)) if i not in excluded | {y_col, g_col}]
    if not features:
        raise ValueError("No feature columns remain")
    if any(not row[y_col] or (g_col is not None and not row[g_col]) for row in rows):
        raise ValueError("Missing target or group ID")
    try:
        X = np.array([[row[i] for i in features] for row in rows], dtype=np.float64)
    except ValueError as exc:
        raise ValueError("Expected numeric features. Check target, header, group and drop") from exc
    y = np.array([row[y_col] for row in rows])
    groups = None if g_col is None else np.array([r[g_col] for r in rows])
    columns = tuple(names[i] for i in features)
    if signal:
        columns = tuple(
            f"f{i}" if signal.wavelet == "ricker" else f"log_energy_{i + 1}"
            for i in range(signal.scales)
        )
    return Dataset(X, y, columns, groups, signal, source=f"csv:{path.name}")


def load_dataset(
    kind: str, *, base: Path, seed: int, signal: SignalTransform | None = None, **options
) -> Dataset:
    if kind == "csv":
        if "path" not in options:
            raise ValueError("CSV input needs data.path")
        return load_csv(base / options.pop("path"), signal=signal, **options)
    if signal:
        raise ValueError("Raw signal processing requires CSV data")
    if kind in ("breast_cancer", "wine") and not options:
        bunch = load_breast_cancer() if kind == "breast_cancer" else load_wine()
        return Dataset(
            bunch.data, bunch.target, tuple(map(str, bunch.feature_names)), source=f"sklearn:{kind}"
        )
    if kind in ("moons", "blobs"):
        return synthetic(kind, seed=options.pop("data_seed", seed), **options)
    if kind == "npz" and set(options) == {"path"}:
        return load_npz(base / options["path"])
    if kind == "waveform_generator" and set(options) <= {"n", "data_seed"}:
        data_seed = options.get("data_seed", 42)
        X, y = gen_waveform(options.get("n", 5000), data_seed)
        return Dataset(
            X, y, tuple(f"x{i}" for i in range(40)), source=f"generator:seed={data_seed}"
        )
    if kind in ("openml", "waveform5000") and set(options) <= {"name", "version"}:
        name = options.get("name", "waveform-5000")
        version = options.get("version", 1)
        if kind == "waveform5000" and (name != "waveform-5000" or version != 1):
            raise ValueError("Use kind=openml for a different dataset or version")
        dataset = fetch_openml(name=name, version=version, as_frame=False, parser="auto")
        _, labels = np.unique(dataset.target, return_inverse=True)
        return Dataset(
            dataset.data,
            labels,
            tuple(map(str, dataset.feature_names)),
            source=f"openml:{name}:v{version}",
        )
    if kind in ("robot", "shm_pitchcatch") and set(options) <= {"path"}:
        robot = kind == "robot"
        if not robot:
            warnings.warn(
                "Historical SHM rows may share source signals. Use raw traces with "
                "training-fold pairing for independent evaluation.",
                UserWarning,
                stacklevel=2,
            )
        path = base / options.get(
            "path", "sensor_readings_24.data" if robot else "shm_pitchcatch.csv"
        )
        raw = load_csv(path, header=not robot, target=-1 if robot else "label")
        expected = 24 if robot else 40
        if raw.X.shape[1] != expected:
            raise ValueError(f"Expected {expected} feature columns for {kind}")
        labels = np.unique(raw.y, return_inverse=True)[1] if robot else raw.y.astype(int)
        return Dataset(raw.X, labels, raw.names, source=f"{kind}:{path.name}")
    raise ValueError(f"Unsupported data.kind or unexpected options for {kind!r}")
