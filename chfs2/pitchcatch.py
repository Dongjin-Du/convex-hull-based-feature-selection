"""Raw SHM measurements, pulse averaging, and the original Ricker/Gram spectrum."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import Matrix

# Baseline files were enumerated explicitly in Make_SHM_CSV.ipynb.
THREE_COLUMN = (367, 368, 369, 371, 372, 374, 375, 376, 378, 379)
TWO_COLUMN = (382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 397, 398)


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    threshold: float = 0.03
    refractory: int = 200

    def __post_init__(self):
        if not 0 <= self.start < self.end or self.refractory < 1 or not np.isfinite(self.threshold):
            raise ValueError("Invalid signal window, threshold or refractory interval")

    def mean_signal(self, trigger: Matrix, response: Matrix) -> tuple[Matrix, int]:
        """Retain the first above-threshold sample in each refractory period."""
        if trigger.ndim != 1 or response.shape != trigger.shape:
            raise ValueError("Expected aligned trigger and response vectors")
        if not np.isfinite(trigger).all() or not np.isfinite(response).all():
            raise ValueError("Non-finite oscilloscope measurement")
        hits = np.flatnonzero(trigger > self.threshold)
        starts = []
        cursor = 0
        while cursor < len(hits):
            start = int(hits[cursor])
            if start + self.end > len(response):
                break  # Incomplete windows must never contribute zeros to the average.
            starts.append(start)
            cursor = int(hits.searchsorted(start + self.refractory))
        if not starts:
            raise ValueError("No complete pulse window. Check trigger column and threshold")
        windows = response[np.asarray(starts)[:, None] + np.arange(self.start, self.end)]
        return windows.mean(axis=0), len(starts)


def _measurements(root: Path, original_ott: bool):
    for label, kind in enumerate(("OTT", "OBO", "TBO")):
        candidates = [root / kind, root / ("from HBM" if label == 0 else "from HBM2") / kind]
        found = [p for p in candidates if p.is_dir()]
        if len(found) != 1:
            raise ValueError(f"Expected one {kind} folder under {root}")
        paths = sorted(p for p in found[0].iterdir() if p.is_file() and p.suffix.lower() == ".csv")
        if not paths:
            raise ValueError(f"Empty measurement folder: {found[0]}")
        if label == 0 and original_ott:
            for number in THREE_COLUMN + TWO_COLUMN:
                matches = [p for p in paths if p.stem.split()[0] == str(number)]
                if len(matches) != 1:
                    raise ValueError(f"Expected one OTT file starting with {number} in {found[0]}")
                yield label, matches[0], int(number in THREE_COLUMN)
        else:
            for p in paths:
                yield label, p, None if label == 0 else 0


def prepare_signals(
    root: Path | str,
    out: Path | str,
    *,
    original_ott: bool = True,
    baseline: Window = Window(430, 520),
    damaged: Window = Window(410, 500),
    header: bool = True,
) -> Path:
    """Write one mean trace per source file, before any pairing or feature selection."""
    root, out = Path(root), Path(out)
    width = baseline.end - baseline.start
    if width != damaged.end - damaged.start:
        raise ValueError("All windows must have identical length")
    traces, metadata = [], []
    for label, path, offset in _measurements(root, original_ott):
        try:
            with path.open(encoding="utf-8-sig", newline="") as file:
                reader = csv.reader(file)
                if header:
                    next(reader, None)
                first = next(reader, [])
            if offset is None:
                offset = int(len(first) >= 3)
            channels = np.loadtxt(
                path,
                delimiter=",",
                usecols=(offset, offset + 1),
                skiprows=int(header),
                ndmin=2,
                encoding="utf-8-sig",
            )
            window = damaged if label else baseline
            mean, count = window.mean_signal(*channels.T)
        except (ValueError, IndexError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
        traces.append([*mean, label])
        metadata.append(
            [
                len(traces) - 1,
                path.relative_to(root).as_posix(),
                label,
                count,
                offset,
                offset + 1,
                window.start,
                window.end,
                window.threshold,
                window.refractory,
            ]
        )
    out.mkdir(parents=True, exist_ok=False)
    with (out / "sources.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "row",
                "file",
                "label",
                "pulses",
                "trigger",
                "response",
                "start",
                "end",
                "threshold",
                "refractory",
            ]
        )
        writer.writerows(metadata)
    path = out / "signals.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([*(f"t{i}" for i in range(width)), "label"])
        writer.writerows(traces)
    return path


def ricker_cwt(signals: Matrix, scales: int) -> Matrix:
    """Reproduce the original finite Ricker filters and descending scale order."""
    length = signals.shape[1]
    result = np.empty((len(signals), scales, length))
    for a in range(1, scales + 1):
        size = min(10 * a, length)
        t = np.arange(size) - (size - 1) / 2
        z = t**2 / a**2
        kernel = 2 / (np.sqrt(3 * a) * np.pi**0.25) * (1 - z) * np.exp(-(t**2) / (2 * a**2))
        for j, row in enumerate(signals):
            result[j, scales - a] = np.convolve(row, kernel[::-1], mode="same")
    return result


def cross_indices(labels: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
    """Cartesian products within each class, including self and reversed pairs."""
    classes, counts = np.unique(labels, return_counts=True)
    if int(counts @ counts) > limit:
        raise ValueError("Number of cross-pairs exceeds max_augmented")
    rows = [np.flatnonzero(labels == value) for value in classes]
    return (
        np.concatenate([np.repeat(idx, len(idx)) for idx in rows]),
        np.concatenate([np.tile(idx, len(idx)) for idx in rows]),
    )


def gram_features(signals: Matrix, scales: int, pairs=None, *, historical: bool = False) -> Matrix:
    """Compute each CWT once. The symmetric solver returns ascending eigenvalues."""
    coeff = ricker_cwt(signals, scales)
    if pairs is None:
        a = b = np.arange(len(signals))
    else:
        a, b = pairs
    result = np.empty((len(a), scales))
    for start in range(0, len(a), 64):
        batch = slice(start, start + 64)
        averaged = (coeff[a[batch]] + coeff[b[batch]]) / 2
        gram = averaged @ averaged.transpose(0, 2, 1)
        if historical:
            result[batch] = np.sort(np.linalg.eig(gram)[0].real, axis=1)
        else:
            result[batch] = np.linalg.eigvalsh(gram)
    return result


def export_cross_table(
    signals_csv: Path | str, destination: Path | str, *, scales: int = 40, max_rows: int = 100_000
) -> Path:
    """Historical table for inspection only. Parentage is stored separately."""
    from .data import load_csv

    data = load_csv(signals_csv, target="label")
    if not 1 <= scales <= data.X.shape[1]:
        raise ValueError("Invalid number of scales")
    a, b = cross_indices(data.y, max_rows)
    features = gram_features(data.X, scales, (a, b), historical=True)
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    table = dest / "shm_pitchcatch.csv"
    with table.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([*(f"f{i}" for i in range(scales)), "label"])
        writer.writerows(
            [*row, label] for row, label in zip(features.tolist(), data.y[a], strict=True)
        )
    np.savetxt(
        dest / "parents.csv",
        np.column_stack([a, b]),
        fmt="%d",
        delimiter=",",
        header="source_row_a,source_row_b",
        comments="",
    )
    return table
