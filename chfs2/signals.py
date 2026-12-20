"""Optional raw-signal workflow. All augmentation happens after splitting."""

from dataclasses import dataclass
from itertools import combinations, permutations
from typing import Literal

import numpy as np

from .geometry import Matrix
from .pitchcatch import cross_indices, gram_features


@dataclass(frozen=True)
class SignalTransform:
    """Wavelet singular-value energies, one feature vector per time series."""

    scales: int = 40
    wavelet: str = "morl"
    mixup: Literal["none", "unique", "ordered", "cross"] = "none"
    max_augmented: int = 100_000

    def __post_init__(self):
        if type(self.scales) is not int or self.scales < 1:
            raise ValueError("scales must be a positive integer")
        if self.mixup not in ("none", "unique", "ordered", "cross"):
            raise ValueError("mixup must be none, unique, ordered or cross")
        if type(self.max_augmented) is not int or self.max_augmented < 0:
            raise ValueError("max_augmented must be a nonnegative integer")

    def extract(self, signals: Matrix) -> Matrix:
        if signals.shape[1] < self.scales:
            raise ValueError("Number of scales exceeds signal length")
        if self.wavelet == "ricker":
            return gram_features(signals, self.scales)
        try:
            import pywt
        except ImportError as exc:
            raise ImportError("For raw signals install convex-feature-select[signal]") from exc

        result = np.empty((len(signals), self.scales))
        for start in range(0, len(signals), 64):
            block = signals[start : start + 64]
            coefficients, _ = pywt.cwt(block, np.arange(1, self.scales + 1), self.wavelet, axis=-1)
            singular = np.linalg.svd(coefficients.transpose(1, 0, 2), compute_uv=False)
            # Clip at the floating-point floor to make zero-energy modes finite.
            result[start : start + 64] = 2 * np.log(
                np.maximum(singular, np.sqrt(np.finfo(float).tiny))
            )
        return result

    def training(self, signals: Matrix, labels: np.ndarray) -> tuple[Matrix, np.ndarray]:
        """Only pass real training rows here. Never mix validation or test signals."""
        if self.mixup == "none":
            return self.extract(signals), labels
        if self.mixup == "cross":
            a, b = cross_indices(labels, self.max_augmented)
            if self.wavelet == "ricker":
                return gram_features(signals, self.scales, (a, b)), labels[a]
            return self.extract(0.5 * signals[a] + 0.5 * signals[b]), labels[a]
        classes, counts = np.unique(labels, return_counts=True)
        divisor = 1 if self.mixup == "ordered" else 2
        total = int(np.sum(counts * (counts - 1)) // divisor)
        if total > self.max_augmented:
            raise ValueError(f"Mixup would create {total} rows, above max_augmented")
        make_pairs = permutations if self.mixup == "ordered" else combinations
        pairs = [p for cls in classes for p in make_pairs(np.flatnonzero(labels == cls), 2)]
        if not pairs:
            return self.extract(signals), labels
        a, b = np.asarray(pairs).T
        combined = np.vstack([signals, 0.5 * signals[a] + 0.5 * signals[b]])
        return self.extract(combined), np.concatenate([labels, labels[a]])
