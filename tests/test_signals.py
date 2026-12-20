import numpy as np
import pytest

from chfs2.data import Dataset
from chfs2.protocol import Study, plan_folds
from chfs2.signals import SignalTransform
from chfs2.validation import Split


@pytest.mark.parametrize("mode,expected", [("none", 6), ("unique", 12), ("ordered", 18)])
def test_mixup_counts_and_unaugmented_holdout(mode, expected):
    pytest.importorskip("pywt")
    transform = SignalTransform(scales=4, mixup=mode)
    x = np.random.default_rng(4).normal(size=(8, 12))
    y = np.arange(8) % 2
    data = Dataset(x, y, ("a", "b", "c", "d"), signal=transform)
    split = Split(np.arange(6), np.array([6, 7]))
    part = data.partition(split)
    assert part.X_train.shape == (expected, 4)
    assert part.X_eval.shape == (2, 4)
    assert np.bincount(part.y_train).tolist() == [expected // 2] * 2
    np.testing.assert_allclose(part.X_eval, transform.extract(x[6:]))
    assert np.isfinite(transform.extract(np.zeros((1, 12)))).all()


def test_inner_augmentation_never_uses_held_out_parents(monkeypatch):
    monkeypatch.setattr(SignalTransform, "extract", lambda self, rows: rows)
    x = np.eye(24)
    data = Dataset(
        x,
        np.arange(24) % 2,
        tuple(map(str, range(24))),
        signal=SignalTransform(scales=24, mixup="ordered"),
    )
    study = Study(k=1, top_m=(2,), outer_folds=3, inner_folds=2)
    for fold in plan_folds(data, study):
        for split in (fold.outer, *fold.inner):
            part = data.partition(split)
            assert not part.X_train[:, split.test].any()
            assert not part.X_train[:, fold.outer.test].any()
            assert len(part.X_eval) == len(split.test)
            for row, label in zip(part.X_train, part.y_train, strict=True):
                assert (data.y[row > 0] == label).all()


def test_mixup_budget():
    with pytest.raises(ValueError, match="max_augmented"):
        SignalTransform(scales=1, mixup="ordered", max_augmented=2).training(
            np.eye(6), np.arange(6) % 2
        )
