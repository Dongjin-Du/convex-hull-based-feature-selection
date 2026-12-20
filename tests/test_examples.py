from pathlib import Path

import numpy as np
import pytest

from chfs2.experiment import run_study
from chfs2.protocol import plan_folds, read_config

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize(
    ("name", "filename", "width", "classes"),
    [
        ("waveform", "waveform-+noise.data", 40, 3),
        ("robot", "sensor_readings_24.data", 24, 4),
        ("pipe", "pipe.csv", 90, 3),
    ],
)
def test_templates_with_temporary_uci_layouts(tmp_path, name, filename, width, classes):
    (tmp_path / "data").mkdir()
    (tmp_path / "examples").mkdir()
    path = tmp_path / "examples" / f"{name}.toml"
    path.write_bytes((EXAMPLES / path.name).read_bytes())
    X = np.random.default_rng(133).normal(size=(classes * 10, width))
    y = np.arange(len(X)) % classes
    header = ",".join([*(f"t{i}" for i in range(width)), "damage"]) if name == "pipe" else ""
    np.savetxt(
        tmp_path / "data" / filename,
        np.column_stack((X, y)),
        delimiter=",",
        header=header,
        comments="",
    )
    data, study = read_config(path)
    assert len(data.names) == (40 if name == "pipe" else width)
    assert len(plan_folds(data, study)) == 5


def test_signal_workflow_with_temporary_csv(tmp_path):
    pytest.importorskip("pywt")
    config = tmp_path / "signal.toml"
    config.write_text(
        """
[data]
kind = "csv"
path = "test.csv"
header = false
[signal]
scales = 3
mixup = "unique"
[study]
outer_folds = 2
inner_folds = 2
models = ["svm"]
k = 2
top_m = [2]
""",
        encoding="utf-8",
    )
    X = np.random.default_rng(55).normal(size=(24, 12))
    np.savetxt(tmp_path / "test.csv", np.column_stack((X, np.arange(len(X)) % 2)), delimiter=",")
    data, study = read_config(config)
    assert len(run_study(data, study, tmp_path / "run")) == 2
