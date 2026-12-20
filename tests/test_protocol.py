import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from chfs2 import CHFSSelector, classifier
from chfs2.cli import main
from chfs2.data import Dataset, load_csv, synthetic
from chfs2.experiment import _run_fold, run_study
from chfs2.protocol import Study, plan_folds, read_config

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]


def test_all_methods_paired_and_prefix_reuse(tmp_path):
    data = synthetic("moons", per_class=16, noise_features=1)
    study = Study(
        k=2,
        methods=("ch", "ch_all", "two_step", "mmd", "relieff", "sinkhorn", "wrapper"),
        models=("svm",),
        top_m=(1, 3),
        baseline_sizes="up_to",
        outer_folds=2,
        inner_folds=2,
    )
    out = tmp_path / "run"
    summary = run_study(data, study, out)
    assert len(summary) == 8
    assert read(out / "summary.json") == summary
    assert study.workload(data)["inner_model_fits"] == (3 + 6) * 2 * 2
    manifest = read(out / "manifest.json")
    assert len(manifest["splits"]) == 2
    for number, split in enumerate(manifest["splits"], start=1):
        folder = out / f"fold_{number:02d}"
        train, test = split["outer"]["train"], split["outer"]["test"]
        assert not set(train) & set(test)
        for inner in split["inner"]:
            assert not set(inner["train"]) & set(inner["test"])
            assert set(inner["train"] + inner["test"]) == set(train)
        for prediction in lines(folder / "predictions.jsonl"):
            assert prediction["rows"] == test
            assert prediction["truth"] == data.y[test].tolist()

        candidates = lines(folder / "ranking_ch_exact.jsonl")
        assert candidates[0] == lines(folder / "ranking_ch_up_to.jsonl")[0]
        assert len(candidates) == 3
        assert len(lines(folder / "inner_wrapper_svm.jsonl")) == 6
        validation = lines(folder / "inner_two_step_svm.jsonl")
        assert [v["features"] for v in validation] == [r["features"] for r in candidates]
        selections = [s for s in read(folder / "selections.json") if s["method"] == "two_step"]
        for s in selections:
            best = max(validation[: s["top_m"]], key=lambda v: v["mean"])
            assert best["features"] == s["features"]
            assert best["mean"] == s["validation_accuracy"]
        fitted = CHFSSelector(k=2, cv=2, top_m=3).fit(data.X[train], data.y[train])
        assert fitted.selected_features_.tolist() == selections[-1]["features"]


@pytest.mark.parametrize("model", ["svm", "knn", "rf"])
def test_models_predict_original_labels(model):
    x = np.arange(30).reshape(15, 2)
    y = np.repeat(["a", "b", "c"], 5)
    assert set(classifier(model).fit(x, y).predict(x)) <= set(y)


def test_outer_test_changes_do_not_change_selection(tmp_path):
    data = synthetic("blobs", per_class=12, noise_features=1)
    study = Study(
        k=1,
        models=("knn",),
        methods=("ch", "two_step", "wrapper"),
        top_m=(2,),
        outer_folds=3,
        inner_folds=2,
    )
    split = plan_folds(data, study)[0]
    altered = replace(data, X=data.X.copy(), y=data.y.copy())
    altered.X[split.outer.test] = 1e9
    altered.y[split.outer.test] = 1
    traces = []
    for i, instance in enumerate((data, altered)):
        folder = tmp_path / str(i)
        folder.mkdir()
        _run_fold(instance, study, split, 1, folder)
        choices = read(folder / "selections.json")
        traces.append(
            (
                lines(folder / "ranking_ch_exact.jsonl"),
                [(row["features"], row["validation_accuracy"]) for row in choices],
            )
        )
    assert traces[0] == traces[1]


def test_checkpoint_interruption_and_identity(tmp_path, monkeypatch):
    from chfs2 import experiment

    data = synthetic("moons", per_class=10, noise_features=1)
    study = Study(k=1, methods=("ch",), models=("svm",), outer_folds=2)
    out = tmp_path / "run"
    calls = []

    def interrupt(*args):
        calls.append(args[3])
        if calls == [1, 2]:
            raise RuntimeError("interrupted")
        return _run_fold(*args)

    monkeypatch.setattr(experiment, "_run_fold", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        run_study(data, study, out)
    assert (out / "fold_01").exists() and not (out / "fold_02").exists()
    with pytest.raises(FileExistsError):
        run_study(data, study, out)
    with pytest.raises(ValueError, match="manifest"):
        run_study(data, replace(study, seed=11), out, resume=True)
    with pytest.raises(ValueError, match="manifest"):
        run_study(replace(data, X=data.X + 1), study, out, resume=True)
    run_study(data, study, out, resume=True)
    assert calls == [1, 2, 2]
    run_study(data, study, out, resume=True)
    assert calls == [1, 2, 2]


def test_csv_headers_and_config_relative_paths(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("id,x,组别,y,label\n001,1,G1,2,a\n002,2,G2,3,b\n", encoding="utf-8")
    config = tmp_path / "test.toml"
    config.write_text(
        '[data]\nkind="csv"\npath="x.csv"\ntarget="label"\ngroup="组别"\ndrop=["id"]\n',
        encoding="utf-8",
    )
    data, _ = read_config(config)
    assert data.names == ("x", "y")
    assert data.groups.tolist() == ["G1", "G2"]
    assert data.y.tolist() == ["a", "b"]
    np.testing.assert_array_equal(data.X, [[1, 2], [2, 3]])
    path.write_text("1,0,red\n2,1,blue\n")
    assert load_csv(path, header=False).y.tolist() == ["red", "blue"]
    path.write_text("1,0,red\n2,1\n")
    with pytest.raises(ValueError, match="columns"):
        load_csv(path, header=False)


def test_groups_are_disjoint_at_both_levels():
    rng = np.random.default_rng(1)
    data = Dataset(
        rng.normal(size=(60, 2)), np.arange(60) % 2, ("a", "b"), groups=np.arange(60) // 2
    )
    study = Study(k=1, top_m=(2,))
    folds = plan_folds(data, study)
    for fold in folds:
        for s in [fold.outer, *fold.inner]:
            assert not set(data.groups[s.train]) & set(data.groups[s.test])


@pytest.mark.parametrize("kind", ["quickstart", "breast_cancer", "comparison"])
def test_offline_plans(kind, capsys):
    assert main(["plan", str(EXAMPLES / f"{kind}.toml")]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["inner_model_fits"] > 0


def test_rank_and_run_cli(tmp_path, capsys):
    config = str(EXAMPLES / "quickstart.toml")
    assert main(["rank", config, "--top", "2"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 2
    out = tmp_path / "run"
    assert main(["run", config, "--out", str(out)]) == 0
    assert (out / "summary.json").is_file()
    assert main(["run", config, "--out", str(out), "--resume"]) == 0


@pytest.mark.parametrize(
    "options",
    [
        dict(models=["bogus"]),
        dict(methods="ch"),
        dict(top_m=[0]),
        dict(inner_folds=1),
        dict(seed=-1),
        dict(n_jobs=0),
    ],
)
def test_invalid_protocol(options):
    with pytest.raises(ValueError):
        Study(**options)


def test_invalid_budget_fails_before_output(tmp_path):
    data = synthetic("moons", per_class=10, noise_features=0)
    with pytest.raises(ValueError, match="top_m"):
        run_study(data, Study(k=2, top_m=(3,)), tmp_path / "run")
    assert not (tmp_path / "run").exists()
