import csv
import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from chfs2 import Study, aggregate, delta_ch, run_stage, run_study
from chfs2.baselines import FilterSettings, mmd_squared, relief_weights, sinkhorn_cost
from chfs2.cli import main
from chfs2.data import gen_waveform, load_dataset, load_npz, save_npz, synthetic
from chfs2.figures import plot_features, plot_scaling
from chfs2.pitchcatch import (
    Window,
    cross_indices,
    export_cross_table,
    gram_features,
    prepare_signals,
)
from chfs2.report import OUTPUTS
from chfs2.scaling import Grid, fit_cost, study_scaling
from chfs2.synthetic import study_geometry, study_pipeline


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_source_cross_checks():
    # In the supplied code, Delaunay misses one own-class vertex for these columns.
    data = synthetic("moons", per_class=20, seed=7)
    X = data.X[:, (0, 1, 4)]
    assert delta_ch(X, data.y) == delta_ch(X, data.y, backend="lp") == 0.75
    a, b = data.X[:10, :2], data.X[12:35, :2]
    combined = np.vstack((a, b))
    sig = np.median(cdist(combined, combined)) + 1e-12
    kernel = np.exp(-cdist(combined, combined, "sqeuclidean") / (2 * sig**2))
    np.fill_diagonal(kernel, 0)
    reference = (
        kernel[:10, :10].sum() / 90
        + kernel[10:, 10:].sum() / (23 * 22)
        - 2 * kernel[:10, 10:].mean()
    )
    assert mmd_squared(a, b, matrix=True) == pytest.approx((reference, sig), abs=1e-13)


def test_old_cache_and_data_sources(tmp_path, monkeypatch):
    X, y = gen_waveform(15)
    assert X.shape == (15, 40)
    data = load_dataset("waveform_generator", base=tmp_path, seed=0, n=15)
    np.testing.assert_array_equal(X, data.X)
    np.testing.assert_array_equal(y, data.y)
    path = tmp_path / "cached.npz"
    save_npz(data, path)
    copy = load_npz(path)
    assert data.fingerprint() == copy.fingerprint()
    with pytest.raises(FileExistsError):
        save_npz(data, path)

    def unavailable(**kwargs):
        raise OSError("offline")

    monkeypatch.setattr("chfs2.data.fetch_openml", unavailable)
    with pytest.raises(OSError, match="offline"):
        load_dataset("waveform5000", base=tmp_path, seed=0)
    assert load_dataset("wine", base=tmp_path, seed=42).X.shape == (178, 13)
    assert load_dataset("breast_cancer", base=tmp_path, seed=42).y[0] == 0


def test_signal_preparation_both_layouts_and_pair_order(tmp_path):
    t = np.arange(1100)
    trigger = np.zeros(1100)
    trigger[[0, 1, 540, 1070]] = 0.05  # ignore duplicate and trailing partial pulse
    received = np.sin(t / 10)
    for kind in ("OTT", "OBO", "TBO"):
        folder = tmp_path / kind
        folder.mkdir()
        for i in range(2):
            data = np.column_stack((trigger, received + i))
            if i == 0 and kind == "OTT":
                data = np.column_stack((t, data))
            np.savetxt(folder / f"{i}.csv", data, delimiter=",", header="header", comments="")
    path = prepare_signals(tmp_path, tmp_path / "out", original_ott=False)
    rows = np.loadtxt(path, skiprows=1, delimiter=",")
    assert rows.shape == (6, 91)
    np.testing.assert_allclose(rows[0, :-1], (received[430:520] + received[970:1060]) / 2)
    np.testing.assert_allclose(rows[2, :-1], (received[410:500] + received[950:1040]) / 2)
    assert [r["pulses"] for r in records(path.parent / "sources.csv")] == ["2"] * 6
    table = export_cross_table(path, tmp_path / "cross")
    f = np.loadtxt(table, skiprows=1, delimiter=",")
    assert f.shape == (12, 41)
    np.testing.assert_allclose(f[1], f[2], atol=1e-11)
    np.testing.assert_array_equal(f[:, -1], np.repeat(np.arange(3), 4))
    assert (np.diff(f[:, :40], axis=1) >= 0).all()
    np.testing.assert_allclose(
        f[:, :40], gram_features(rows[:, :-1], 40, cross_indices(rows[:, -1], 12)), atol=1e-10
    )
    with pytest.raises(ValueError, match="No complete"):
        Window(2, 5).mean_signal(np.zeros(7), np.zeros(7))


def test_resumable_ranking_and_wrapper(tmp_path, monkeypatch):
    from chfs2.search import Scorer

    data = synthetic("moons", per_class=12, noise_features=2)
    spec = Study(
        k=2,
        models=("svm",),
        methods=("ch_all", "ch", "two_step", "wrapper"),
        top_m=(2,),
        outer_folds=2,
        inner_folds=2,
        chunk_size=2,
    )
    out = tmp_path / "run"
    seen = []
    orig = Scorer.__call__

    def stop(self, cols):
        if len(seen) == 4 and not stopped[0]:
            stopped[0] = True
            raise RuntimeError("crash")
        seen.append(cols)
        return orig(self, cols)

    stopped = [False]
    monkeypatch.setattr(Scorer, "__call__", stop)
    with pytest.raises(RuntimeError, match="crash"):
        run_stage(data, spec, out, "dch", fold=0)
    assert len(seen) == 4
    spec = replace(spec, chunk_size=3)
    run_stage(data, spec, out, "dch", fold=0)
    assert len(seen) == len(set(seen)) == 10
    run_stage(data, spec, out, "firststep", fold=0)
    run_stage(data, spec, out, "twostep", fold=0)
    assert len(seen) == 10
    assert not (out / "summary.json").exists()
    run_stage(data, spec, out, "exhaustive", fold=0, model="svm")
    assert (out / "fold_01" / "selections.json").exists()
    run_study(data, spec, out, resume=True)
    assert len(seen) == 20
    assert spec.workload(data)["ranked_subsets_per_outer_fold"] == {"ch_up_to": 10}


def test_aggregates_correct_shared_time_and_single_step(tmp_path):
    data = synthetic("blobs", per_class=12, noise_features=1)
    spec = Study(
        k=2,
        methods=("ch_all", "ch", "two_step", "all_features", "wrapper"),
        top_m=(1, 2),
        outer_folds=2,
        inner_folds=2,
        models=("svm", "knn"),
    )
    out = tmp_path / "run"
    run_study(data, spec, out)
    tables = aggregate(out)
    assert all((tables / f"{name}.csv").exists() for name in OUTPUTS)
    assert len(records(tables / f"{OUTPUTS[1]}.csv")) == 6
    for row in records(tables / f"{OUTPUTS[2]}.csv"):
        actual = float(row["total_s"])
        expected = (
            float(row["wrapper_s_svm"]) + float(row["wrapper_s_knn"]) + float(row["shared_s"])
        )
        assert actual == pytest.approx(expected)
        if row["arm"] != "exhaustive":
            assert row["shared_s"] == row["scoring_B_s_svm"]
            assert float(row["shared_s"]) < float(row["scoring_A_s"])
    assert all(r["n_folds"] == "2" for r in records(tables / f"{OUTPUTS[4]}.csv"))


def test_historical_json_only(tmp_path):
    (tmp_path / "folds.json").write_text('{"folds":[{}]}')
    folder = tmp_path / "fold0"
    folder.mkdir()

    def dump(name, obj):
        (folder / name).write_text(json.dumps(obj))

    dump("dch_times.json", dict(time_A_untuned_s=8.0, time_B_tuned_s=3.0))
    dump(
        "twostep.json",
        {
            f"{c}_m10": dict(
                subset="(0, 1)", test_acc=0.8, wrapper_time_s=2.0, scoring_time_B_s=3.0
            )
            for c in ("svm", "rf", "knn")
        },
    )
    out = aggregate(tmp_path)
    assert float(records(out / f"{OUTPUTS[2]}.csv")[0]["total_s"]) == 9
    dump("exhaustive_svm.json", dict(subset="not_a_tuple()", test_acc=0.0, wrapper_time_s=0.0))
    with pytest.raises(ValueError):
        aggregate(tmp_path)


def test_synthetic_studies_tiny(tmp_path):
    assert len(study_geometry(tmp_path, n_seeds=1, per_class=8, noise_features=1)) == 2
    rows = study_pipeline(
        tmp_path,
        m_grid=(1, 2),
        per_class=10,
        noise_features=1,
        models=("svm",),
        outer_folds=2,
        inner_folds=2,
    )
    assert len(rows) == 4
    assert {"wrapper_svm", "single_svm", "m2_svm", "allfeat_svm"} <= rows[0].keys()


def test_measured_curves_and_figures(tmp_path):
    pytest.importorskip("matplotlib")
    grid = Grid(
        n=(10, 12), classes=(2, 3), k=(1, 2), fixed_n=12, fixed_k=2, evaluations=1, features=3
    )
    assert len(study_scaling(tmp_path, grid=grid, geometry_only=True)) == 6
    assert len(study_scaling(tmp_path, grid=grid, settings=FilterSettings(sample_cap=6))) == 24
    assert fit_cost([1, 2, 3], [1, 4, 9])["slope"] == pytest.approx(2.0)
    plot_features(tmp_path, per_class=10)
    plot_scaling(tmp_path / "scaling_raw.csv", tmp_path)
    assert len(list(tmp_path.glob("*.png"))) == 6
    assert len(list(tmp_path.glob("*.pdf"))) == 6


def test_optional_reference_backends():
    pytest.importorskip("skrebate")
    pytest.importorskip("ot")
    a, b = synthetic("blobs", per_class=12, noise_features=1).X[:24].reshape(2, 12, 3)
    cost, eps = sinkhorn_cost(a, b, FilterSettings(sinkhorn_backend="pot"))
    assert cost == pytest.approx(sinkhorn_cost(a, b, FilterSettings())[0], abs=1e-5)
    assert eps == pytest.approx(0.05 * np.median(cdist(a, b)) + 1e-12)
    x = np.vstack((a, b))
    w, k = relief_weights(x, np.repeat([0, 1], 12), 100, "skrebate")
    assert k == 6 and w.shape == (3,)


def test_archived_flags_and_rejection(tmp_path):
    pytest.importorskip("skrebate")
    pytest.importorskip("ot")
    args = ["--dataset", "wine", "--root", str(tmp_path), "--seed", "42"]
    assert main([*args, "--stage", "folds", "--k", "1", "--m", "1,2", "--rowcap", "none"]) == 0
    assert main([*args, "--stage", "dch", "--fold", "0", "--chunk", "5"]) == 0
    with pytest.raises(SystemExit):
        main([*args, "--stage", "dch", "--k", "2"])


def test_source_shm_config_and_membership_boundaries(tmp_path):
    from pathlib import Path

    from chfs2.protocol import plan_folds, read_config

    path = tmp_path / "examples" / "shm.toml"
    path.parent.mkdir()
    path.write_bytes((Path(__file__).resolve().parents[1] / "examples" / path.name).read_bytes())
    folder = tmp_path / "data" / "prepared"
    folder.mkdir(parents=True)
    y = np.repeat(np.arange(3), 10)
    X = np.random.default_rng(4).normal(size=(30, 90))
    np.savetxt(
        folder / "signals.csv",
        np.column_stack((X, y)),
        delimiter=",",
        header=",".join([*(f"t{i}" for i in range(90)), "label"]),
        comments="",
    )
    data, study = read_config(path)
    fold = plan_folds(data, study)[0]
    for split in [fold.outer, *fold.inner]:
        partition = data.partition(split)
        a, b = cross_indices(data.y[split.train], 1000)
        assert partition.X_train.shape == (len(a), 40)
        assert partition.X_eval.shape == (len(split.test), 40)
        assert not np.intersect1d(split.train[np.r_[a, b]], split.test).size
        np.testing.assert_array_equal(partition.y_train, data.y[split.train][a])
        np.testing.assert_allclose(partition.X_eval, gram_features(data.X[split.test], 40))


def test_resume_inner_loop_after_interruption(tmp_path, monkeypatch):
    from chfs2 import experiment

    original = experiment.validate_candidates
    data = synthetic("moons", per_class=8, noise_features=2)
    study = Study(
        k=2, methods=("wrapper",), models=("svm",), outer_folds=2, inner_folds=2, chunk_size=2
    )
    called = []

    def fail_once(cols, inner, estimator):
        if len(called) == 2:
            raise RuntimeError("simulated interruption")
        called.extend(cols)
        yield from original(cols, inner, estimator)

    out = tmp_path / "run"
    monkeypatch.setattr(experiment, "validate_candidates", fail_once)
    with pytest.raises(RuntimeError, match="interruption"):
        run_stage(data, study, out, "exhaustive", fold=0)

    def record(cols, inner, estimator):
        called.extend(cols)
        yield from original(cols, inner, estimator)

    monkeypatch.setattr(experiment, "validate_candidates", record)
    run_stage(data, study, out, "exhaustive", fold=0)
    assert len(set(called)) == len(called) == 6


def test_staged_cli_and_report(tmp_path):
    from pathlib import Path

    config = Path(__file__).resolve().parents[1] / "examples" / "quickstart.toml"
    out = tmp_path / "cli"
    for step in ("folds", "dch", "firststep", "twostep"):
        assert main(["stage", str(config), step, "--out", str(out)]) == 0
    assert main(["aggregate", str(out)]) == 0
    assert (out / "aggregated" / "RESULTS.md").exists()
