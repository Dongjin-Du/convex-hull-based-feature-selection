"""One execution engine for uninterrupted studies, individual stages and notebooks."""

import logging
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from .audit import Result, encode, init_run, manifest, summarize, write_json
from .checkpoints import batches, read
from .data import Dataset
from .protocol import Fold, Study, plan_folds
from .screening import screen
from .search import Subset, subset_count, subsets
from .validation import Model, Partition, classifier, validate_candidates

log = logging.getLogger(__name__)
STAGES = ("folds", "dch", "mmd", "sinkhorn", "relieff", "firststep", "twostep", "exhaustive", "all")
FILTERS = ("ch", "ch_all", "mmd", "relieff", "sinkhorn")


def _choose(
    study: Study,
    method: str,
    name: Model,
    d: int,
    inner: list[Partition],
    ranking: list[Subset],
    folder: Path,
) -> list[tuple[int | None, Subset, float, float]]:
    """Only inner partitions and candidate order can affect wrapper selection."""
    model = classifier(name, study.seed)
    if method == "two_step":
        budgets = set(study.top_m)
        candidates = iter(ranking[: max(budgets)])
    else:
        budgets = {subset_count(d, study.k, study.baseline_sizes)}
        candidates = subsets(d, study.k, study.baseline_sizes)

    def evaluate(cols):
        return [asdict(trial) for trial in validate_candidates(cols, inner, model)]

    best = None
    elapsed = 0.0
    choices = []
    i = 0
    key = f"inner_{method}_{name}"
    with (folder / f"{key}.jsonl").open("w", encoding="utf-8") as trace:
        for rows, _ in batches(folder, key, candidates, study.chunk_size, evaluate):
            for trial in rows:
                i += 1
                trace.write(encode(trial) + "\n")
                elapsed += trial["seconds"]
                if best is None or trial["mean"] > best["mean"]:
                    best = trial
                if i in budgets:
                    m = i if method == "two_step" else None
                    choices.append((m, tuple(best["features"]), best["mean"], elapsed))
    if i != max(budgets):
        raise ValueError(f"Incomplete candidate list for {method}")
    return choices


def _methods(study: Study, stage: str):
    if stage == "all":
        return study.methods
    if stage == "firststep":
        return tuple(m for m in study.methods if m not in ("two_step", "wrapper"))
    if stage in ("twostep", "exhaustive"):
        method = "two_step" if stage == "twostep" else "wrapper"
        return (method,) if method in study.methods else ()
    return ()


def _run_fold(
    data: Dataset,
    study: Study,
    fold: Fold,
    number: int,
    folder: Path,
    stage: str = "all",
    model_name: str | None = None,
) -> bool:
    started = perf_counter()
    methods = _methods(study, stage)
    outer = data.partition(fold.outer)
    inner = []
    if {"wrapper", "two_step"}.intersection(methods):
        inner = [data.partition(s) for s in fold.inner]
    preparation = perf_counter() - started
    needed = dict.fromkeys(study.screen(m)[0] for m in methods if m in FILTERS or m == "two_step")
    if stage in ("dch", "mmd", "sinkhorn", "relieff"):
        needed["ch" if stage == "dch" else stage] = None

    screens = {}
    for key in needed:
        log.info("Fold %s: %s", number, key)
        screens[key] = screen(outer.X_train, outer.y_train, study, folder, key)

    outcomes = folder / "outcomes"
    outcomes.mkdir(exist_ok=True)
    d = len(data.names)
    for method in methods:
        seconds = 0.0
        ranking = []
        if method == "all_features":
            ranking = [tuple(range(d))]
        elif method != "wrapper":
            score, sizes = study.screen(method)
            table = screens[score][sizes]
            ranking = [tuple(cols) for cols in table["prefix"]]
            seconds = table["seconds"]
        for name in study.models:
            path = outcomes / f"{method}_{name}.json"
            if path.exists() or model_name and model_name != name:
                continue
            if method in ("two_step", "wrapper"):
                choices = _choose(study, method, name, d, inner, ranking, folder)
            else:
                choices = [(None, ranking[0], None, 0.0)]
            model = classifier(name, study.seed)
            rows = []
            for m, cols, accuracy, elapsed in choices:
                start = perf_counter()
                value, predicted = outer.evaluate(model, cols)
                final = perf_counter() - start
                record = Result(
                    number,
                    method,
                    name,
                    m,
                    cols,
                    tuple(data.names[i] for i in cols),
                    accuracy,
                    value,
                    seconds,
                    elapsed,
                    final,
                )
                prediction = {
                    "method": method,
                    "model": name,
                    "top_m": m,
                    "rows": fold.outer.test.tolist(),
                    "truth": outer.y_eval.tolist(),
                    "predicted": predicted.tolist(),
                }
                rows.append({"result": asdict(record), "prediction": prediction})
            write_json(path, rows)
    timer = folder / "timing.json"
    history = read(timer) if timer.exists() else []
    history.append(
        {
            "stage": stage,
            "model": model_name,
            "preparation_seconds": preparation,
            "wall_seconds": perf_counter() - started,
        }
    )
    write_json(timer, history)
    paths = [outcomes / f"{m}_{c}.json" for m in study.methods for c in study.models]
    if not all(path.exists() for path in paths):
        return False
    records = []
    with (folder / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for path in paths:
            for entry in read(path):
                records.append(entry["result"])
                f.write(encode(entry["prediction"]) + "\n")
    write_json(folder / "selections.json", records)
    return True


def run_stage(
    data: Dataset,
    study: Study,
    out: Path | str,
    stage: str = "all",
    *,
    fold: int | None = None,
    model: str | None = None,
    resume: bool = True,
) -> list[dict] | None:
    """A fold selector is zero-based, matching the original CLI. Return None while incomplete."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage}")
    if stage == "dch" and not {"ch", "ch_all", "two_step"}.intersection(study.methods):
        raise ValueError("No CH method configured")
    if stage in ("mmd", "sinkhorn", "relieff") and stage not in study.methods:
        raise ValueError(f"Method {stage} is not configured")
    if stage in ("twostep", "exhaustive", "firststep") and not _methods(study, stage):
        raise ValueError(f"No method configured for {stage}")
    if model is not None and model not in study.models:
        raise ValueError(f"Model {model} is not configured")
    if fold is not None and not 0 <= fold < study.outer_folds:
        raise ValueError("Invalid zero-based fold number")
    folder = Path(out)
    folds = plan_folds(data, study)
    init_run(folder, manifest(data, study, folds), resume and folder.exists())
    if stage == "folds":
        return None
    targets = [folder / f"fold_{i:02d}" for i in range(1, len(folds) + 1)]
    with threadpool_limits(limits=1):
        for idx, (split, target) in enumerate(zip(folds, targets, strict=True)):
            if target.exists() or fold is not None and fold != idx:
                continue
            log.info("Outer fold %d/%d", idx + 1, len(folds))
            work = folder / f".partial_{idx + 1:02d}"
            work.mkdir(exist_ok=True)
            if _run_fold(data, study, split, idx + 1, work, stage, model):
                work.rename(target)
    if not all(t.is_dir() for t in targets):
        return None
    records = [row for t in targets for row in read(t / "selections.json")]
    summary = summarize(records, data.names)
    write_json(folder / "summary.json", summary)
    return summary


def run_study(data: Dataset, study: Study, out: Path | str, *, resume: bool = False) -> list[dict]:
    """Run the entire study. Never overwrite an existing directory by default."""
    result = run_stage(data, study, out, "all", resume=resume)
    if result is None:
        raise RuntimeError("Some folds were not completed")
    return result
