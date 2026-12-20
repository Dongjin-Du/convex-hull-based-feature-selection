"""Rebuild the three audit tables and two paper tables without refitting."""

import ast
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile

from .checkpoints import read

SINGLE = {
    "ch_all": "dch_A_untuned",
    "ch": "dch_B_tuned",
    "sinkhorn": "sinkhorn",
    "mmd": "mmd",
    "relieff": "relieff",
    "all_features": "all_features",
}
LABELS = {
    "dch_A_untuned": "delta_CH (untuned)",
    "dch_B_tuned": "delta_CH (tuned)",
    "sinkhorn": "Sinkhorn",
    "mmd": "MMD",
    "relieff": "ReliefF",
    "all_features": "All features",
    "exhaustive": "Wrapper",
}
OUTPUTS = (
    "results_group1_singlestep",
    "results_group2_wrapper",
    "results_group3_times",
    "summary_table1_singlestep",
    "summary_table2_wrapper",
)


def write_csv(path: Path, rows: list[dict], *, fields=None):
    columns = fields or list(dict.fromkeys(key for row in rows for key in row))
    with NamedTemporaryFile(
        mode="w", newline="", encoding="utf-8-sig", dir=path.parent, delete=False
    ) as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    Path(f.name).replace(path)


def _legacy_rows(folder: Path):
    """Parse historical JSON only. Never execute subset strings from an old cache."""

    def columns(raw):
        values = ast.literal_eval(raw) if isinstance(raw, str) else raw
        if (
            not isinstance(values, (tuple, list))
            or not values
            or not all(type(i) is int and i >= 0 for i in values)
        ):
            raise ValueError("Expected a tuple of integer column indices")
        return list(values)

    def record(method, name, raw, acc, screen=0.0, wrapper=0.0, m=None):
        return {
            "method": method,
            "model": name,
            "top_m": m,
            "features": columns(raw),
            "test_accuracy": float(acc),
            "screen_seconds": screen,
            "validation_seconds": wrapper,
            "final_seconds": 0.0,
        }

    first = folder / "firststep.json"
    if first.exists():
        for tag, item in read(first).items():
            if tag not in ("dch", "mmd", "sinkhorn", "relieff"):
                raise ValueError(f"Unknown historical method {tag}")
            times = read(folder / f"{tag}_times.json")
            methods = (
                {"ch_all": times["time_A_untuned_s"], "ch": times["time_B_tuned_s"]}
                if tag == "dch"
                else {tag: times["time_s"]}
            )
            for method, seconds in methods.items():
                for model, acc in item["acc"].items():
                    yield record(method, model, item["subset"], acc, seconds)
    if (folder / "twostep.json").exists():
        for key, r in read(folder / "twostep.json").items():
            model, m = key.rsplit("_m", 1)
            yield record(
                "two_step",
                model,
                r["subset"],
                r["test_acc"],
                r["scoring_time_B_s"],
                r["wrapper_time_s"],
                int(m),
            )
    for name in ("svm", "rf", "knn"):
        path = folder / f"exhaustive_{name}.json"
        if path.is_file():
            r = read(path)
            yield record("wrapper", name, r["subset"], r["test_acc"], 0.0, r["wrapper_time_s"])


def _collect(root: Path):
    old = not (root / "manifest.json").exists()
    if old:
        spec = read(root / "folds.json")
        models = ["svm", "rf", "knn"]
        count = len(spec["folds"])
    else:
        spec = read(root / "manifest.json")["study"]
        models = spec["models"]
        count = spec["outer_folds"]
    for idx in range(count):
        if old:
            folder = root / f"fold{idx}"
            rows = list(_legacy_rows(folder))
        else:
            folder = root / f"fold_{idx + 1:02d}"
            if folder.exists():
                rows = read(folder / "selections.json")
            else:
                folder = root / f".partial_{idx + 1:02d}"
                rows = [
                    entry["result"]
                    for path in sorted((folder / "outcomes").glob("*.json"))
                    for entry in read(path)
                ]
        times = folder / "dch_times.json"
        yield idx, models, rows, read(times) if times.exists() else {}


def _tables(root: Path):
    first, wrappers, times = [], [], []
    models = []
    for idx, models, rows, timing in _collect(root):
        groups = defaultdict(dict)
        for row in rows:
            groups[(row["method"], row["top_m"])][row["model"]] = row
        for (method, m), group in groups.items():
            if set(models) != set(group):
                continue  # Never count incomplete classifiers as a completed paired fold.
            base = group[models[0]]
            if method in SINGLE:
                row = {
                    "fold": idx,
                    "method": SINGLE[method],
                    "subset": str(tuple(base["features"])),
                }
                row.update({f"acc_{name}": group[name]["test_accuracy"] for name in models})
                row["scoring_time_s"] = base["screen_seconds"]
                first.append(row)
                continue
            arm = "exhaustive" if method == "wrapper" else f"two_step_m{m}"
            selection = {"fold": idx, "arm": arm}
            component = {"fold": idx, "arm": arm}
            shared = base["screen_seconds"]
            total = shared
            for name in models:
                r = group[name]
                if r["screen_seconds"] != shared:
                    raise ValueError("Inconsistent shared screening cost")
                selection[f"subset_{name}"] = str(tuple(r["features"]))
                selection[f"acc_{name}"] = r["test_accuracy"]
                cost = r["validation_seconds"] + r["final_seconds"]
                component[f"wrapper_s_{name}"] = cost
                if m is not None:
                    component[f"scoring_B_s_{name}"] = timing.get("time_B_tuned_s", shared)
                    component[f"total_reported_s_{name}"] = shared + cost
                total += cost
            component.update(
                scoring_A_s=timing.get("time_A_untuned_s") if m is not None else None,
                shared_s=shared,
                total_s=total,
            )
            wrappers.append(selection)
            times.append(component)
    return models, first, wrappers, times


def _cell(values, precision=3):
    values = list(values)
    if not values:
        return ""
    deviation = format(stdev(values), f".{precision}g") if len(values) > 1 else "NA"
    return f"{mean(values):.{precision}g} ({deviation})"


def _summaries(rows, models, field, time_key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    results = []
    for key, items in groups.items():
        label = LABELS.get(key, f"delta_CH (m={key.removeprefix('two_step_m')})")
        entry = {"method": label, "n_folds": len(items)}
        for name in models:
            entry[f"{name.upper()} performance"] = _cell(r[f"acc_{name}"] for r in items)
        entry["Time"] = _cell((r[time_key] for r in items), 5)
        results.append(entry)
    return results


def aggregate(source: Path | str, destination: Path | str | None = None) -> Path:
    """Read modern or legacy ledgers. Default output never replaces old aggregated files."""
    root = Path(source)
    models, first, wrap, times = _tables(root)
    if not first and not wrap:
        raise ValueError(
            "No complete method/model groups. Check the run directory and stage status."
        )
    out = (
        Path(destination)
        if destination
        else root / ("aggregated" if (root / "manifest.json").exists() else "aggregated_v1")
    )
    out.mkdir(exist_ok=True, parents=True)
    paired = [{**w, "total_s": t["total_s"]} for w, t in zip(wrap, times, strict=True)]
    tables = [
        first,
        wrap,
        times,
        _summaries(first, models, "method", "scoring_time_s"),
        _summaries(paired, models, "arm", "total_s"),
    ]
    lines = [
        "# CHFS2",
        "",
        "Only folds with all configured classifiers for a method are included. "
        "Times are seconds. Summary cells give mean (sample SD). NA indicates one fold.",
        "",
    ]
    for filename, rows in zip(OUTPUTS, tables, strict=True):
        fields = list(dict.fromkeys(k for row in rows for k in row)) or (
            ["method"] if filename.startswith("summary") else ["fold"]
        )
        write_csv(out / f"{filename}.csv", rows, fields=fields)
        lines.extend([f"## {filename}", "", " | ".join(fields), " | ".join(["---"] * len(fields))])
        for row in rows:
            lines.append(
                " | ".join(str(row.get(k, "")) if row.get(k) is not None else "" for k in fields)
            )
        lines.append("")
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    return out
