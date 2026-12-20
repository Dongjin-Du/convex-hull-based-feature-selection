"""The notebooks and CLI share the same public Python functions."""

import argparse
import json
import logging
import sys
from pathlib import Path

from threadpoolctl import threadpool_limits

from .experiment import STAGES, run_stage, run_study
from .pitchcatch import export_cross_table, prepare_signals
from .protocol import plan_folds, read_config
from .report import aggregate
from .search import rank_subsets


def _parser():
    parser = argparse.ArgumentParser(prog="chfs2", description="Convex-hull feature selection")
    modes = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("plan", "Validate splits and count candidates and model fits"),
        ("rank", "Screen one training set by Delta CH"),
        ("run", "Run an entire paired study"),
        ("stage", "Execute or resume one stage"),
    ]:
        cmd = modes.add_parser(name, help=help_text)
        cmd.add_argument("config", type=Path)
        if name in ("run", "stage"):
            cmd.add_argument("--out", type=Path, required=True)
        if name == "run":
            cmd.add_argument("--resume", action="store_true")
        if name == "stage":
            cmd.add_argument("phase", choices=STAGES)
            cmd.add_argument("--fold", type=int, help="Zero-based fold index")
            cmd.add_argument("--clf", choices=("svm", "rf", "knn"))
        if name == "rank":
            cmd.add_argument("--top", type=int, default=1)
            cmd.add_argument("--sizes", choices=("exact", "up_to"), default="exact")
    for name, help_text in [
        ("aggregate", "Regenerate tables from a run or historical cache"),
        ("signals", "Prepare raw oscilloscope traces, one row per file"),
        ("cross-table", "Export historical same-class pair table for inspection only"),
        ("plot-scaling", "Plot measurements from an S2 or multi-method timing CSV"),
    ]:
        cmd = modes.add_parser(name, help=help_text)
        cmd.add_argument("source", type=Path)
        cmd.add_argument("--out", type=Path, required=name != "aggregate")
        if name == "signals":
            cmd.add_argument("--all-ott", action="store_true")
            cmd.add_argument("--no-header", action="store_true")
        if name == "plot-scaling":
            cmd.add_argument("--classes-affine", action="store_true")
            cmd.add_argument("--fit-from", type=int, default=1)
    cmd = modes.add_parser("synthetic", help="Run geometry, scaling, pipeline or feature plots")
    cmd.add_argument("phase", choices=("geometry", "scaling", "pipeline", "figures"))
    cmd.add_argument("--out", type=Path, default=Path("synthetic_results"))
    cmd = modes.add_parser("scaling", help="Run multi-method scaling sweeps")
    cmd.add_argument("--out", type=Path, default=Path("scaling_results"))
    cmd.add_argument("--quick", action="store_true")
    cmd.add_argument("--plots", action="store_true")
    return parser


def _study(args):
    data, study = read_config(args.config)
    if args.command == "plan":
        plan_folds(data, study)
        print(json.dumps({"source": data.source, **study.workload(data)}, indent=2))
    elif args.command == "rank":
        with threadpool_limits(limits=1):
            X, y = data.signal.training(data.X, data.y) if data.signal else (data.X, data.y)
            ranked = rank_subsets(
                X,
                y,
                study.k,
                sizes=args.sizes,
                top_m=args.top,
                n_jobs=study.n_jobs,
                tol=study.tol,
                backend=study.backend,
            )
        entries = [
            {
                "features": r.features,
                "names": [data.names[i] for i in r.features],
                "delta_ch": r.score,
            }
            for r in ranked
        ]
        print(json.dumps(entries, ensure_ascii=False, indent=2))
    elif args.command == "stage":
        run_stage(data, study, args.out, args.phase, fold=args.fold, model=args.clf)
        print(args.out)
    else:
        run_study(data, study, args.out, resume=args.resume)
        print(args.out / "summary.json")


def _auxiliary(args):
    from .figures import plot_features, plot_scaling
    from .scaling import QUICK_GRID, study_scaling
    from .synthetic import study_geometry, study_pipeline

    if args.command == "aggregate":
        return aggregate(args.source, args.out)
    if args.command == "signals":
        return prepare_signals(
            args.source, args.out, original_ott=not args.all_ott, header=not args.no_header
        )
    if args.command == "cross-table":
        return export_cross_table(args.source, args.out)
    if args.command == "plot-scaling":
        plot_scaling(
            args.source, args.out, classes_affine=args.classes_affine, fit_from=args.fit_from
        )
    if args.command == "synthetic":
        if args.phase == "geometry":
            study_geometry(args.out)
        if args.phase == "scaling":
            study_scaling(args.out, geometry_only=True)
        if args.phase == "pipeline":
            study_pipeline(args.out)
        if args.phase == "figures":
            plot_features(args.out)
    if args.command == "scaling":
        study_scaling(args.out, grid=QUICK_GRID if args.quick else None)
        if args.plots:
            plot_scaling(args.out / "scaling_raw.csv", args.out)
    return args.out


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    arguments = sys.argv[1:] if argv is None else argv
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if "--stage" in arguments:
            from .revision import main as archived_cli

            return archived_cli(arguments)
        args = parser.parse_args(arguments)
        if args.command in ("plan", "rank", "stage", "run"):
            _study(args)
        else:
            print(_auxiliary(args))
    except (ValueError, OSError, ArithmeticError, ImportError) as exc:
        parser.error(str(exc))
    return 0
