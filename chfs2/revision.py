"""Adapter for archived command-line options. No mutable module configuration."""

import argparse
from pathlib import Path
from typing import Any

from .baselines import FilterSettings
from .checkpoints import read
from .data import load_dataset, load_npz
from .experiment import STAGES, run_stage
from .protocol import Study


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="chfs2 --stage")
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument(
        "--dataset",
        choices=(
            "waveform5000",
            "breast_cancer",
            "wine",
            "shm_pitchcatch",
            "robot",
            "waveform_generator",
        ),
        default="waveform5000",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int)
    parser.add_argument("--m")
    parser.add_argument("--outer", type=int)
    parser.add_argument("--inner", type=int)
    parser.add_argument("--rowcap")
    parser.add_argument("--fold", type=int)
    parser.add_argument("--clf", choices=("svm", "knn", "rf"))
    parser.add_argument("--chunk", type=int, help="Checkpoint interval in candidates")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    root = args.root
    output = args.out or root / "runs" / args.dataset / f"seed{args.seed}"
    snapshot = output / "manifest.json"
    requested = {
        "k": args.k,
        "outer_folds": args.outer,
        "inner_folds": args.inner,
        "seed": args.seed,
    }
    if args.m is not None:
        requested["top_m"] = [int(x) for x in args.m.split(",")]
    cap = None if args.rowcap == "none" else int(args.rowcap) if args.rowcap else 200
    if snapshot.exists():
        config = read(snapshot)["study"]
        for key, val in requested.items():
            if val is not None and config[key] != val:
                parser.error(f"Frozen {key} differs. Select a new --out.")
        if args.rowcap and config["filters"]["sample_cap"] != cap:
            parser.error("Frozen row cap differs. Select a new --out.")
        config["filters"] = FilterSettings(**config["filters"])
        study = Study(**config)
    else:
        defaults: dict[str, Any] = {
            "k": 3,
            "top_m": (10, 20, 30, 40, 50),
            "methods": ("ch_all", "ch", "mmd", "sinkhorn", "relieff", "two_step", "wrapper"),
        }
        defaults.update({k: v for k, v in requested.items() if v is not None})
        study = Study(
            **defaults,
            filters=FilterSettings(
                sample_cap=cap,
                bandwidth="matrix",
                relief_backend="skrebate",
                sinkhorn_backend="pot",
            ),
        )
    if args.chunk is not None:
        from dataclasses import replace

        study = replace(study, chunk_size=args.chunk)
    cached = root / "cache" / f"{args.dataset}.npz"
    data = (
        load_npz(cached)
        if cached.is_file()
        else load_dataset(args.dataset, base=root, seed=args.seed)
    )
    run_stage(data, study, output, args.stage, fold=args.fold, model=args.clf)
    print(output)
    return 0
