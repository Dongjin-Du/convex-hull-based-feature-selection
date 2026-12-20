"""Convex-hull screening and classifier-specific feature selection."""

from .data import Dataset, load_csv
from .experiment import run_stage, run_study
from .geometry import delta_ch, hull_vectors
from .protocol import Study, read_config
from .report import aggregate
from .search import Candidate, rank_subsets, subset_count
from .selector import CHFSSelector
from .validation import classifier

__all__ = [
    "Dataset",
    "Study",
    "load_csv",
    "run_stage",
    "run_study",
    "read_config",
    "aggregate",
    "CHFSSelector",
    "Candidate",
    "classifier",
    "delta_ch",
    "hull_vectors",
    "rank_subsets",
    "subset_count",
]
