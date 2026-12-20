"""Crash-safe candidate batches. A chunk owns both its values and its clock."""

import json
from collections.abc import Callable, Iterable, Iterator
from itertools import islice
from pathlib import Path
from time import perf_counter

from .audit import write_json
from .search import Subset


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def batches(
    folder: Path,
    key: str,
    candidates: Iterable[Subset],
    chunk: int,
    compute: Callable[[list[Subset]], list[dict]],
) -> Iterator[tuple[list[dict], float]]:
    """Resume only matching candidates. A failure loses at most one unfinished batch."""
    directory = folder / ".parts" / key
    directory.mkdir(exist_ok=True, parents=True)
    stream = iter(candidates)
    offset = 0
    while True:
        path = directory / f"{offset:012d}.json"
        if path.exists():
            block = read(path)
            rows, seconds = block["rows"], block["seconds"]
            if not rows:
                raise ValueError(f"Empty checkpoint: {path}")
            cols = list(islice(stream, len(rows)))
        else:
            cols = list(islice(stream, chunk))
            if not cols:
                break
            start = perf_counter()
            rows = compute(cols)
            seconds = perf_counter() - start
            write_json(path, {"rows": rows, "seconds": seconds})
        if [tuple(row["features"]) for row in rows] != cols:
            raise ValueError(f"Checkpoint candidates differ from the plan: {path}")
        yield rows, seconds
        offset += len(cols)
