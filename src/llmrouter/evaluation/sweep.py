"""Hyper-parameter sweep helpers: grid expansion and the fixed selection rule (ADR 0009)."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any


def expand_grid(grid: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """Every combination of the listed values; the last parameter varies fastest."""
    if not grid:
        raise ValueError("sweep.grid is empty")
    for name, values in grid.items():
        if isinstance(values, str) or not isinstance(values, Sequence) or len(values) == 0:
            raise ValueError(f"sweep.grid.{name} must be a non-empty list, got {values!r}")
    return [dict(zip(grid, point, strict=True)) for point in itertools.product(*grid.values())]


def select_best(rows: Sequence[Mapping[str, Any]]) -> int:
    """Index of the row with the highest ``mean_apgr``; the earlier row wins a tie."""
    if not rows:
        raise ValueError("no sweep results to choose from")
    return max(range(len(rows)), key=lambda i: (rows[i]["mean_apgr"], -i))
