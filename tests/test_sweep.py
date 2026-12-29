"""Tests for the sweep helpers (evaluation/sweep.py)."""

from __future__ import annotations

import pytest

from llmrouter.evaluation.sweep import expand_grid, select_best


def test_expand_grid_keeps_the_listed_order() -> None:
    assert expand_grid({"gamma": [10.0, 100.0], "top_k": [None, 5]}) == [
        {"gamma": 10.0, "top_k": None},
        {"gamma": 10.0, "top_k": 5},
        {"gamma": 100.0, "top_k": None},
        {"gamma": 100.0, "top_k": 5},
    ]


@pytest.mark.parametrize("grid", [{}, {"gamma": []}, {"gamma": 10.0}, {"gamma": "10"}])
def test_expand_grid_rejects_bad_grids(grid: dict) -> None:
    with pytest.raises(ValueError, match="sweep.grid"):
        expand_grid(grid)


def test_select_best_takes_highest_mean_and_first_on_ties() -> None:
    assert select_best([{"mean_apgr": v} for v in (0.5, 0.7, 0.6, 0.7)]) == 1
    with pytest.raises(ValueError, match="no sweep results"):
        select_best([])
