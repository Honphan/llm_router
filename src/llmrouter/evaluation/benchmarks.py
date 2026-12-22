"""Build benchmarks from the correctness table.

A benchmark is ``prompt, strong_score, weak_score`` for one (strong, weak) pair on the test
questions. Each side is either a model from the data (its own correct/incorrect label) or a
whole tier (``"tier:K"``: the share of the tier's models answering correctly).
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from llmrouter.data.schema import validate_benchmark

_TIER_PREFIX = "tier:"


@dataclass(frozen=True)
class PairSide:
    name: str
    tier: int


def resolve_side(spec: str, tiers: Mapping[str, int]) -> PairSide:
    """``"tier:K"`` or a model name that has a tier -> ``PairSide``."""
    if spec.startswith(_TIER_PREFIX):
        tier = int(spec[len(_TIER_PREFIX) :])
        if tier not in set(tiers.values()):
            raise ValueError(f"no model in tier {tier}")
        return PairSide(spec, tier)
    if spec not in tiers:
        raise ValueError(f"model '{spec}' has no tier (unknown or excluded)")
    return PairSide(spec, int(tiers[spec]))


def _side_scores(correctness: pd.DataFrame, side: PairSide, tiers: Mapping[str, int]) -> pd.Series:
    if side.name.startswith(_TIER_PREFIX):
        members = [model for model, tier in tiers.items() if tier == side.tier]
        rows = correctness.loc[correctness["model"].isin(members)]
    else:
        rows = correctness.loc[correctness["model"] == side.name]
    return rows.groupby("prompt_id")["correct"].mean()


def pair_benchmark(
    correctness: pd.DataFrame,
    strong: str,
    weak: str,
    tiers: Mapping[str, int],
    prompt_ids: Collection[str] | None = None,
    model_tiers: Mapping[str, int] | None = None,
) -> tuple[pd.DataFrame, PairSide, PairSide]:
    """Benchmark of ``strong`` vs ``weak`` on ``prompt_ids`` (all questions when None).

    Returns ``(benchmark, strong side, weak side)``; the benchmark has columns
    ``prompt_id, prompt, category, strong_score, weak_score`` and keeps only questions both
    sides answered. Raises unless the strong side's tier is higher.

    ``tiers`` defines the members of a ``tier:K`` side; ``model_tiers`` (default ``tiers``)
    resolves a named model, so models held out of tiering can be scored with an assigned tier
    without joining any ``tier:K`` average.
    """
    named = tiers if model_tiers is None else model_tiers

    def side(spec: str) -> PairSide:
        return resolve_side(spec, tiers if spec.startswith(_TIER_PREFIX) else named)

    strong_side, weak_side = side(strong), side(weak)
    if strong_side.tier <= weak_side.tier:
        raise ValueError(
            f"pair {strong} (tier {strong_side.tier}) / {weak} (tier {weak_side.tier}): "
            "strong must be in a higher tier"
        )
    rows = correctness
    if prompt_ids is not None:
        rows = rows.loc[rows["prompt_id"].isin(set(prompt_ids))]
    questions = rows.drop_duplicates("prompt_id").set_index("prompt_id")[["prompt", "category"]]
    scores = pd.DataFrame(
        {
            "strong_score": _side_scores(rows, strong_side, tiers),
            "weak_score": _side_scores(rows, weak_side, tiers),
        }
    ).dropna()
    bench = questions.join(scores, how="inner").reset_index().sort_values("prompt_id")
    bench = validate_benchmark(bench.reset_index(drop=True))
    return bench, strong_side, weak_side


def benchmark_group(category: str, groups: Mapping[str, str]) -> str:
    """Name of the first group whose regex matches ``category``; the category itself if none."""
    for name, pattern in groups.items():
        if re.search(pattern, category, flags=re.IGNORECASE):
            return name
    return category


def group_labels(categories: pd.Series, groups: Mapping[str, str]) -> np.ndarray:
    """``benchmark_group`` for every category (computed once per distinct value)."""
    mapping = {c: benchmark_group(str(c), groups) for c in categories.unique()}
    return categories.map(mapping).to_numpy()
