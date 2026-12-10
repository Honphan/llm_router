"""Split questions into train / val / test, and sample a smaller question set.

Splits are always by question (``prompt_id``), never by row or battle, so no question is in
two splits. Train fits routers and tiers, val chooses thresholds and hyper-parameters (the
"reference set" for alpha), test is only for the reported numbers.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

DEFAULT_FRACTIONS: dict[str, float] = {"train": 0.8, "val": 0.1, "test": 0.1}


def split_prompt_ids(
    prompt_ids: pd.Series | list[str], fractions: Mapping[str, float], seed: int
) -> dict[str, str]:
    """Map every unique prompt id to a split name, shuffled with ``seed``.

    ``fractions`` maps split name -> share and must sum to 1. Sizes are rounded from the
    cumulative shares, so they add up to the number of unique ids.
    """
    if not fractions:
        raise ValueError("no split fractions given")
    shares = np.array(list(fractions.values()), dtype=np.float64)
    if np.any(shares < 0) or not np.isclose(shares.sum(), 1.0, atol=1e-6):
        raise ValueError(f"split fractions must be >= 0 and sum to 1, got {dict(fractions)}")
    ids = np.sort(pd.unique(pd.Series(prompt_ids, dtype=str)))
    shuffled = np.random.default_rng(seed).permutation(ids)
    bounds = np.rint(np.cumsum(shares) * len(shuffled)).astype(np.int64)
    bounds[-1] = len(shuffled)
    assignment: dict[str, str] = {}
    start = 0
    for name, stop in zip(fractions, bounds, strict=True):
        for prompt_id in shuffled[start:stop]:
            assignment[str(prompt_id)] = name
        start = int(stop)
    log.info(
        "split %d questions: %s",
        len(ids),
        {name: int(sum(1 for v in assignment.values() if v == name)) for name in fractions},
    )
    return assignment


def sample_prompt_ids(table: pd.DataFrame, n_questions: int, seed: int) -> set[str]:
    """Pick about ``n_questions`` questions, keeping each category's share.

    ``table`` needs ``prompt_id`` and ``category``. Every category keeps at least one question.
    """
    questions = table.drop_duplicates("prompt_id")[["prompt_id", "category"]]
    if n_questions >= len(questions):
        return set(questions["prompt_id"].astype(str))
    fraction = n_questions / len(questions)
    rng = np.random.default_rng(seed)
    chosen: list[str] = []
    for _, group in questions.sort_values("prompt_id").groupby("category", sort=True):
        take = max(1, int(round(fraction * len(group))))
        picked = rng.choice(group["prompt_id"].astype(str).to_numpy(), size=take, replace=False)
        chosen.extend(picked.tolist())
    log.info("sampled %d of %d questions", len(chosen), len(questions))
    return set(chosen)
