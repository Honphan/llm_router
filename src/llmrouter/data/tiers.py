"""Capability tiers and the battles between them.

A model's tier is a position on an ordered scale ``1`` (weakest) .. ``n_tiers`` (strongest).
Tiers come from each model's accuracy on the training questions, split into contiguous
groups with minimum within-tier variance (dynamic programming, as RouteLLM appendix A does
with Elo ratings). Specialist models (maths) are excluded first: a domain is not a level.

Correctness labels become battles between tiers: on one question, tier ``j`` beats tier ``i``
when it answers correctly and ``i`` does not; both right or both wrong is a tie. With several
models per tier the outcome is fractional, so each (question, tier pair) gives up to three
rows whose weights are the outcome probabilities.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from llmrouter.data.schema import validate_battles

log = logging.getLogger(__name__)

TIE_POLICIES = ("half", "drop")


def tier_name(tier: int) -> str:
    """The pseudo-model name a tier plays under in the battle table."""
    return f"tier-{tier}"


# ----------------------------------------------------------------------- tiers
def model_accuracy(correctness: pd.DataFrame) -> dict[str, float]:
    """Mean ``correct`` per model over the rows given (usually the training questions)."""
    means = correctness.groupby("model", sort=True)["correct"].mean()
    return {str(model): float(value) for model, value in means.items()}


def exclude_models(models: Iterable[str], patterns: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split ``models`` into (kept, excluded) by case-insensitive regex search."""
    compiled = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    kept: list[str] = []
    excluded: list[str] = []
    for model in models:
        (excluded if any(p.search(model) for p in compiled) else kept).append(model)
    return kept, excluded


def assign_by_accuracy(
    accuracy: Mapping[str, float], tiers: Mapping[str, int], new_models: Mapping[str, float]
) -> dict[str, int]:
    """Tier of each model in ``new_models``: the tier whose mean member accuracy is nearest.

    ``accuracy`` (tiered models) and ``new_models`` must be measured on the same questions,
    like a quick measurement of a newly added model. Ties go to the lower tier.
    """
    members = tier_members(tiers)
    means = {
        tier: float(np.mean([accuracy[model] for model in models]))
        for tier, models in members.items()
    }
    order = sorted(means)
    return {
        model: min(order, key=lambda tier: (abs(means[tier] - acc), tier))
        for model, acc in new_models.items()
    }


def _segment_costs(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """cost[i, j] = sum of squared deviations of values[i:j] from their mean."""
    n = len(values)
    prefix = np.concatenate([[0.0], np.cumsum(values)])
    prefix_sq = np.concatenate([[0.0], np.cumsum(values**2)])
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    length = np.maximum(j - i, 1)
    total = prefix[j] - prefix[i]
    cost = prefix_sq[j] - prefix_sq[i] - total**2 / length
    return np.where(j > i, np.maximum(cost, 0.0), np.inf)


def compute_tiers(scores: Mapping[str, float], n_tiers: int = 5) -> dict[str, int]:
    """Assign each model a tier, 1 = lowest score, by minimum within-tier variance.

    ``scores`` is any quantity where higher means more capable (accuracy here). With fewer
    models than tiers every model gets its own tier and the top tier is ``len(scores)``.
    """
    if not scores:
        raise ValueError("no scores to split into tiers")
    if n_tiers < 1:
        raise ValueError("n_tiers must be >= 1")
    models = sorted(scores, key=lambda model: (scores[model], model))
    values = np.array([scores[model] for model in models], dtype=np.float64)
    n = len(values)
    k = min(n_tiers, n)
    cost = _segment_costs(values)

    best = np.full((k + 1, n + 1), np.inf)
    cut = np.zeros((k + 1, n + 1), dtype=np.int64)
    best[0, 0] = 0.0
    for tier in range(1, k + 1):
        # candidates[i, j] = best[tier - 1, i] + cost[i, j]: tier covers values[i:j]
        candidates = best[tier - 1][:, None] + cost
        cut[tier] = np.argmin(candidates, axis=0)
        best[tier] = np.min(candidates, axis=0)

    assignment: dict[str, int] = {}
    end = n
    for tier in range(k, 0, -1):
        start = int(cut[tier, end])
        for model in models[start:end]:
            assignment[model] = tier
        end = start
    return assignment


def tier_members(tiers: Mapping[str, int]) -> dict[int, list[str]]:
    """``{tier: sorted models}`` for every tier that has at least one model."""
    members: dict[int, list[str]] = {}
    for model, tier in tiers.items():
        members.setdefault(int(tier), []).append(model)
    return {tier: sorted(members[tier]) for tier in sorted(members)}


# --------------------------------------------------------------------- battles
def tier_correctness(correctness: pd.DataFrame, tiers: Mapping[str, int]) -> pd.DataFrame:
    """Share of each tier's models answering each question correctly.

    Returns one row per question with columns ``prompt_id, prompt, category`` and one float
    column per tier (``1 .. max tier``, NaN where no model of the tier answered). Models
    without a tier (for example excluded specialists) are ignored.
    """
    rows = correctness.loc[correctness["model"].isin(list(tiers))]
    rows = rows.assign(tier=rows["model"].map(tiers).astype(np.int64))
    shares = rows.pivot_table(index="prompt_id", columns="tier", values="correct", aggfunc="mean")
    n_tiers = max(tiers.values())
    shares = shares.reindex(columns=range(1, n_tiers + 1))
    info = rows.drop_duplicates("prompt_id").set_index("prompt_id")[["prompt", "category"]]
    out = info.join(shares, how="inner").reset_index()
    out.columns = [c if isinstance(c, str) else int(c) for c in out.columns]
    return out


def tier_battles(
    correctness: pd.DataFrame,
    tiers: Mapping[str, int],
    tie_policy: str = "half",
    source: str = "correctness",
) -> pd.DataFrame:
    """Battles between every pair of tiers on every question, in the standard schema.

    For tiers ``i < j`` with correct shares ``p_i``, ``p_j`` the rows are: tier ``j`` wins with
    weight ``p_j (1 - p_i)``, tier ``i`` wins with weight ``p_i (1 - p_j)`` and a tie with the
    remaining weight (``tie_policy="half"``) or no tie row (``"drop"``). ``model_a`` is always
    the higher tier. Zero-weight rows are omitted.
    """
    if tie_policy not in TIE_POLICIES:
        raise ValueError(f"tie_policy must be one of {TIE_POLICIES}, got '{tie_policy}'")
    shares = tier_correctness(correctness, tiers)
    n_tiers = max(tiers.values())
    p = shares[list(range(1, n_tiers + 1))].to_numpy(dtype=np.float64)
    frames = []
    for low in range(1, n_tiers + 1):
        for high in range(low + 1, n_tiers + 1):
            p_low, p_high = p[:, low - 1], p[:, high - 1]
            valid = np.isfinite(p_low) & np.isfinite(p_high)
            outcomes = {
                "model_a": p_high * (1.0 - p_low),
                "model_b": p_low * (1.0 - p_high),
            }
            if tie_policy == "half":
                outcomes["tie"] = 1.0 - outcomes["model_a"] - outcomes["model_b"]
            for winner, weight in outcomes.items():
                keep = valid & (weight > 1e-12)
                frames.append(
                    pd.DataFrame(
                        {
                            "prompt": shares["prompt"].to_numpy()[keep],
                            "model_a": tier_name(high),
                            "model_b": tier_name(low),
                            "winner": winner,
                            "source": source,
                            "weight": weight[keep],
                            "tier_a": high,
                            "tier_b": low,
                            "prompt_id": shares["prompt_id"].to_numpy()[keep],
                            "category": shares["category"].to_numpy()[keep],
                        }
                    )
                )
    battles = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if battles.empty:
        raise ValueError("no tier battles: need at least two tiers with answers")
    log.info(
        "tier battles: %d questions, %d tiers, %d rows (tie_policy=%s)",
        len(shares),
        n_tiers,
        len(battles),
        tie_policy,
    )
    return validate_battles(battles)


def assign_tiers(battles: pd.DataFrame, tiers: Mapping[str, int]) -> pd.DataFrame:
    """Return battles with integer ``tier_a`` and ``tier_b`` columns from model names."""
    out = battles.copy()
    for side in ("a", "b"):
        mapped = out[f"model_{side}"].map(tiers)
        if mapped.isna().any():
            unknown = sorted(out.loc[mapped.isna(), f"model_{side}"].unique())[:5]
            raise ValueError(f"models without a tier: {unknown}")
        out[f"tier_{side}"] = mapped.astype(np.int64)
    return out


def battles_to_tensor(battles: pd.DataFrame, n_tiers: int) -> tuple[list[str], NDArray[np.float64]]:
    """Per-prompt weighted win matrices from battles with ``tier_a``/``tier_b`` columns.

    Returns ``(prompts, wins)`` with ``wins[q, i - 1, j - 1]`` the weighted number of wins of
    tier ``i`` over tier ``j`` on ``prompts[q]``; a tie is half a win for each side. Battles
    inside one tier carry no information about the tier order and are dropped.
    """
    for column in ("tier_a", "tier_b"):
        if column not in battles.columns:
            raise ValueError("battles need tier_a / tier_b columns")
    tier_a = battles["tier_a"].to_numpy(dtype=np.int64)
    tier_b = battles["tier_b"].to_numpy(dtype=np.int64)
    all_tiers = np.concatenate([tier_a, tier_b])
    if all_tiers.size and (all_tiers.min() < 1 or all_tiers.max() > n_tiers):
        raise ValueError(f"tiers must lie in 1..{n_tiers}")
    prompt_text = battles["prompt"].astype(str)
    prompts = sorted(prompt_text.unique().tolist())
    codes = pd.Categorical(prompt_text, categories=prompts).codes.astype(np.int64)
    winner = battles["winner"].to_numpy()
    a_share = np.where(winner == "model_a", 1.0, np.where(winner == "tie", 0.5, 0.0))
    weight = battles["weight"].to_numpy(dtype=np.float64)
    keep = tier_a != tier_b
    wins = np.zeros((len(prompts), n_tiers, n_tiers), dtype=np.float64)
    np.add.at(wins, (codes[keep], tier_a[keep] - 1, tier_b[keep] - 1), (weight * a_share)[keep])
    np.add.at(
        wins, (codes[keep], tier_b[keep] - 1, tier_a[keep] - 1), (weight * (1 - a_share))[keep]
    )
    return prompts, wins
