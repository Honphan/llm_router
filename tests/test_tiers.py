"""Tests for data/tiers.py: accuracy -> tiers, tier battles, per-prompt win tensors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from llmrouter.data.tiers import (
    assign_tiers,
    battles_to_tensor,
    compute_tiers,
    exclude_models,
    model_accuracy,
    tier_battles,
    tier_correctness,
    tier_members,
)
from synthetic import SPECIALIST, model_abilities


def _table(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    """Correctness rows from (prompt_id, model, correct); prompt text = 'text of <id>'."""
    frame = pd.DataFrame(rows, columns=["prompt_id", "model", "correct"])
    frame["prompt"] = "text of " + frame["prompt_id"]
    frame["category"] = "c"
    return frame[["prompt_id", "prompt", "category", "model", "correct"]]


# ------------------------------------------------------------------------ tiers
def test_model_accuracy() -> None:
    table = _table([("q1", "a", 1), ("q2", "a", 0), ("q1", "b", 1), ("q2", "b", 1)])
    assert model_accuracy(table) == {"a": 0.5, "b": 1.0}


def test_exclude_models_by_regex() -> None:
    kept, excluded = exclude_models(
        ["meta/Llama-3-8B", "deepseek/deepseek-math-7b", "x/MetaMath-7B", "EleutherAI/llemma_7b"],
        ["math", "llemma"],
    )
    assert kept == ["meta/Llama-3-8B"]
    assert excluded == ["deepseek/deepseek-math-7b", "x/MetaMath-7B", "EleutherAI/llemma_7b"]


def test_compute_tiers_is_ascending_and_clusters() -> None:
    scores = {"a": 0.80, "b": 0.79, "c": 0.55, "d": 0.54, "e": 0.53, "f": 0.20}
    assert compute_tiers(scores, n_tiers=3) == {"a": 3, "b": 3, "c": 2, "d": 2, "e": 2, "f": 1}


def test_compute_tiers_minimises_within_tier_variance_brute_force() -> None:
    values = [1.0, 3.9, 4.0, 7.0, 7.5, 9.0, 10.0]
    tiers = compute_tiers({f"m{i}": v for i, v in enumerate(values)}, n_tiers=3)

    def sse(cuts: tuple[int, int]) -> float:
        parts = [values[: cuts[0]], values[cuts[0] : cuts[1]], values[cuts[1] :]]
        return sum(float(np.sum((np.array(p) - np.mean(p)) ** 2)) for p in parts)

    best = min(((i, j) for i in range(1, 6) for j in range(i + 1, 7)), key=sse)
    expected = [1] * best[0] + [2] * (best[1] - best[0]) + [3] * (7 - best[1])
    assert [tiers[f"m{i}"] for i in range(7)] == expected


def test_compute_tiers_with_fewer_models_than_tiers() -> None:
    assert compute_tiers({"a": 0.9, "b": 0.1}, n_tiers=5) == {"a": 2, "b": 1}
    with pytest.raises(ValueError):
        compute_tiers({}, n_tiers=3)
    with pytest.raises(ValueError):
        compute_tiers({"a": 1.0}, n_tiers=0)


def test_synthetic_tiers_follow_ability(tiers: dict[str, int]) -> None:
    abilities = model_abilities()
    assert SPECIALIST not in tiers
    ordered = sorted(tiers, key=lambda m: abilities[m])
    assert [tiers[m] for m in ordered] == sorted(tiers[m] for m in ordered)
    assert set(tiers.values()) == {1, 2, 3, 4, 5}
    assert list(tier_members(tiers)) == [1, 2, 3, 4, 5]


# ---------------------------------------------------------------------- battles
def test_tier_battle_weights_by_hand() -> None:
    # One question; tier 1 = {w1, w2} (one right) -> p1 = 0.5; tier 2 = {s} right -> p2 = 1.
    table = _table([("q1", "w1", 1), ("q1", "w2", 0), ("q1", "s", 1)])
    tiers = {"w1": 1, "w2": 1, "s": 2}
    shares = tier_correctness(table, tiers)
    assert shares[[1, 2]].to_numpy().tolist() == [[0.5, 1.0]]

    battles = tier_battles(table, tiers, tie_policy="half")
    outcome = dict(zip(battles["winner"], battles["weight"], strict=True))
    # tier 2 wins p2 (1 - p1) = 0.5; tier 1 never wins (weight 0 row omitted); tie 0.5.
    assert outcome == pytest.approx({"model_a": 0.5, "tie": 0.5})
    assert set(battles["model_a"]) == {"tier-2"} and set(battles["tier_b"]) == {1}

    dropped = tier_battles(table, tiers, tie_policy="drop")
    assert dropped["winner"].tolist() == ["model_a"]
    with pytest.raises(ValueError, match="tie_policy"):
        tier_battles(table, tiers, tie_policy="maybe")


def test_tier_battles_cover_every_pair_and_sum_to_one(
    tier_battles: pd.DataFrame, correctness: pd.DataFrame
) -> None:
    per_question_pair = tier_battles.groupby(["prompt_id", "tier_a", "tier_b"])["weight"].sum()
    assert per_question_pair.to_numpy() == pytest.approx(1.0)
    pairs = {(a, b) for _, a, b in per_question_pair.index}
    assert pairs == {(hi, lo) for lo in range(1, 6) for hi in range(lo + 1, 6)}
    assert tier_battles["prompt_id"].nunique() == correctness["prompt_id"].nunique()
    assert (tier_battles["tier_a"] > tier_battles["tier_b"]).all()


def test_tier_battles_ignore_untiered_models() -> None:
    table = _table([("q1", "a", 1), ("q1", "b", 0), ("q1", "specialist", 1)])
    battles = tier_battles(table, {"a": 2, "b": 1})
    assert set(battles["model_a"]) | set(battles["model_b"]) == {"tier-1", "tier-2"}


def test_assign_tiers_adds_columns() -> None:
    battles = pd.DataFrame(
        [{"prompt": "p", "model_a": "A", "model_b": "B", "winner": "tie", "source": "t",
          "weight": 1.0}]
    )  # fmt: skip
    out = assign_tiers(battles, {"A": 5, "B": 1})
    assert (out["tier_a"].item(), out["tier_b"].item()) == (5, 1)
    with pytest.raises(ValueError, match="without a tier"):
        assign_tiers(battles, {"A": 1})


def test_battles_to_tensor_matches_a_plain_loop() -> None:
    rng = np.random.default_rng(0)
    n, n_tiers = 200, 4
    tier_a = rng.integers(1, n_tiers + 1, n)
    tier_b = rng.integers(1, n_tiers + 1, n)
    battles = pd.DataFrame(
        {
            "prompt": rng.choice(["p1", "p2", "p3"], n),
            "model_a": "x",
            "model_b": "y",
            "winner": rng.choice(["model_a", "model_b", "tie"], n),
            "source": "t",
            "weight": rng.random(n) + 0.1,
            "tier_a": tier_a,
            "tier_b": tier_b,
        }
    )
    prompts, wins = battles_to_tensor(battles, n_tiers)
    assert prompts == ["p1", "p2", "p3"]
    expected = np.zeros((3, n_tiers, n_tiers))
    for row in battles.itertuples():
        if row.tier_a == row.tier_b:
            continue
        share = {"model_a": 1.0, "tie": 0.5, "model_b": 0.0}[row.winner]
        q = prompts.index(row.prompt)
        expected[q, row.tier_a - 1, row.tier_b - 1] += row.weight * share
        expected[q, row.tier_b - 1, row.tier_a - 1] += row.weight * (1 - share)
    assert wins == pytest.approx(expected)
    with pytest.raises(ValueError, match="1..3"):
        battles_to_tensor(battles, 3)


def test_assign_by_accuracy_picks_the_nearest_tier_mean() -> None:
    from llmrouter.data.tiers import assign_by_accuracy

    # binary-exact values so the tie is exact: tier means 0.25, 0.75, 0.875
    accuracy = {"a": 0.125, "b": 0.375, "c": 0.625, "d": 0.875, "e": 0.875}
    tiers = {"a": 1, "b": 1, "c": 2, "d": 2, "e": 3}
    new = {"x": 0.0625, "y": 0.625, "z": 0.9375, "tie": 0.5}
    assert assign_by_accuracy(accuracy, tiers, new) == {"x": 1, "y": 2, "z": 3, "tie": 1}
