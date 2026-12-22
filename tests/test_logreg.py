"""Tests for the linear baseline router (routers/logreg): math first, then the router."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from llmrouter.data.split import split_prompt_ids
from llmrouter.data.tiers import tier_battles
from llmrouter.embeddings.providers import HashingEmbedder
from llmrouter.evaluation import metrics
from llmrouter.evaluation.benchmarks import pair_benchmark
from llmrouter.registry import ROUTERS
from llmrouter.routers import Router, unique_prompts
from llmrouter.routers.logreg import linear_bt


def test_gradient_matches_finite_differences() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, 3))
    wins = rng.random((6, 4, 4))
    wins[:, np.arange(4), np.arange(4)] = 0
    weights, bias = rng.normal(size=(3, 4)), rng.normal(size=4)
    _, g_weights, g_bias = linear_bt.loss_and_grad(x, wins, weights, bias, l2=0.1)
    eps = 1e-6
    for index in [(0, 0), (2, 3), (1, 1)]:
        bumped = weights.copy()
        bumped[index] += eps
        up = linear_bt.loss_and_grad(x, wins, bumped, bias, 0.1)[0]
        bumped[index] -= 2 * eps
        down = linear_bt.loss_and_grad(x, wins, bumped, bias, 0.1)[0]
        assert g_weights[index] == pytest.approx((up - down) / (2 * eps), abs=1e-6)
    bumped_bias = bias.copy()
    bumped_bias[2] += eps
    up = linear_bt.loss_and_grad(x, wins, weights, bumped_bias, 0.1)[0]
    bumped_bias[2] -= 2 * eps
    down = linear_bt.loss_and_grad(x, wins, weights, bumped_bias, 0.1)[0]
    assert g_bias[2] == pytest.approx((up - down) / (2 * eps), abs=1e-6)


def test_two_tiers_equal_weighted_logistic_regression() -> None:
    """With two tiers the fit is an L2 logistic regression on 'tier 2 beats tier 1'.

    Ours: mean weighted loss + l2/2 (|w1|^2 + |w2|^2) = ... + l2/4 |w2 - w1|^2 at the optimum,
    which is sklearn's objective with C = 2 / (l2 * total weight). Tolerance 1e-4.
    """
    rng = np.random.default_rng(1)
    n, dim, l2 = 80, 4, 0.05
    x = rng.normal(size=(n, dim))
    true = 1 / (1 + np.exp(-(x @ np.array([1.5, -1.0, 0.5, 0.0]) + 0.3)))
    wins = np.zeros((n, 2, 2))
    wins[:, 1, 0] = true * rng.uniform(0.5, 1.5, n)
    wins[:, 0, 1] = (1 - true) * rng.uniform(0.5, 1.5, n)
    weights, bias = linear_bt.fit_linear_bt(x, wins, l2=l2, max_iter=2000, tol=1e-12)
    ours = linear_bt.tier_logits(x, weights, bias)
    margin = ours[:, 1] - ours[:, 0]

    features = np.vstack([x, x])
    target = np.r_[np.ones(n), np.zeros(n)]
    sample_weight = np.r_[wins[:, 1, 0], wins[:, 0, 1]]
    reference = LogisticRegression(C=2 / (l2 * wins.sum()), tol=1e-12, max_iter=10_000)
    reference.fit(features, target, sample_weight=sample_weight)
    expected = reference.decision_function(x)
    assert margin == pytest.approx(expected, abs=1e-4)
    assert bias.mean() == pytest.approx(0.0, abs=1e-12)


def test_fit_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="same number of rows"):
        linear_bt.fit_linear_bt(np.zeros((2, 3)), np.ones((3, 2, 2)))
    with pytest.raises(ValueError, match="l2"):
        linear_bt.fit_linear_bt(np.zeros((2, 3)), np.ones((2, 2, 2)), l2=-1)
    with pytest.raises(ValueError, match="no tier games"):
        linear_bt.fit_linear_bt(np.zeros((2, 3)), np.zeros((2, 2, 2)))


def test_router_beats_random_and_roundtrips(
    tmp_path: Path, correctness: pd.DataFrame, tiers: dict[str, int], embedder: HashingEmbedder
) -> None:
    splits = split_prompt_ids(correctness["prompt_id"], {"train": 0.7, "test": 0.3}, seed=0)
    split = correctness["prompt_id"].map(splits)
    battles = tier_battles(correctness.loc[split == "train"], tiers)
    router = ROUTERS.create("logreg", l2=1e-3)
    router.fit(battles, embedder.embed(unique_prompts(battles)), embedder)
    bench, strong, weak = pair_benchmark(
        correctness.loc[split == "test"], "tier:5", "tier:2", tiers
    )
    prompts = bench["prompt"].tolist()
    scores = router.strong_win_rate(prompts, strong.tier, weak.tier)
    apgr = metrics.apgr(scores, bench["strong_score"].to_numpy(), bench["weak_score"].to_numpy())
    assert apgr > 0.6

    router.save(tmp_path / "router")
    loaded = Router.load(tmp_path / "router", embedder)
    assert loaded.l2 == 1e-3  # type: ignore[attr-defined]
    assert np.allclose(loaded.tier_scores(prompts), router.tier_scores(prompts))
    assert loaded.tier_scores([]).shape == (0, 5)
    with pytest.raises(ValueError, match="not fitted"):
        ROUTERS.create("logreg").tier_scores(prompts)
