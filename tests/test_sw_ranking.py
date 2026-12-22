"""Tests for the SW ranking router (routers/sw_ranking): math first, then the router."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from llmrouter.embeddings.providers import HashingEmbedder
from llmrouter.evaluation import metrics
from llmrouter.evaluation.benchmarks import pair_benchmark
from llmrouter.registry import ROUTERS
from llmrouter.routers import Router, unique_prompts
from llmrouter.routers.sw_ranking import bradley_terry as bt
from llmrouter.routers.sw_ranking.router import SWRankingRouter

HARD = "prove theorem integral matrix eigenvalue lemma polynomial induction"
EASY = "hello thanks friend weather weekend coffee morning greeting"
PROMPTS = [HARD, EASY, "how many apples are left in total"]


# ------------------------------------------------------------------------- math
def test_similarity_weights_formula() -> None:
    sims = np.array([[0.5, 0.25, 0.0]])
    normalised = bt.similarity_weights(sims, gamma=10.0, normalize_by_max=True)
    assert normalised[0] == pytest.approx([100.0, 10.0**1.5, 10.0], rel=1e-5)
    raw = bt.similarity_weights(sims, gamma=10.0, normalize_by_max=False)
    assert raw[0] == pytest.approx([10.0**1.5, 10.0**1.25, 10.0], rel=1e-5)
    with pytest.raises(ValueError, match="gamma"):
        bt.similarity_weights(sims, gamma=0.0)


def test_aggregate_prompt_wins_matches_a_plain_loop() -> None:
    rng = np.random.default_rng(0)
    prompt_wins = rng.random((6, 3, 3))
    weights = rng.random((2, 6))
    expected = np.zeros((2, 3, 3))
    for q in range(2):
        for p in range(6):
            expected[q] += weights[q, p] * prompt_wins[p]
    assert bt.aggregate_prompt_wins(weights, prompt_wins) == pytest.approx(expected)


def test_top_k_keeps_the_most_similar_prompts() -> None:
    sims = np.array([[0.1, 0.9, 0.5, 0.7]])
    weights = np.ones((1, 4))
    assert bt.top_k_weights(weights, sims, 2).tolist() == [[0.0, 1.0, 0.0, 1.0]]
    assert bt.top_k_weights(weights, sims, None) is weights
    assert bt.top_k_weights(weights, sims, 10) is weights
    with pytest.raises(ValueError, match="top_k"):
        bt.top_k_weights(weights, sims, 0)


def _p(strength: np.ndarray, strong: int, weak: int) -> np.ndarray:
    """P(tier index ``strong`` beats ``weak``) from Bradley-Terry strengths."""
    return Router.pair_probability(np.log(strength), strong + 1, weak + 1)


def test_bradley_terry_two_tiers_by_hand() -> None:
    # Tier 0 beats tier 1 three times out of four -> MLE P(0 beats 1) = 0.75 exactly.
    wins = np.array([[[0.0, 3.0], [1.0, 0.0]]])
    strength = bt.fit_bradley_terry_batch(wins)
    assert _p(strength, 0, 1)[0] == pytest.approx(0.75, abs=1e-8)
    assert _p(strength, 1, 0)[0] == pytest.approx(0.25, abs=1e-8)


def test_bradley_terry_matches_logistic_regression() -> None:
    rng = np.random.default_rng(1)
    n_tiers = 5
    wins = rng.uniform(0.5, 6.0, size=(4, n_tiers, n_tiers))
    wins[:, np.arange(n_tiers), np.arange(n_tiers)] = 0.0
    strength = bt.fit_bradley_terry_batch(wins, tol=1e-12)

    pairs = [(i, j) for i in range(n_tiers) for j in range(n_tiers) if i != j]
    design = np.zeros((2 * len(pairs), n_tiers))
    target = np.zeros(2 * len(pairs))
    for row, (i, j) in enumerate(pairs):  # row: "i beat j"; mirrored row: "j lost to i"
        design[2 * row, [i, j]] = [1.0, -1.0]
        target[2 * row] = 1.0
        design[2 * row + 1, [j, i]] = [1.0, -1.0]
    for q in range(len(wins)):
        sample_weight = np.repeat([wins[q, i, j] for i, j in pairs], 2)
        model = LogisticRegression(fit_intercept=False, C=np.inf, tol=1e-10, max_iter=5000)
        model.fit(design, target, sample_weight=sample_weight)
        theta = model.coef_[0]
        expected = 1.0 / (1.0 + np.exp(-(theta[0] - theta[3])))
        assert _p(strength, 0, 3)[q] == pytest.approx(expected, abs=1e-4)


def test_bradley_terry_handles_unplayed_and_winless_tiers() -> None:
    wins = np.zeros((1, 3, 3))
    wins[0, 0, 1] = 5.0  # tier 1 never wins, tier 2 never plays
    strength = bt.fit_bradley_terry_batch(wins, max_iter=200)
    assert np.all(np.isfinite(strength)) and np.all(strength > 0)
    assert _p(strength, 0, 1)[0] > 0.99
    with_prior = bt.fit_bradley_terry_batch(wins, prior=0.5)
    assert 0.5 < _p(with_prior, 0, 1)[0] < 0.99


# ----------------------------------------------------------------------- router
def _battles(rows: list[tuple[str, str]]) -> pd.DataFrame:
    """Battles between tier 2 (model_a) and tier 1 (model_b) from (prompt, winner) rows."""
    frame = pd.DataFrame(rows, columns=["prompt", "winner"])
    frame["model_a"], frame["model_b"] = "tier-2", "tier-1"
    frame["source"], frame["weight"] = "test", 1.0
    frame["tier_a"], frame["tier_b"] = 2, 1
    return frame


def _fit(battles: pd.DataFrame, embedder: HashingEmbedder, **params: object) -> Router:
    router = ROUTERS.create("sw_ranking", **params)
    router.fit(battles, embedder.embed(unique_prompts(battles)), embedder)
    return router


def test_router_prefers_strong_where_strong_wins(embedder: HashingEmbedder) -> None:
    rows = [(f"{HARD} case {i}", "model_a") for i in range(8)]
    rows += [(f"{HARD} case {i} again", "model_b") for i in range(2)]
    rows += [(f"{EASY} case {i}", "model_a") for i in range(5)]
    rows += [(f"{EASY} case {i} again", "model_b") for i in range(5)]
    router = _fit(_battles(rows), embedder)
    p = router.strong_win_rate([f"{HARD} new", f"{EASY} new"], 2, 1)
    assert p.shape == (2,) and p.dtype == np.float64
    assert np.all((p > 0.5 - 1e-9) & (p < 1.0))
    assert p[0] > p[1] + 0.05
    assert router.strong_win_rate([], 2, 1).shape == (0,)
    assert router.tier_scores([]).shape == (0, 2)
    details = router.explain([f"{HARD} new"], 2, 1)
    assert details[0]["p_strong"] == pytest.approx(p[0]) and details[0]["max_similarity"] > 0.5


def test_router_is_monotone_in_strong_wins(embedder: HashingEmbedder) -> None:
    def p_with(n_strong_wins: int) -> float:
        rows = [(f"{HARD} case {i}", "model_a" if i < n_strong_wins else "model_b")
                for i in range(10)]  # fmt: skip
        return float(_fit(_battles(rows), embedder).strong_win_rate([HARD], 2, 1)[0])

    values = [p_with(n) for n in (2, 5, 8)]
    assert values[0] < values[1] < values[2]


def test_router_uniform_weights_equal_global_win_rate(embedder: HashingEmbedder) -> None:
    rows = [(f"{HARD} case {i}", "model_a") for i in range(6)]
    rows += [(f"{EASY} case {i}", "model_b") for i in range(3)]
    rows += [(f"{EASY} tie {i}", "tie") for i in range(2)]
    # gamma = 1 makes every weight 1, so P(strong) is the plain win share (6 + 1) / 11.
    router = _fit(_battles(rows), embedder, gamma=1.0)
    assert router.strong_win_rate([HARD, EASY], 2, 1) == pytest.approx([7 / 11, 7 / 11], abs=1e-6)


def test_router_matches_per_battle_sum(embedder: HashingEmbedder) -> None:
    """Grouping battles per prompt gives the same result as one battle row at a time."""
    rows = [(f"{HARD} case {i % 3}", "model_a" if i % 4 else "model_b") for i in range(12)]
    rows += [(f"{EASY} case {i % 2}", "tie" if i % 3 else "model_b") for i in range(8)]
    battles = _battles(rows)
    router = _fit(battles, embedder, gamma=5.0)
    query = [f"{HARD} query"]
    sims = embedder.embed(query) @ embedder.embed(battles["prompt"].tolist()).T
    sims = (
        sims
        / np.linalg.norm(embedder.embed(query))
        / np.linalg.norm(embedder.embed(battles["prompt"].tolist()), axis=1)
    )
    weights = bt.similarity_weights(sims, 5.0, True)[0]
    share = battles["winner"].map({"model_a": 1.0, "tie": 0.5, "model_b": 0.0}).to_numpy()
    expected = (weights * share).sum() / weights.sum()  # two tiers: BT MLE = weighted share
    assert router.strong_win_rate(query, 2, 1)[0] == pytest.approx(expected, abs=1e-5)


def test_router_ignores_same_tier_battles(embedder: HashingEmbedder) -> None:
    base = _battles([(f"{HARD} case {i}", "model_a" if i < 3 else "model_b") for i in range(5)])
    extra = base.head(3).assign(model_b="tier-2b", tier_b=2, winner="model_b")
    both = pd.concat([base, extra], ignore_index=True)
    assert _fit(both, embedder).strong_win_rate([HARD], 2, 1) == pytest.approx(
        _fit(base, embedder).strong_win_rate([HARD], 2, 1)
    )


def test_router_uses_any_tier_pair(tier_battles: pd.DataFrame, embedder: HashingEmbedder) -> None:
    router = _fit(tier_battles, embedder)
    scores = router.tier_scores(PROMPTS)
    assert scores.shape == (len(PROMPTS), 5)
    for strong, weak in [(5, 1), (4, 2), (3, 2)]:
        p = router.strong_win_rate(PROMPTS, strong, weak)
        assert p == pytest.approx(Router.pair_probability(scores, strong, weak))
    with pytest.raises(ValueError, match="higher"):
        router.strong_win_rate(PROMPTS, 2, 4)


def test_router_save_load_and_embedder_check(tmp_path: Path, embedder: HashingEmbedder) -> None:
    rows = [(f"{HARD} case {i}", "model_a" if i % 3 else "model_b") for i in range(9)]
    router = _fit(_battles(rows), embedder, gamma=5.0, top_k=4, store_dtype="float16")
    router.save(tmp_path / "router")
    loaded = Router.load(tmp_path / "router", embedder)
    assert isinstance(loaded, SWRankingRouter) and (loaded.gamma, loaded.top_k) == (5.0, 4)
    prompts = [HARD, EASY]
    assert np.array_equal(
        loaded.strong_win_rate(prompts, 2, 1), router.strong_win_rate(prompts, 2, 1)
    )
    with pytest.raises(ValueError, match="fit with embedder"):
        Router.load(tmp_path / "router", HashingEmbedder(dim=128))


def test_router_rejects_bad_input(embedder: HashingEmbedder) -> None:
    battles = _battles([(f"{HARD} case {i}", "model_a") for i in range(4)])
    router = ROUTERS.create("sw_ranking")
    with pytest.raises(ValueError, match="one row per distinct prompt"):
        router.fit(battles, embedder.embed(["x"]), embedder)
    with pytest.raises(ValueError, match="not fitted"):
        router.tier_scores([HARD])
    with pytest.raises(ValueError, match="store_dtype"):
        ROUTERS.create("sw_ranking", store_dtype="int8")
    with pytest.raises(ValueError, match="top_k"):
        ROUTERS.create("sw_ranking", top_k=0)


def test_router_beats_random_on_synthetic_data(
    correctness: pd.DataFrame, tiers: dict[str, int], embedder: HashingEmbedder
) -> None:
    from llmrouter.data.split import split_prompt_ids
    from llmrouter.data.tiers import tier_battles

    splits = split_prompt_ids(correctness["prompt_id"], {"train": 0.7, "test": 0.3}, seed=0)
    split = correctness["prompt_id"].map(splits)
    router = _fit(tier_battles(correctness.loc[split == "train"], tiers), embedder)
    bench, strong, weak = pair_benchmark(
        correctness.loc[split == "test"], "tier:5", "tier:2", tiers
    )
    scores = router.strong_win_rate(bench["prompt"].tolist(), strong.tier, weak.tier)
    apgr = metrics.apgr(scores, bench["strong_score"].to_numpy(), bench["weak_score"].to_numpy())
    assert apgr > 0.6
