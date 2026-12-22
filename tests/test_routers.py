"""Tests for the Router interface (routers/base.py) and the random baseline."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from llmrouter.embeddings import Embedder
from llmrouter.embeddings.providers import HashingEmbedder
from llmrouter.evaluation import metrics
from llmrouter.evaluation.benchmarks import pair_benchmark
from llmrouter.registry import ROUTERS
from llmrouter.routers import Router, unique_prompts
from llmrouter.routers.base import sigmoid
from llmrouter.routers.random.router import RandomRouter


@ROUTERS.register("_test_projection")
class ProjectionRouter(Router):
    """Minimal embedding router used to exercise the base-class contract."""

    def __init__(self, seed: int = 0, scale: float = 1.0) -> None:
        super().__init__(seed)
        self.scale = scale
        self.direction: NDArray[np.float64] | None = None

    def fit(self, battles: pd.DataFrame, embeddings: Any, embedder: Embedder | None) -> None:
        super().fit(battles, embeddings, embedder)
        self.direction = np.asarray(embeddings, dtype=np.float64).mean(axis=0)

    def tier_scores(self, prompts: Sequence[str]) -> NDArray[np.float64]:
        assert self._embedder is not None and self.direction is not None
        x = self.scale * (self._embedder.embed(prompts) @ self.direction)
        return x[:, None] * np.arange(1, self.n_tiers + 1)[None, :]

    def get_params(self) -> dict[str, Any]:
        return {**super().get_params(), "scale": self.scale}

    def _save_state(self, path: Path) -> None:
        np.save(path / "direction.npy", self.direction)

    def _load_state(self, path: Path) -> None:
        self.direction = np.load(path / "direction.npy")


PROMPTS = ["prove the theorem by induction", "recipe for garlic pasta", "hello my friend today"]


def _random(seed: int = 0, n_tiers: int = 5) -> Router:
    return ROUTERS.create("random", seed=seed, n_tiers=n_tiers)


def _fitted(battles: pd.DataFrame, embedder: HashingEmbedder) -> Router:
    router = ROUTERS.create("_test_projection", scale=2.0)
    router.fit(battles, embedder.embed(unique_prompts(battles)), embedder)
    return router


# ----------------------------------------------------------------- base helpers
def test_sigmoid_is_stable() -> None:
    values = sigmoid(np.array([-1000.0, -1.0, 0.0, 1.0, 1000.0]))
    assert values == pytest.approx([0.0, 1 / (1 + np.e), 0.5, 1 / (1 + np.exp(-1)), 1.0])


def test_pair_probability_uses_tier_columns() -> None:
    scores = np.array([[0.0, 1.0, 3.0], [2.0, 2.0, 2.0]])
    p = Router.pair_probability(scores, strong_tier=3, weak_tier=1)
    assert p == pytest.approx([1 / (1 + np.exp(-3.0)), 0.5])


def test_check_pair_rejects_bad_pairs() -> None:
    router = _random(n_tiers=5)
    router.check_pair(5, 2)
    with pytest.raises(ValueError, match="higher"):
        router.check_pair(2, 2)
    with pytest.raises(ValueError, match="higher"):
        router.check_pair(2, 4)
    with pytest.raises(ValueError, match="outside"):
        router.check_pair(6, 1)


def test_check_probabilities_rejects_bad_output() -> None:
    with pytest.raises(ValueError, match="shape"):
        Router.check_probabilities(np.array([0.5]), 2)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        Router.check_probabilities(np.array([0.5, np.nan]), 2)


# ----------------------------------------------------------------------- random
def test_random_output_contract() -> None:
    router = _random()
    p = router.strong_win_rate(PROMPTS, 5, 2)
    assert p.shape == (3,) and p.dtype == np.float64
    assert np.all((p > 0) & (p < 1))
    assert router.strong_win_rate([], 5, 2).shape == (0,)
    assert router.tier_scores(PROMPTS).shape == (3, 5)


def test_random_adjacent_tiers_are_uniform_and_pairs_share_the_ranking() -> None:
    router = _random()
    prompts = [f"prompt number {i}" for i in range(5000)]
    p = router.strong_win_rate(prompts, 3, 2)
    assert p.mean() == pytest.approx(0.5, abs=0.02)
    assert np.histogram(p, bins=10, range=(0, 1))[0].min() > 400
    far = router.strong_win_rate(prompts, 5, 1)
    assert np.array_equal(np.argsort(p, kind="stable"), np.argsort(far, kind="stable"))


def test_random_depends_on_seed_and_prompt_not_order() -> None:
    router = _random(seed=1)
    forward = router.strong_win_rate(PROMPTS, 5, 1)
    backward = router.strong_win_rate(PROMPTS[::-1], 5, 1)
    assert np.array_equal(forward, backward[::-1])
    assert not np.array_equal(forward, _random(seed=2).strong_win_rate(PROMPTS, 5, 1))


def test_random_router_apgr_is_about_half(correctness: pd.DataFrame, tiers: dict[str, int]) -> None:
    bench, strong, weak = pair_benchmark(correctness, "tier:5", "tier:2", tiers)
    values = [
        metrics.apgr(
            _random(seed).strong_win_rate(bench["prompt"].tolist(), strong.tier, weak.tier),
            bench["strong_score"].to_numpy(),
            bench["weak_score"].to_numpy(),
        )
        for seed in range(30)
    ]
    assert np.mean(values) == pytest.approx(0.5, abs=0.03)


def test_route_uses_greater_or_equal_alpha() -> None:
    router = _random()
    p = router.strong_win_rate(PROMPTS, 5, 2)
    alpha = float(np.sort(p)[1])
    assert router.route(PROMPTS, 5, 2, alpha).tolist() == (p >= alpha).tolist()
    assert router.route(PROMPTS, 5, 2, 0.0).all() and not router.route(PROMPTS, 5, 2, 1.0).any()
    assert [d["p_strong"] for d in router.explain(PROMPTS, 5, 2)] == p.tolist()


def test_random_fit_records_tiers_and_roundtrips(
    tmp_path: Path, tier_battles: pd.DataFrame
) -> None:
    router = ROUTERS.create("random", seed=7)
    router.fit(tier_battles, None, None)
    assert router.n_tiers == 5
    router.save(tmp_path / "router")
    loaded = Router.load(tmp_path / "router")
    assert isinstance(loaded, RandomRouter) and (loaded.seed, loaded.n_tiers) == (7, 5)
    assert np.array_equal(
        loaded.strong_win_rate(PROMPTS, 4, 1), router.strong_win_rate(PROMPTS, 4, 1)
    )


def test_unfitted_random_router_refuses() -> None:
    with pytest.raises(ValueError, match="not fitted"):
        ROUTERS.create("random").tier_scores(PROMPTS)


# ------------------------------------------------------ embedding routers (base)
def test_embedding_router_save_load_roundtrip(
    tmp_path: Path, tier_battles: pd.DataFrame, embedder: HashingEmbedder
) -> None:
    router = _fitted(tier_battles, embedder)
    router.save(tmp_path / "router")
    loaded = Router.load(tmp_path / "router", embedder)
    assert loaded.scale == 2.0 and loaded.n_tiers == 5  # type: ignore[attr-defined]
    assert np.allclose(loaded.strong_win_rate(PROMPTS, 5, 1), router.strong_win_rate(PROMPTS, 5, 1))


def test_load_rejects_different_or_missing_embedder(
    tmp_path: Path, tier_battles: pd.DataFrame, embedder: HashingEmbedder
) -> None:
    _fitted(tier_battles, embedder).save(tmp_path / "router")
    with pytest.raises(ValueError, match="fit with embedder"):
        Router.load(tmp_path / "router", HashingEmbedder(dim=128))
    with pytest.raises(ValueError, match="fit with embedder"):
        Router.load(tmp_path / "router")


def test_load_rejects_wrong_class_and_schema_version(tmp_path: Path) -> None:
    _random().save(tmp_path / "router")
    with pytest.raises(TypeError, match="not a ProjectionRouter"):
        ProjectionRouter.load(tmp_path / "router")
    meta = tmp_path / "router" / "meta.json"
    meta.write_text(
        meta.read_text(encoding="utf-8").replace('"schema_version": 2', '"schema_version": 99')
    )
    with pytest.raises(ValueError, match="schema version"):
        Router.load(tmp_path / "router")


def test_fit_checks_its_input(tier_battles: pd.DataFrame, embedder: HashingEmbedder) -> None:
    router = ROUTERS.create("_test_projection")
    with pytest.raises(ValueError, match="needs embeddings"):
        router.fit(tier_battles, None, None)
    with pytest.raises(ValueError, match="one row per distinct prompt"):
        router.fit(tier_battles, embedder.embed(["only one"]), embedder)
    with pytest.raises(ValueError, match="tier_a"):
        router.fit(tier_battles.drop(columns=["tier_a"]), None, None)
