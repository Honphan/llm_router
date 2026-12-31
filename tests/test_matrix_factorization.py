"""Tests for the matrix factorization router: math first, then the router."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from llmrouter.data.split import split_prompt_ids
from llmrouter.data.tiers import tier_battles
from llmrouter.embeddings.providers import HashingEmbedder
from llmrouter.evaluation import metrics
from llmrouter.evaluation.benchmarks import pair_benchmark
from llmrouter.registry import ROUTERS
from llmrouter.routers import Router, unique_prompts
from llmrouter.routers.logreg import linear_bt
from llmrouter.routers.matrix_factorization import bilinear


def _soft_wins(theta: np.ndarray) -> np.ndarray:
    """Win matrices whose expected outcome is exactly ``sigmoid(theta_i - theta_j)``."""
    wins = 1.0 / (1.0 + np.exp(-(theta[:, :, None] - theta[:, None, :])))
    k = theta.shape[1]
    wins[:, np.arange(k), np.arange(k)] = 0.0
    return wins


def test_tier_logits_by_hand() -> None:
    params = bilinear.BilinearParams(
        proj=np.array([[1.0, 0.0], [0.0, 2.0]]),
        bias=np.array([0.5, -1.0]),
        tiers=np.array([[3.0, 4.0], [0.0, 2.0]]),  # normalised: (0.6, 0.8) and (0, 1)
        out=np.array([1.0, 0.5]),
    )
    # x = (1, 2): proj @ x + bias = (1.5, 3.0)
    # tier 1: 1 * 0.6 * 1.5 + 0.5 * 0.8 * 3 = 2.1 ; tier 2: 0.5 * 1 * 3 = 1.5
    assert bilinear.tier_logits(np.array([[1.0, 2.0]]), params) == pytest.approx(
        np.array([[2.1, 1.5]])
    )


def test_factorization_represents_any_linear_model() -> None:
    """With dim >= n_tiers, one-hot tier vectors reproduce an arbitrary linear score."""
    rng = np.random.default_rng(0)
    weights, bias = rng.normal(size=(7, 5)), rng.normal(size=5)
    params = bilinear.BilinearParams(proj=weights.T, bias=bias, tiers=np.eye(5), out=np.ones(5))
    x = rng.normal(size=(20, 7))
    assert np.allclose(bilinear.tier_logits(x, params), linear_bt.tier_logits(x, weights, bias))


def test_fit_matches_the_linear_optimum() -> None:
    """Almost unregularised, the fit reaches the convex linear solution (tolerance 0.02)."""
    pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 4))
    noise = 0.3 * rng.normal(size=(200, 3))
    wins = _soft_wins(x @ rng.normal(size=(4, 3)) + rng.normal(size=3) + noise)
    params, history = bilinear.fit_bilinear(
        x, wins, dim=8, lr=0.01, weight_decay=0.0, batch_size=200, epochs=1500
    )
    ours = bilinear.tier_logits(x, params)
    reference = linear_bt.tier_logits(x, *linear_bt.fit_linear_bt(x, wins, l2=0.0))
    for strong, weak in [(2, 1), (3, 1), (3, 2)]:
        assert Router.pair_probability(ours, strong, weak) == pytest.approx(
            Router.pair_probability(reference, strong, weak), abs=0.02
        )
    assert history[-1] < history[0]


def test_fit_is_reproducible_and_keeps_global_rng() -> None:
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    x, wins = rng.normal(size=(50, 4)), _soft_wins(rng.normal(size=(50, 3)))

    def fit(seed: int) -> np.ndarray:
        params, _ = bilinear.fit_bilinear(x, wins, dim=8, epochs=3, noise_std=0.1, seed=seed)
        return bilinear.tier_logits(x, params)

    before = torch.random.get_rng_state()
    first = fit(0)
    assert torch.equal(before, torch.random.get_rng_state())
    assert np.array_equal(first, fit(0))
    assert not np.allclose(first, fit(1))


def test_fit_leaves_no_subnormals_and_restores_cpu_mode() -> None:
    """Factors that weight decay kills must become 0: subnormals made real fits 40x slower."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    x, wins = rng.normal(size=(64, 4)), _soft_wins(rng.normal(size=(64, 3)))
    x[:, 0] = 0.0  # no gradient from the data, only weight decay

    def flushing() -> bool:
        return bool((torch.tensor([1e-40]) * 1.0 == 0).item())

    before = flushing()
    params, _ = bilinear.fit_bilinear(
        x, wins, dim=8, lr=0.01, weight_decay=0.1, batch_size=8, epochs=300
    )
    assert flushing() == before
    dead = np.abs(params.proj[:, 0])
    assert np.median(dead) < 1e-30  # the case really occurs
    assert not ((dead > 0) & (dead < np.finfo(np.float32).tiny)).any()


def test_fit_rejects_bad_input() -> None:
    x, wins = np.zeros((2, 3)), np.ones((2, 2, 2))
    with pytest.raises(ValueError, match="same number of rows"):
        bilinear.fit_bilinear(x, np.ones((3, 2, 2)))
    with pytest.raises(ValueError, match="epochs"):
        bilinear.fit_bilinear(x, wins, epochs=0)
    with pytest.raises(ValueError, match="noise_std"):
        bilinear.fit_bilinear(x, wins, noise_std=-0.1)
    with pytest.raises(ValueError, match="no tier games"):
        bilinear.fit_bilinear(x, np.zeros((2, 2, 2)))


def test_saved_router_scores_without_torch(tmp_path: Path) -> None:
    """The API must import, load and score a fitted router where PyTorch is not installed."""
    code = """
import sys
sys.modules["torch"] = None  # any "import torch" now raises ImportError
import numpy as np
from llmrouter.embeddings.providers import HashingEmbedder
from llmrouter.registry import ROUTERS
from llmrouter.routers import Router
from llmrouter.routers.matrix_factorization.bilinear import BilinearParams
router, embedder = ROUTERS.create("matrix_factorization", dim=2), HashingEmbedder(dim=8)
router.n_tiers, router._embedder, router._embedder_name = 3, embedder, embedder.name
router._params = BilinearParams(np.ones((2, 8)), np.ones(2), np.ones((3, 2)), np.ones(2))
router.save(sys.argv[1])
assert Router.load(sys.argv[1], embedder).tier_scores(["a question"]).shape == (1, 3)
"""
    done = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], check=False, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr


def test_router_beats_random_and_roundtrips(
    tmp_path: Path, correctness: pd.DataFrame, tiers: dict[str, int], embedder: HashingEmbedder
) -> None:
    pytest.importorskip("torch")
    splits = split_prompt_ids(correctness["prompt_id"], {"train": 0.7, "test": 0.3}, seed=0)
    split = correctness["prompt_id"].map(splits)
    battles = tier_battles(correctness.loc[split == "train"], tiers)
    # A category oracle tops out near 0.615 on these 72 questions; 30 epochs underfit.
    router = ROUTERS.create("matrix_factorization", dim=16, lr=0.01, epochs=100, init_seed=3)
    router.fit(battles, embedder.embed(unique_prompts(battles)), embedder)
    bench, strong, weak = pair_benchmark(
        correctness.loc[split == "test"], "tier:5", "tier:2", tiers
    )
    prompts = bench["prompt"].tolist()
    scores = router.strong_win_rate(prompts, strong.tier, weak.tier)
    apgr = metrics.apgr(scores, bench["strong_score"].to_numpy(), bench["weak_score"].to_numpy())
    assert apgr > 0.6
    assert router.tier_scores(prompts).shape == (len(prompts), 5)
    assert router.strong_win_rate(prompts, 4, 1).mean() > 0.5  # higher tier wins on average

    router.save(tmp_path / "router")
    loaded = Router.load(tmp_path / "router", embedder)
    assert loaded.get_params() == router.get_params()
    assert np.array_equal(loaded.tier_scores(prompts), router.tier_scores(prompts))
    assert loaded.tier_scores([]).shape == (0, 5)
    with pytest.raises(ValueError, match="embedder"):
        Router.load(tmp_path / "router", HashingEmbedder(dim=32))


def test_unfitted_router_raises(tmp_path: Path) -> None:
    router = ROUTERS.create("matrix_factorization")
    with pytest.raises(ValueError, match="not fitted"):
        router.tier_scores(["a question"])
    with pytest.raises(ValueError, match="not fitted"):
        router.save(tmp_path / "router")
