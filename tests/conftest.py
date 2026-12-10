"""Shared fixtures: synthetic data only, nothing touches ``data/`` or ``experiments/``."""

from __future__ import annotations

import pandas as pd
import pytest

from llmrouter.data import tiers as tiers_mod
from llmrouter.embeddings.providers import HashingEmbedder
from synthetic import make_correctness


@pytest.fixture(scope="session")
def correctness() -> pd.DataFrame:
    return make_correctness(n_questions=240, seed=0)


@pytest.fixture(scope="session")
def tiers(correctness: pd.DataFrame) -> dict[str, int]:
    general = correctness.loc[~correctness["model"].str.contains("math")]
    return tiers_mod.compute_tiers(tiers_mod.model_accuracy(general), n_tiers=5)


@pytest.fixture(scope="session")
def tier_battles(correctness: pd.DataFrame, tiers: dict[str, int]) -> pd.DataFrame:
    return tiers_mod.tier_battles(correctness, tiers)


@pytest.fixture(scope="session")
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dim=64)
