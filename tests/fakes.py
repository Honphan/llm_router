"""Small deterministic gate and router for tests of role selection and of the API."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from llmrouter.gate.base import MathGate
from llmrouter.routers.base import Router


class WordGate(MathGate):
    """p_math = 1 if the prompt contains 'math', else 0."""

    uses_embeddings = False
    registry_name = "_word_gate"

    def math_probability(self, prompts: Sequence[str]) -> NDArray[np.float64]:
        return np.array([1.0 if "math" in p else 0.0 for p in prompts])


class LengthRouter(Router):
    """theta[t] = t * (len(prompt) - 20) / 10: longer prompts need stronger tiers."""

    uses_embeddings = False
    registry_name = "_length_router"

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.n_tiers = 5

    def tier_scores(self, prompts: Sequence[str]) -> NDArray[np.float64]:
        x = np.array([(len(p) - 20) / 10 for p in prompts], dtype=np.float64)
        return x[:, None] * np.arange(1, 6)[None, :]
