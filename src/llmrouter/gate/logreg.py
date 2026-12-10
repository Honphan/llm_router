"""Logistic regression on the embedding: the learned math gate."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.linear_model import LogisticRegression

from llmrouter.embeddings.base import Embedder
from llmrouter.gate.base import MathGate
from llmrouter.registry import GATES

_STATE_FILE = "state.npz"


@GATES.register("logreg")
class LogRegGate(MathGate):
    def __init__(self, seed: int = 0, c: float = 1.0, balanced: bool = True) -> None:
        super().__init__(seed)
        self.c = c
        self.balanced = balanced
        self._coef: NDArray[np.float64] | None = None
        self._intercept = 0.0

    def fit(
        self,
        prompts: Sequence[str],
        labels: ArrayLike,
        embeddings: NDArray[np.floating] | None,
        embedder: Embedder | None,
    ) -> None:
        super().fit(prompts, labels, embeddings, embedder)
        y = np.asarray(labels).astype(int)
        if len(np.unique(y)) < 2:
            raise ValueError("math gate needs both maths and non-maths examples")
        model = LogisticRegression(
            C=self.c,
            class_weight="balanced" if self.balanced else None,
            max_iter=2000,
            random_state=self.seed,
        )
        model.fit(np.asarray(embeddings, dtype=np.float64), y)
        self._coef = model.coef_[0].astype(np.float64)
        self._intercept = float(model.intercept_[0])

    def math_probability(self, prompts: Sequence[str]) -> NDArray[np.float64]:
        if self._coef is None or self._embedder is None:
            raise ValueError("logreg gate is not fitted")
        if len(prompts) == 0:
            return np.empty(0, dtype=np.float64)
        logits = self._embedder.embed(prompts).astype(np.float64) @ self._coef + self._intercept
        return np.exp(-np.logaddexp(0.0, -logits))

    def get_params(self) -> dict[str, Any]:
        return {**super().get_params(), "c": self.c, "balanced": self.balanced}

    def _save_state(self, path: Path) -> None:
        if self._coef is None:
            raise ValueError("logreg gate is not fitted")
        np.savez(path / _STATE_FILE, coef=self._coef, intercept=np.array([self._intercept]))

    def _load_state(self, path: Path) -> None:
        with np.load(path / _STATE_FILE) as state:
            self._coef = state["coef"]
            self._intercept = float(state["intercept"][0])
