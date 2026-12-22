"""The interface of the math gate and the choice of its threshold tau.

A gate returns ``p_math`` in [0, 1] per prompt; the decision is ``p_math >= tau -> Math``.
tau is chosen on the val set for high precision: sending a chat question to a maths model
usually hurts more than sending a maths question to a general model.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from llmrouter.embeddings.base import Embedder
from llmrouter.registry import GATES

SCHEMA_VERSION = 1
_META_FILE = "meta.json"


class MathGate(ABC):
    """Base class. Subclasses implement ``math_probability`` and, if they learn, ``fit``."""

    registry_name: ClassVar[str]
    uses_embeddings: ClassVar[bool] = True

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self._embedder: Embedder | None = None
        self._embedder_name: str | None = None

    def fit(
        self,
        prompts: Sequence[str],
        labels: ArrayLike,
        embeddings: NDArray[np.floating] | None,
        embedder: Embedder | None,
    ) -> None:
        """Learn from prompts labelled 1 (maths) / 0; ``embeddings[i]`` embeds ``prompts[i]``."""
        if len(prompts) != len(np.asarray(labels)):
            raise ValueError("prompts and labels must have the same length")
        if self.uses_embeddings:
            if embedder is None or embeddings is None:
                raise ValueError(f"gate '{self.registry_name}' needs embeddings to fit")
            if len(embeddings) != len(prompts):
                raise ValueError("embeddings and prompts must have the same number of rows")
            self._embedder = embedder
            self._embedder_name = embedder.name

    @abstractmethod
    def math_probability(self, prompts: Sequence[str]) -> NDArray[np.float64]:
        """``p_math`` per prompt: shape ``(n,)``, values in [0, 1], no NaN."""

    def is_math(self, prompts: Sequence[str], tau: float) -> NDArray[np.bool_]:
        return self.math_probability(prompts) >= tau

    # --------------------------------------------------------------- persistence
    def get_params(self) -> dict[str, Any]:
        return {"seed": self.seed}

    def _save_state(self, path: Path) -> None:  # noqa: B027 - optional hook
        """Write learned state into directory ``path``."""

    def _load_state(self, path: Path) -> None:  # noqa: B027 - optional hook
        """Read learned state from directory ``path``."""

    def save(self, path: str | Path) -> None:
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        meta = {
            "schema_version": SCHEMA_VERSION,
            "gate": self.registry_name,
            "embedder": self._embedder_name,
            "params": self.get_params(),
        }
        (directory / _META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        self._save_state(directory)

    @classmethod
    def load(cls, path: str | Path, embedder: Embedder | None = None) -> MathGate:
        """Rebuild a saved gate; refuses an embedder different from the one used to fit."""
        directory = Path(path)
        meta = json.loads((directory / _META_FILE).read_text(encoding="utf-8"))
        if meta["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"gate state has schema version {meta['schema_version']}; fit again")
        gate_cls = GATES.get(meta["gate"])
        saved_embedder = meta["embedder"]
        if saved_embedder is not None:
            current = embedder.name if embedder is not None else None
            if current != saved_embedder:
                raise ValueError(
                    f"gate was fit with embedder '{saved_embedder}' "
                    f"but is being loaded with '{current}'"
                )
        gate = gate_cls(**meta["params"])
        if saved_embedder is not None:
            gate._embedder = embedder
            gate._embedder_name = saved_embedder
        gate._load_state(directory)
        return gate


def threshold_for_precision(p_math: ArrayLike, labels: ArrayLike, target_precision: float) -> float:
    """Smallest tau whose precision on (``p_math``, ``labels``) reaches ``target_precision``.

    The smallest such tau keeps recall as high as possible. If no threshold reaches the target,
    returns the threshold with the highest precision (ties: the smaller tau).
    """
    scores = np.asarray(p_math, dtype=np.float64)
    truth = np.asarray(labels).astype(bool)
    if scores.size == 0 or not truth.any():
        raise ValueError("need at least one maths example to choose tau")
    if not 0.0 < target_precision <= 1.0:
        raise ValueError("target_precision must be in (0, 1]")
    candidates = np.unique(scores)  # ascending
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    true_positive = np.cumsum(truth[order])
    # For tau = c, predicted positives are scores >= c: the last index with score >= c.
    last = np.searchsorted(-sorted_scores, -candidates, side="right") - 1
    precision = true_positive[last] / (last + 1)
    reaching = np.flatnonzero(precision >= target_precision)
    if reaching.size:
        return float(candidates[reaching[0]])
    return float(candidates[int(np.argmax(precision))])
