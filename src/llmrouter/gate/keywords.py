"""Keyword baseline gate: share of configured maths patterns found in the prompt.

Not learned. ``p_math = min(1, hits / saturation)`` where ``hits`` counts the patterns
(regular expressions from the config) that match. The learned gate must beat it.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from llmrouter.gate.base import MathGate
from llmrouter.registry import GATES


@GATES.register("keyword")
class KeywordGate(MathGate):
    uses_embeddings = False

    def __init__(self, seed: int = 0, patterns: Sequence[str] = (), saturation: int = 3) -> None:
        super().__init__(seed)
        if saturation < 1:
            raise ValueError("saturation must be >= 1")
        self.patterns = list(patterns)
        self.saturation = saturation
        self._compiled = [re.compile(p, re.IGNORECASE) for p in self.patterns]

    def math_probability(self, prompts: Sequence[str]) -> NDArray[np.float64]:
        if not self._compiled:
            raise ValueError("keyword gate has no patterns")
        hits = np.array(
            [sum(1 for p in self._compiled if p.search(text)) for text in prompts],
            dtype=np.float64,
        )
        return np.minimum(1.0, hits / self.saturation)

    def get_params(self) -> dict[str, Any]:
        return {**super().get_params(), "patterns": self.patterns, "saturation": self.saturation}
