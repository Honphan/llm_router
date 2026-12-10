# Khung router

Điều chỉnh chữ ký cho khớp `src/llmrouter/routers/base.py` thực tế; đây là hình dạng mong đợi.

```python
"""<Tên> router over capability tiers.

Differences from the paper: <list, or "none">.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from llmrouter.data.tiers import battles_to_tensor
from llmrouter.embeddings.base import Embedder
from llmrouter.registry import ROUTERS
from llmrouter.routers.base import Router
from llmrouter.routers.<name> import <math_module>

log = logging.getLogger(__name__)


@ROUTERS.register("<name>")
class <Name>Router(Router):
    def __init__(self, seed: int = 0, <hyper-parameters with paper defaults>) -> None:
        super().__init__(seed)
        # learned state = None

    def fit(self, battles: pd.DataFrame, embeddings, embedder: Embedder | None) -> None:
        super().fit(battles, embeddings, embedder)  # records n_tiers and the embedder
        prompts, wins = battles_to_tensor(battles, self.n_tiers)  # rows match `embeddings`
        # pure math lives in a sibling module; call it here

    def tier_scores(self, prompts: Sequence[str]) -> NDArray[np.float64]:
        if len(prompts) == 0:
            return np.empty((0, self.n_tiers))
        scores = ...  # shape (n, n_tiers), higher = tier more likely to answer well
        return scores

    def get_params(self) -> dict[str, Any]:
        return {**super().get_params(), ...}

    def _save_state(self, path: Path) -> None: ...
    def _load_state(self, path: Path) -> None: ...
```

## Test tối thiểu

```python
def test_<name>_prefers_higher_tier_where_it_wins(tier_battles, embedder): ...
def test_<name>_scores_shape_and_any_pair(...): ...          # (n, n_tiers); several (strong, weak) pairs
def test_<name>_save_load_roundtrip(tmp_path, ...): ...
def test_<name>_rejects_different_embedder_on_load(tmp_path, ...): ...
def test_<name>_beats_random_on_synthetic_data(correctness, tiers, embedder): ...
```
