"""Random router: the baseline every reported number is compared against.

Each prompt gets a uniform draw ``u`` that depends only on (seed, prompt), so the same prompt
always gets the same score regardless of batch order. Tier scores are ``theta[t] = t *
logit(u)``: for adjacent tiers ``P = sigmoid(logit(u)) = u`` is exactly uniform, and for any
pair the ranking of prompts is the ranking of ``u`` — which is all APGR and calibration use.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from llmrouter.registry import ROUTERS
from llmrouter.routers.base import Router


def uniform_hash(prompts: Sequence[str], seed: int) -> NDArray[np.float64]:
    """A uniform value in (0, 1) per prompt, from blake2b of ``seed`` and the prompt."""
    salt = f"{seed}\x00".encode()
    raw = np.fromiter(
        (
            int.from_bytes(
                hashlib.blake2b(salt + prompt.encode("utf-8"), digest_size=8).digest(), "little"
            )
            for prompt in prompts
        ),
        dtype=np.uint64,
        count=len(prompts),
    )
    # Top 53 bits, shifted by half a step so the value is never exactly 0.
    return ((raw >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)


@ROUTERS.register("random")
class RandomRouter(Router):
    uses_embeddings = False

    def __init__(self, seed: int = 0, n_tiers: int = 0) -> None:
        super().__init__(seed)
        self.n_tiers = n_tiers

    def tier_scores(self, prompts: Sequence[str]) -> NDArray[np.float64]:
        if self.n_tiers < 2:
            raise ValueError("random router is not fitted (needs at least two tiers)")
        u = uniform_hash(prompts, self.seed)
        logit = np.log(u) - np.log1p(-u)
        return logit[:, None] * np.arange(1, self.n_tiers + 1, dtype=np.float64)[None, :]
