"""Easy/hard routing algorithms over capability tiers.

Importing this package registers every router in ``ROUTERS``.
"""

from llmrouter.routers.base import Router, unique_prompts
from llmrouter.routers.logreg import router as _logreg_router  # noqa: F401
from llmrouter.routers.matrix_factorization import router as _mf_router  # noqa: F401
from llmrouter.routers.random import router as _random_router  # noqa: F401
from llmrouter.routers.sw_ranking import router as _sw_ranking_router  # noqa: F401

__all__ = ["Router", "unique_prompts"]
