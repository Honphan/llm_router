"""Model library (phase 3, minimal version).

* ``profiles``: tier of a model looked up in the training data
  (``experiments/<router>/tiers.json``), exact or approximate (the user confirms), or by hand.
* ``suggest``: configuration checks (mandatory errors from ``routing.roles.RoleConfig.validate``,
  recommended rules as warnings), "usually fits role …" and the whole-library role suggestion.

Not implemented yet: Quick measure (50-100 general questions + 20 GSM8K questions mapped onto the
training scale with anchor models) and maths scores; the connection test lives in the API.

Design: ``docs/thiet-ke-3-vai-tro.md``, section "Thư viện model và Đo nhanh"; ADR 0008.
"""

from llmrouter.library.profiles import TierMatch, TierTable
from llmrouter.library.suggest import (
    ConfigCheck,
    LibraryModel,
    check_config,
    likely_role,
    suggest_roles,
)

__all__ = [
    "ConfigCheck",
    "LibraryModel",
    "TierMatch",
    "TierTable",
    "check_config",
    "likely_role",
    "suggest_roles",
]
