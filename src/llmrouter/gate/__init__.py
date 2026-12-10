"""Math gate: is this question maths? Importing this package registers every gate in ``GATES``."""

from llmrouter.gate import keywords as _keywords  # noqa: F401
from llmrouter.gate import logreg as _logreg  # noqa: F401
from llmrouter.gate.base import MathGate, threshold_for_precision

__all__ = ["MathGate", "threshold_for_precision"]
