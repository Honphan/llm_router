"""Tier of a library model looked up in the training data (``tiers.json`` of a router experiment).

Names at an endpoint (``llama3.1:8b``) rarely equal the training-data names
(``meta-llama/Meta-Llama-3-8B-Instruct``), so besides an exact match on a normalised name this
offers approximate candidates for the user to confirm. A candidate whose parameter count
(``8b``, ``70b``) differs from the query's is never offered: size decides the tier more than
the family does. A different major version (``llama3`` vs ``Llama-2``) lowers the score by
``VERSION_PENALTY``.
"""

from __future__ import annotations

import difflib
import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*b(?![a-z])")
_NOISE_WORDS = ("instruct", "chat", "hf", "fp16", "bf16", "latest")
_NUMBER = re.compile(r"\d+")
VERSION_PENALTY = 0.25


@dataclass(frozen=True)
class TierMatch:
    """A training-data model proposed for a library name."""

    name: str
    tier: int
    exact: bool
    score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parameter_size(name: str) -> str | None:
    """``'8'`` for ``llama3.1:8b`` or ``Meta-Llama-3-8B``; ``None`` when the name has no size."""
    match = _SIZE.search(name.lower().split("/")[-1].replace("_", "-"))
    return None if match is None else match.group(1)


def major_version(name: str) -> str | None:
    """First number of the name once the parameter count is removed: ``'3'`` for ``llama3.1:8b``."""
    text = name.lower().split("/")[-1].replace("_", "-")
    match = _NUMBER.search(_SIZE.sub(" ", text))
    return None if match is None else match.group(0)


def normalise(name: str) -> str:
    """Lower case, organisation and noise words removed, only letters and digits kept."""
    text = name.lower().split("/")[-1]
    for word in _NOISE_WORDS:
        text = re.sub(rf"(?<![a-z]){word}(?![a-z])", " ", text)
    return re.sub(r"[^a-z0-9]", "", text)


class TierTable:
    """The tiers of the training-data models, with name lookup."""

    def __init__(self, tiers: Mapping[str, int], n_tiers: int, source: str = "") -> None:
        self.tiers = {str(name): int(tier) for name, tier in tiers.items()}
        self.n_tiers = int(n_tiers)
        self.source = source
        self._by_key: dict[str, list[str]] = {}
        for model in self.tiers:
            self._by_key.setdefault(normalise(model), []).append(model)

    @classmethod
    def from_experiment(cls, directory: str | Path) -> TierTable:
        """Read ``<directory>/tiers.json``; an empty table when the file does not exist."""
        path = Path(directory) / "tiers.json"
        if not path.exists():
            return cls({}, 0, source=str(path))
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["tiers"], data["n_tiers"], source=str(path))

    def __len__(self) -> int:
        return len(self.tiers)

    def lookup(self, name: str, limit: int = 5, cutoff: float = 0.6) -> list[TierMatch]:
        """Exact matches first (normalised name), else approximate candidates, best first."""
        key = normalise(name)
        if not key:
            return []
        exact = self._by_key.get(key, [])
        if exact:
            return [TierMatch(model, self.tiers[model], True, 1.0) for model in sorted(exact)]
        size, version = parameter_size(name), major_version(name)
        candidates = []
        for model in self.tiers:
            model_size = parameter_size(model)
            if size is not None and model_size is not None and model_size != size:
                continue
            score = difflib.SequenceMatcher(None, key, normalise(model)).ratio()
            model_version = major_version(model)
            if version is not None and model_version is not None and model_version != version:
                score -= VERSION_PENALTY
            if score >= cutoff:
                candidates.append(TierMatch(model, self.tiers[model], False, round(score, 4)))
        candidates.sort(key=lambda match: (-match.score, match.name))
        return candidates[:limit]

    def suggest_names(self, query: str, limit: int = 10) -> list[str]:
        """Training-data names containing every word of ``query`` (case ignored)."""
        words = [word for word in re.split(r"[\s/:_\-]+", query.lower()) if word]
        if not words:
            return []
        hits = [model for model in self.tiers if all(word in model.lower() for word in words)]
        return sorted(hits, key=lambda model: (len(model), model))[:limit]
