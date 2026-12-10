"""Read tables that are already in one of the standard formats (``data/schema.py``)."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from llmrouter.data.schema import validate_battles, validate_benchmark, validate_correctness

log = logging.getLogger(__name__)


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".jsonl", ".json"}:
        return pd.read_json(path, lines=True)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"unsupported file type '{suffix}' for {path}")


def load_battles(sources: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Concatenate battle sources.

    Each source is ``{path, weight?, source?}``. ``weight`` multiplies the per-row weight;
    ``source`` overrides the ``source`` column of that file.
    """
    if not sources:
        raise ValueError("data.sources is empty")
    frames = []
    for spec in sources:
        path = Path(spec["path"])
        frame = _read_table(path)
        if "weight" not in frame.columns:
            frame["weight"] = 1.0
        if "source" in spec:
            frame["source"] = spec["source"]
        elif "source" not in frame.columns:
            frame["source"] = path.stem
        frame = validate_battles(frame)
        frame["weight"] = frame["weight"] * float(spec.get("weight", 1.0))
        log.info("loaded %d battles from %s", len(frame), path)
        frames.append(frame)
    return validate_battles(pd.concat(frames, ignore_index=True))


def load_benchmark(path: str | Path) -> pd.DataFrame:
    """Read a benchmark with columns ``prompt, strong_score, weak_score``."""
    return validate_benchmark(_read_table(Path(path)))


_TEXT_COLUMNS = ("prompt_id", "prompt", "category", "model")


def shared_strings(frame: pd.DataFrame, columns: Sequence[str] = _TEXT_COLUMNS) -> pd.DataFrame:
    """Turn categorical text columns back into object columns that share one str per value.

    A correctness table repeats each prompt once per model (~112x). Read as a dictionary
    column and expanded this way, every row points at the same Python string instead of
    holding (or allocating, as one contiguous Arrow buffer) its own copy.
    """
    out = frame.copy(deep=False)
    for column in columns:
        if column in out.columns and isinstance(out[column].dtype, pd.CategoricalDtype):
            out[column] = out[column].astype(object)
    return out


def load_correctness(path: str | Path) -> pd.DataFrame:
    """Read a correctness table (``prompt_id, prompt, category, model, correct``)."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        # Dictionary-encode the text columns while reading (also for files written plain).
        raw = pd.read_parquet(path, read_dictionary=list(_TEXT_COLUMNS))
    else:
        raw = _read_table(path)
    table = validate_correctness(shared_strings(raw))
    log.info(
        "loaded %d correctness rows (%d questions, %d models) from %s",
        len(table),
        table["prompt_id"].nunique(),
        table["model"].nunique(),
        path,
    )
    return table
