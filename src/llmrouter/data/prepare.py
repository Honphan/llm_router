"""Turn downloaded raw files into processed tables.

Each entry of ``data.prepare.tables`` names a ``kind`` (which converter to use), the raw
files it reads and the processed parquet file it writes.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from llmrouter.data.sources.embedllm import read_embedllm

log = logging.getLogger(__name__)

Spec = Mapping[str, Any]

CONVERTERS: dict[str, Callable[[Path, Spec], pd.DataFrame]] = {
    "embedllm": read_embedllm,
}


def convert_all(prepare: Spec, raw_dir: str | Path) -> list[dict[str, Any]]:
    """Run every configured conversion and write the processed parquet files."""
    root = Path(raw_dir)
    written: list[dict[str, Any]] = []
    for spec in prepare.get("tables") or []:
        kind = spec["kind"]
        if kind not in CONVERTERS:
            raise ValueError(f"unknown data kind '{kind}'; have {sorted(CONVERTERS)}")
        frame = CONVERTERS[kind](root, spec)
        output = Path(spec["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        # Text columns as dictionaries: a correctness table repeats each prompt per model.
        text = [
            c
            for c in frame.columns
            if frame[c].dtype == object or pd.api.types.is_string_dtype(frame[c].dtype)
        ]
        frame.astype({c: "category" for c in text}).to_parquet(output, index=False)
        entry: dict[str, Any] = {"kind": kind, "output": str(output), "rows": len(frame)}
        if "prompt_id" in frame.columns:
            entry["questions"] = int(frame["prompt_id"].nunique())
        if "model" in frame.columns:
            entry["models"] = int(frame["model"].nunique())
        log.info("wrote %s (%d rows)", output, len(frame))
        written.append(entry)
    return written
