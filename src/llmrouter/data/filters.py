"""Row filters applied to questions before splitting."""

from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)


def filter_short_prompts(table: pd.DataFrame, min_prompt_chars: int = 16) -> pd.DataFrame:
    """Drop rows whose prompt is shorter than ``min_prompt_chars`` characters (RouteLLM §5)."""
    before = len(table)
    prompts = table["prompt"].astype(object)
    # Measure each distinct prompt once: tables repeat a prompt per model.
    length = {p: len(str(p).strip()) for p in prompts.unique()}
    keep = prompts.map(length) >= min_prompt_chars
    out = table.loc[keep].reset_index(drop=True)
    log.info("filter min_prompt_chars=%d: %d -> %d rows", min_prompt_chars, before, len(out))
    return out
