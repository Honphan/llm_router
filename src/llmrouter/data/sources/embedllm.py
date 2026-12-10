"""EmbedLLM (Zhuang et al., 2024): correct/incorrect labels of 112 models on ~36k questions.

Raw layout (Hugging Face ``RZ412/EmbedLLM``): ``train.csv``, ``val.csv``, ``test.csv`` with one
row per (question, model) and columns ``prompt_id, model_id, category_id, label, prompt,
model_name, category``. The original split is ignored: the three files are merged and the
project splits by question itself (``data/split.py``).

``train.csv`` is ~2.7 GB because every row repeats the prompt text, so files are read in
chunks and the text is kept once per question.

Prompts are harness prompts (few-shot examples, then the real question). The embedder should
see the question a user would type, so ``extract_question`` drops the few-shot part when the
configured header pattern matches, then removes boilerplate (``strip_patterns``, e.g. the
MMLU "The following are multiple choice questions ..." line).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from llmrouter.data.schema import validate_correctness

log = logging.getLogger(__name__)

SOURCE = "embedllm"
RAW_COLUMNS: dict[str, str] = {
    "prompt_id": "prompt_id",
    "model_id": "model_id",
    "prompt": "prompt",
    "category": "category",
    "model": "model_name",
    "correct": "label",
}


def clean_model_name(name: str) -> str:
    """``Qwen__Qwen1.5-7B-Chat`` -> ``Qwen/Qwen1.5-7B-Chat`` (the Hugging Face repo id)."""
    return str(name).replace("__", "/", 1)


def extract_question(
    prompt: str,
    header_pattern: str | None = None,
    question_pattern: str | None = None,
    strip_patterns: Sequence[str] | None = None,
) -> str:
    """Return the last question of a few-shot prompt (or the prompt), without boilerplate.

    Only prompts matching ``header_pattern`` (searched at the start) are cut; the question is
    the text after the last match of ``question_pattern``. Then every regex in
    ``strip_patterns`` is removed (case-insensitive). A step that would leave nothing is
    skipped, so the result is never empty for a non-empty prompt.
    """
    text = str(prompt).strip()
    if header_pattern and question_pattern:
        if re.match(header_pattern, text, flags=re.IGNORECASE | re.DOTALL):
            matches = list(re.finditer(question_pattern, text, flags=re.IGNORECASE))
            if matches:
                text = text[matches[-1].end() :].strip() or text
    for pattern in strip_patterns or ():
        stripped = re.sub(pattern, "", text, flags=re.IGNORECASE).strip()
        text = stripped or text
    return text


def convert_embedllm(
    chunks: Iterable[pd.DataFrame],
    columns: Mapping[str, str] | None = None,
    header_pattern: str | None = None,
    question_pattern: str | None = None,
    model_names: Mapping[str, str] | None = None,
    questions: pd.DataFrame | None = None,
    strip_patterns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Turn raw EmbedLLM row chunks into the correctness table.

    ``columns`` maps standard names (``prompt_id, prompt, category, model, correct`` and
    ``model_id``) to raw column names. When the rows carry no model name, ``model_names`` maps
    ``model_id`` -> name; when they carry no prompt text, ``questions`` (indexed by
    ``prompt_id``, columns ``prompt`` and optionally ``category``) supplies it. Otherwise a
    question's text is taken from its first row.
    """
    names = {**RAW_COLUMNS, **(columns or {})}
    labels: list[pd.DataFrame] = []
    texts: dict[str, tuple[str, str]] = {}
    raw_text: dict[str, str] = {}
    for chunk in chunks:
        if names["model"] in chunk.columns:
            models = chunk[names["model"]]
        elif model_names is not None:
            models = chunk[names["model_id"]].astype(str).map(model_names)
            if models.isna().any():
                raise ValueError("model ids missing from the model file")
        else:
            raise ValueError("rows have no model name column and no model file was given")
        prompt_ids = chunk[names["prompt_id"]].astype(str)
        labels.append(
            pd.DataFrame(
                {
                    "prompt_id": prompt_ids,
                    "model": models.map(clean_model_name),
                    "correct": chunk[names["correct"]].astype("float64"),
                }
            )
        )
        if questions is None:
            firsts = chunk.loc[~prompt_ids.duplicated()]
            categories = (
                firsts[names["category"]].astype(str)
                if names["category"] in firsts.columns
                else pd.Series("unknown", index=firsts.index)
            )
            for prompt_id, prompt, category in zip(
                firsts[names["prompt_id"]].astype(str),
                firsts[names["prompt"]],
                categories,
                strict=True,
            ):
                if prompt_id not in texts:
                    texts[prompt_id] = (
                        extract_question(prompt, header_pattern, question_pattern, strip_patterns),
                        category,
                    )
                    raw_text[prompt_id] = prompt
                elif raw_text[prompt_id] != prompt:
                    # ids numbered per file would silently merge different questions
                    raise ValueError(
                        f"prompt_id {prompt_id} has different texts in the EmbedLLM files; "
                        "ids are not global, prefix them with the file name"
                    )
    if not labels:
        raise ValueError("no EmbedLLM rows read")
    table = pd.concat(labels, ignore_index=True)
    # EmbedLLM maps identical prompt texts of several harness variants (GPQA main within
    # extended, n-shot vs generative; GSM8K run twice) to one prompt_id but keeps one label row
    # per evaluation, and those runs can disagree. Average them: correct is then the share of
    # evaluations of (question, model) that were right.
    before = len(table)
    grouped = table.groupby(["prompt_id", "model"], sort=False)["correct"]
    table = grouped.mean().reset_index()
    if len(table) < before:
        disagree = int((grouped.nunique() > 1).sum())
        log.warning(
            "embedllm: merged %d duplicate (question, model) rows by averaging; "
            "%d (question, model) pairs had disagreeing labels",
            before - len(table),
            disagree,
        )
    if questions is not None:
        info = pd.DataFrame(
            {
                "prompt": [
                    extract_question(p, header_pattern, question_pattern, strip_patterns)
                    for p in questions["prompt"]
                ],
                "category": questions["category"].astype(str)
                if "category" in questions.columns
                else "unknown",
            },
            index=questions.index.astype(str),
        )
    else:
        info = pd.DataFrame.from_dict(texts, orient="index", columns=["prompt", "category"])
    # Categorical text: the join repeats each question's text per model as codes, not copies.
    info = info.astype({"prompt": "category", "category": "category"})
    table = table.join(info, on="prompt_id", how="inner")
    table = table[["prompt_id", "prompt", "category", "model", "correct"]]
    log.info(
        "embedllm: %d rows, %d questions, %d models",
        len(table),
        table["prompt_id"].nunique(),
        table["model"].nunique(),
    )
    return validate_correctness(table)


def _lookup_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    return frame.drop(columns=[c for c in frame.columns if str(c).startswith("Unnamed")])


def read_embedllm(raw_dir: Path, spec: Mapping[str, Any]) -> pd.DataFrame:
    """Read the CSV files named in ``spec["files"]`` (relative to ``raw_dir``) in chunks.

    Optional ``spec["model_file"]`` (``model_id, model_name``) and ``spec["question_file"]``
    (``prompt_id, prompt[, category]``) fill in columns the row files do not have.
    """
    names = {**RAW_COLUMNS, **(spec.get("columns") or {})}
    chunk_rows = int(spec.get("chunk_rows", 500_000))
    files = [raw_dir / name for name in spec["files"]]
    header = set(pd.read_csv(files[0], nrows=0).columns)
    usecols = [raw for raw in names.values() if raw in header]

    model_names = None
    if names["model"] not in header:
        if not spec.get("model_file"):
            raise ValueError(f"{files[0].name} has no '{names['model']}' column; set model_file")
        models = _lookup_frame(raw_dir / spec["model_file"])
        model_names = dict(
            zip(models["model_id"].astype(str), models["model_name"].astype(str), strict=True)
        )
    questions = None
    if names["prompt"] not in header:
        if not spec.get("question_file"):
            raise ValueError(
                f"{files[0].name} has no '{names['prompt']}' column; set question_file"
            )
        questions = _lookup_frame(raw_dir / spec["question_file"])
        questions = questions.set_index(questions["prompt_id"].astype(str))

    def chunks() -> Iterable[pd.DataFrame]:
        for path in files:
            log.info("reading %s", path)
            yield from pd.read_csv(path, usecols=usecols, chunksize=chunk_rows)

    return convert_embedllm(
        chunks(),
        names,
        spec.get("fewshot_header_pattern"),
        spec.get("question_pattern"),
        model_names,
        questions,
        spec.get("strip_patterns"),
    )
