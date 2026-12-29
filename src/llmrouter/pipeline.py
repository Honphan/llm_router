"""Experiment steps behind the CLI.

Data flow (every step recomputes it deterministically from the config):
correctness table -> short-prompt filter -> optional sample -> split by question text
(train / val / test; ids sharing a normalised text share a split) -> drop specialist models ->
accuracy on train -> tiers -> tier battles. Steps after ``fit`` check the tiers against
``tiers.json`` so a changed data config cannot silently mismatch the fitted router.

Val questions (reference set for alpha and tau) and test questions are filtered for
contamination (cosine >= ``eval.contamination_threshold`` with a train question).

Two optional robustness protocols (ADR 0007), both set in the data block:
``data.holdout_groups`` puts every question of those benchmark groups in test (unseen benchmark);
``data.holdout_models`` leaves those models out of tiering and battles, then assigns each to the
tier with the nearest mean accuracy on val (a model added without refitting).

Router steps: ``fit`` (train battles), ``calibrate`` (tier scores of the val questions = the
reference set for alpha), ``evaluate`` (each configured pair on the test questions, overall and
per source benchmark, with the random baseline). Gate steps: ``gate_fit`` (train, tau on val)
and ``gate_evaluate`` (test, with the keyword baseline). ``route`` applies a serving config.
``sweep`` fits a grid of router parameters and scores each on val, never on test (ADR 0009).

Everything here is router-agnostic: it only talks to routers and gates through their base
interfaces, and every path, model name and hyper-parameter comes from the config.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import llmrouter.embeddings  # noqa: F401 - registers embedders
import llmrouter.gate  # noqa: F401 - registers gates
import llmrouter.routers  # noqa: F401 - registers routers
from llmrouter import config as cfg
from llmrouter.data import tiers as tiers_mod
from llmrouter.data.contamination import find_contaminated
from llmrouter.data.download import download_files
from llmrouter.data.filters import filter_short_prompts
from llmrouter.data.io import load_correctness
from llmrouter.data.prepare import convert_all
from llmrouter.data.split import DEFAULT_FRACTIONS, sample_prompt_ids, split_prompt_ids
from llmrouter.embeddings import CachingEmbedder, Embedder
from llmrouter.evaluation import metrics as metrics_mod
from llmrouter.evaluation import runner
from llmrouter.evaluation.benchmarks import (
    benchmark_group,
    group_labels,
    pair_benchmark,
    resolve_side,
)
from llmrouter.evaluation.calibrate import calibrate as calibrate_thresholds
from llmrouter.evaluation.gate_metrics import gate_metrics
from llmrouter.evaluation.sweep import expand_grid, select_best
from llmrouter.gate.base import MathGate, threshold_for_precision
from llmrouter.registry import EMBEDDERS, GATES, ROUTERS
from llmrouter.routers.base import Router, unique_prompts
from llmrouter.routing.roles import RoleConfig, RoleRouter

log = logging.getLogger(__name__)

Config = dict[str, Any]

_REFERENCE_FILE = "reference_scores.npz"
_THRESHOLDS_FILE = "thresholds.json"
_TIERS_FILE = "tiers.json"
_GATE_THRESHOLD_FILE = "gate_threshold.json"
_SWEEP_FILE = "sweep.json"
_RESOLVED_FILE = "config.resolved.json"


@dataclass
class PreparedData:
    #: Correctness rows of every kept question, with a ``split`` column.
    table: pd.DataFrame
    accuracy: dict[str, float]
    tiers: dict[str, int]
    excluded: list[str]
    #: Held-out models (``data.holdout_models``) -> tier assigned from val accuracy.
    assigned: dict[str, int] = field(default_factory=dict)
    #: Their val accuracy, and the val accuracy of the tiered models it was compared with.
    val_accuracy: dict[str, float] = field(default_factory=dict)
    holdout_groups: list[str] = field(default_factory=list)

    @property
    def n_tiers(self) -> int:
        return max(self.tiers.values())

    @property
    def model_tiers(self) -> dict[str, int]:
        """Tiers of every scorable model: tiered ones plus the held-out assigned ones."""
        return {**self.tiers, **self.assigned}

    def side(self, spec: str) -> Any:
        """Resolve a pair side: ``tier:K`` over tiered models, a model name over all of them."""
        return resolve_side(spec, self.tiers if spec.startswith("tier:") else self.model_tiers)

    def rows(self, split: str) -> pd.DataFrame:
        return self.table.loc[self.table["split"] == split]

    def prompt_ids(self, split: str) -> list[str]:
        return sorted(self.rows(split)["prompt_id"].unique().tolist())

    def prompts(self, split: str) -> list[str]:
        return sorted(self.rows(split)["prompt"].unique().tolist())


# ----------------------------------------------------------------------- builders
def experiment_dir(config: Config) -> Path:
    return Path(cfg.get(config, "output_dir", "experiments")) / str(config["name"])


def build_embedder(config: Config, use_cache: bool = True) -> CachingEmbedder:
    """The configured embedder, wrapped so calls go through the on-disk cache.

    ``use_cache=False`` (serving) never writes user prompts to the cache directory.
    """
    inner = EMBEDDERS.create(
        cfg.get(config, "embedder.name"), **(cfg.get(config, "embedder.params", None) or {})
    )
    return CachingEmbedder(
        inner,
        cfg.get(config, "embedder.cache_dir", None) if use_cache else None,
        cfg.get(config, "embedder.dtype", "float32"),
    )


def primed_embedder(config: Config, data: PreparedData) -> CachingEmbedder:
    """Embedder with every question of the experiment embedded once (one cache entry)."""
    embedder = build_embedder(config)
    embedder.prime(data.table["prompt"].unique().tolist())
    return embedder


def build_router(config: Config) -> Router:
    return ROUTERS.create(
        cfg.get(config, "router.name"),
        seed=int(cfg.get(config, "seed", 0)),
        **(cfg.get(config, "router.params", None) or {}),
    )


def build_gate(config: Config, block: str = "gate") -> MathGate:
    return GATES.create(
        cfg.get(config, f"{block}.name"),
        seed=int(cfg.get(config, "seed", 0)),
        **(cfg.get(config, f"{block}.params", None) or {}),
    )


def prepare_data(config: Config) -> PreparedData:
    """Load, filter, sample and split the questions; compute tiers on the train split."""
    seed = int(cfg.get(config, "seed", 0))
    table = load_correctness(cfg.get(config, "data.correctness_path"))
    table = filter_short_prompts(table, int(cfg.get(config, "data.min_prompt_chars", 16)))
    sample = cfg.get(config, "data.sample_questions", None)
    if sample:
        keep = sample_prompt_ids(table, int(sample), seed)
        table = table.loc[table["prompt_id"].isin(keep)].reset_index(drop=True)
    fractions = cfg.get(config, "data.splits", None) or DEFAULT_FRACTIONS
    # Split by question group, not by id: ids whose text is the same after removing
    # ``data.split_group_patterns`` (e.g. shuffled answer choices of one GPQA question) and
    # normalising case / whitespace stay in one split.
    # Work on one row per question (the table repeats each question per model).
    questions = table.drop_duplicates("prompt_id")[["prompt_id", "prompt", "category"]]
    group_key = _group_keys(questions["prompt"], cfg.get(config, "data.split_group_patterns", []))
    splits = split_prompt_ids(group_key, fractions, seed)
    question_split = group_key.map(splits).to_numpy(dtype=object)

    holdout_groups = [str(g) for g in cfg.get(config, "data.holdout_groups", None) or []]
    if holdout_groups:
        groups = cfg.get(config, "eval.benchmark_groups", None) or {}
        labels = group_labels(questions["category"], groups)
        unknown = sorted(set(holdout_groups) - set(labels))
        if unknown:
            raise ValueError(
                f"data.holdout_groups {unknown} match no question; groups: {sorted(set(labels))}"
            )
        held_keys = set(group_key[np.isin(labels, holdout_groups)])
        moved = group_key.isin(held_keys).to_numpy()
        question_split[moved] = "test"
        log.info("holdout groups %s: %d questions moved to test", holdout_groups, int(moved.sum()))
    split_of = dict(zip(questions["prompt_id"], question_split, strict=True))
    table = table.assign(split=table["prompt_id"].map(split_of).to_numpy(dtype=object))

    models = sorted(table["model"].unique().tolist())
    kept, excluded = tiers_mod.exclude_models(models, cfg.get(config, "data.exclude_models", []))
    holdout = [str(m) for m in cfg.get(config, "data.holdout_models", None) or []]
    missing = sorted(set(holdout) - set(kept))
    if missing:
        raise ValueError(f"data.holdout_models not in the data (or excluded): {missing}")
    tiered = [m for m in kept if m not in set(holdout)]
    train = table.loc[(table["split"] == "train") & table["model"].isin(tiered)]
    if train.empty:
        raise ValueError("no training rows left after the split and model exclusion")
    accuracy = tiers_mod.model_accuracy(train)
    tiers = tiers_mod.compute_tiers(accuracy, int(cfg.get(config, "data.n_tiers", 5)))
    assigned: dict[str, int] = {}
    val_accuracy: dict[str, float] = {}
    if holdout:
        val = table.loc[(table["split"] == "val") & table["model"].isin(kept)]
        if val.empty:
            raise ValueError("data.holdout_models needs a non-empty val split")
        val_accuracy = tiers_mod.model_accuracy(val)
        assigned = tiers_mod.assign_by_accuracy(
            {m: val_accuracy[m] for m in tiers}, tiers, {m: val_accuracy[m] for m in holdout}
        )
    return PreparedData(table, accuracy, tiers, excluded, assigned, val_accuracy, holdout_groups)


def _group_keys(prompts: pd.Series, patterns: Sequence[str]) -> pd.Series:
    """Split-group key of each prompt: ``patterns`` removed, whitespace collapsed, casefolded."""
    compiled = [re.compile(p, re.IGNORECASE) for p in patterns]

    def key(text: str) -> str:
        for pattern in compiled:
            text = pattern.sub("", text)
        return " ".join(text.split()).casefold()

    unique = prompts.unique()
    return prompts.map({p: key(str(p)) for p in unique})


def train_battles(config: Config, data: PreparedData) -> pd.DataFrame:
    return tiers_mod.tier_battles(
        data.rows("train"),
        data.tiers,
        str(cfg.get(config, "data.tie_policy", "half")),
        str(cfg.get(config, "data.source", "correctness")),
    )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _read_json(path: Path, hint: str) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run '{hint}' first")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_router(config: Config, data: PreparedData) -> tuple[Router, Embedder]:
    """Load the fitted router after checking the tiers still match the fitted ones."""
    out_dir = experiment_dir(config)
    router_dir = out_dir / "router"
    if not router_dir.exists():
        raise FileNotFoundError(f"{router_dir} not found; run 'fit' first")
    stored = _read_json(out_dir / _TIERS_FILE, "fit")
    if {str(k): int(v) for k, v in stored["tiers"].items()} != data.tiers:
        raise ValueError(
            f"tiers from the current data config differ from {out_dir / _TIERS_FILE}; "
            "the data block (n_tiers, sample, exclusions, splits) changed since 'fit': refit"
        )
    embedder = primed_embedder(config, data)
    return Router.load(router_dir, embedder), embedder


def _clean_mask(
    embedder: Embedder, config: Config, data: PreparedData, prompts: Sequence[str]
) -> np.ndarray:
    """True for prompts NOT contaminated (cosine below the threshold with every train prompt)."""
    threshold = float(cfg.get(config, "eval.contamination_threshold", 0.95))
    if len(prompts) == 0:
        return np.ones(0, dtype=bool)
    contaminated = find_contaminated(
        embedder.embed(list(prompts)), embedder.embed(data.prompts("train")), threshold
    )
    return ~np.asarray(contaminated, dtype=bool)


def _eval_pairs(config: Config) -> list[dict[str, str]]:
    pairs = cfg.get(config, "eval.pairs", None) or []
    if not pairs:
        raise ValueError("config has no eval.pairs")
    return [{"name": str(p.get("name") or f"{p['strong']}_vs_{p['weak']}"), **p} for p in pairs]


def _is_math(categories: pd.Series, patterns: Sequence[str]) -> np.ndarray:
    if not patterns:
        raise ValueError("config has no gate.math_categories")
    groups = {"math": "|".join(f"(?:{p})" for p in patterns)}
    values = categories.astype(str)
    lookup = {c: benchmark_group(c, groups) == "math" for c in values.unique()}
    return values.map(lookup).to_numpy(dtype=bool)


def _resolve_pairs(
    config: Config, data: PreparedData, router: Router
) -> tuple[list[tuple[dict[str, str], Any, Any]], dict[str, str]]:
    """Configured pairs as (pair, strong side, weak side), before any output is written.

    An unknown model or tier raises. A pair whose strong side is not in a higher tier (two
    models that landed in one tier, which only the data decides) is skipped with the reason.
    """
    valid: list[tuple[dict[str, str], Any, Any]] = []
    skipped: dict[str, str] = {}
    for pair in _eval_pairs(config):
        strong, weak = data.side(pair["strong"]), data.side(pair["weak"])
        try:
            router.check_pair(strong.tier, weak.tier)
        except ValueError as err:
            reason = (
                f"{pair['strong']} (tier {strong.tier}) vs {pair['weak']} (tier {weak.tier}): {err}"
            )
            log.warning("eval pair %s skipped: %s", pair["name"], reason)
            skipped[pair["name"]] = reason
            continue
        valid.append((pair, strong, weak))
    return valid, skipped


# -------------------------------------------------------------------------- steps
def prepare_sources(config: Config) -> dict[str, Any]:
    """Download the raw files listed in ``data.prepare`` and write the processed tables."""
    prepare = cfg.get(config, "data.prepare", None)
    if not prepare:
        raise ValueError("config has no data.prepare block")
    raw_dir = prepare.get("raw_dir", "data/raw")
    downloads = download_files(prepare.get("downloads") or [], raw_dir)
    return {"downloads": downloads, "written": convert_all(prepare, raw_dir)}


def info(config: Config) -> dict[str, Any]:
    """Describe the questions, models, tiers and battles an experiment would use."""
    data = prepare_data(config)
    battles = train_battles(config, data)
    by_pair = battles.groupby(["tier_b", "tier_a"])["weight"].sum()
    categories = data.table.drop_duplicates("prompt_id")
    groups = cfg.get(config, "eval.benchmark_groups", None) or {}
    return {
        "experiment": config["name"],
        "n_questions": {
            split: len(data.prompt_ids(split)) for split in sorted(data.table["split"].unique())
        },
        "n_models": len(data.accuracy),
        "excluded_models": data.excluded,
        "holdout_groups": data.holdout_groups,
        "holdout_models": {
            model: {"tier": tier, "val_accuracy": round(data.val_accuracy[model], 4)}
            for model, tier in data.assigned.items()
        },
        "tiers": {
            str(tier): {model: round(data.accuracy[model], 4) for model in members}
            for tier, members in tiers_mod.tier_members(data.tiers).items()
        },
        "categories": categories["category"].value_counts().to_dict(),
        "benchmark_groups": pd.Series(group_labels(categories["category"], groups))
        .value_counts()
        .to_dict(),
        "n_train_battles": len(battles),
        "battle_weight_by_tier_pair": {f"{lo}-{hi}": float(w) for (lo, hi), w in by_pair.items()},
    }


def fit(config: Config) -> dict[str, Any]:
    """Fit the configured router on the train battles and save it with the tier table."""
    out_dir = experiment_dir(config)
    cfg.save_resolved(config, out_dir / _RESOLVED_FILE)
    data = prepare_data(config)
    battles = train_battles(config, data)
    router = build_router(config)
    embedder: Embedder | None = None
    embeddings = None
    if router.uses_embeddings:
        embedder = primed_embedder(config, data)
        embeddings = embedder.embed(unique_prompts(battles))
    router.fit(battles, embeddings, embedder)
    router.save(out_dir / "router")
    _write_json(
        out_dir / _TIERS_FILE,
        {
            "n_tiers": data.n_tiers,
            "tiers": data.tiers,
            "accuracy": data.accuracy,
            "excluded": data.excluded,
            "holdout_models": data.assigned,
            "holdout_val_accuracy": {m: data.val_accuracy[m] for m in data.assigned},
            "holdout_groups": data.holdout_groups,
        },
    )
    return {
        "experiment": config["name"],
        "router": router.registry_name,
        "n_tiers": router.n_tiers,
        "n_train_battles": len(battles),
        "n_train_prompts": int(battles["prompt"].nunique()),
        "router_dir": str(out_dir / "router"),
    }


def calibrate(config: Config, strong_rates: Sequence[float]) -> dict[str, Any]:
    """Store tier scores of the val questions (the alpha reference set); report alphas.

    Any (strong tier, weak tier, target rate) can later be turned into alpha from the stored
    scores; ``thresholds.json`` lists them for the configured evaluation pairs.
    """
    data = prepare_data(config)
    router, embedder = _load_router(config, data)
    pairs, skipped = _resolve_pairs(config, data, router)
    val = data.rows("val").drop_duplicates("prompt")
    clean = _clean_mask(embedder, config, data, val["prompt"].tolist())
    val = val.loc[clean]
    prompts = val["prompt"].tolist()
    if not prompts:
        raise ValueError("val split is empty after the contamination filter")
    scores = router.tier_scores(prompts)
    math_patterns = cfg.get(config, "gate.math_categories", None)
    is_math = (
        _is_math(val["category"], math_patterns) if math_patterns else np.zeros(len(val), bool)
    )
    out_dir = experiment_dir(config)
    # is_math lets serving compute alpha on the non-maths questions when the math gate is on.
    np.savez(out_dir / _REFERENCE_FILE, scores=scores, is_math=is_math)
    thresholds: dict[str, Any] = {}
    for pair, strong, weak in pairs:
        p = Router.pair_probability(scores, strong.tier, weak.tier)
        thresholds[pair["name"]] = {
            "strong_tier": strong.tier,
            "weak_tier": weak.tier,
            "rates": calibrate_thresholds(p, strong_rates),
        }
    payload = {
        "n_reference_prompts": len(prompts),
        "n_reference_removed": int((~clean).sum()),
        "n_reference_math": int(is_math.sum()),
        "pairs": thresholds,
        "skipped_pairs": skipped,
    }
    _write_json(out_dir / _THRESHOLDS_FILE, payload)
    return payload


def _summary_row(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_questions": summary["n_questions"],
        "strong_mean": summary["strong_mean"],
        "weak_mean": summary["weak_mean"],
        "apgr": summary["apgr"],
        "cpt_50": summary["cpt_50"],
        "cpt_80": summary["cpt_80"],
        "random_apgr": summary["random"]["apgr_mean"],
        "random_apgr_ci95": summary["random"]["apgr_ci95"],
    }


def evaluate(config: Config) -> dict[str, Any]:
    """Score every configured pair on the test questions, overall and per benchmark group."""
    data = prepare_data(config)
    router, embedder = _load_router(config, data)
    pairs, skipped = _resolve_pairs(config, data, router)
    test_rows = data.rows("test")
    test_questions = test_rows.drop_duplicates("prompt_id")

    clean = _clean_mask(embedder, config, data, test_questions["prompt"].tolist())
    clean_ids = set(test_questions.loc[clean, "prompt_id"])
    n_removed = int((~clean).sum())
    log.info("contamination: removed %d of %d test questions", n_removed, len(test_questions))
    # Tier scores once for every clean test prompt; each pair is then a cheap difference.
    clean_prompts = sorted(set(test_questions.loc[clean, "prompt"]))
    all_scores = router.tier_scores(clean_prompts)
    row_of = {p: i for i, p in enumerate(clean_prompts)}

    seed = int(cfg.get(config, "seed", 0))
    n_random = int(cfg.get(config, "eval.random_seeds", 20))
    min_group = int(cfg.get(config, "eval.min_group_questions", 30))
    groups = cfg.get(config, "eval.benchmark_groups", None) or {}
    out_dir = experiment_dir(config) / "eval"
    results: dict[str, Any] = {}
    for pair, _, _ in pairs:
        bench, strong, weak = pair_benchmark(
            test_rows, pair["strong"], pair["weak"], data.tiers, clean_ids, data.model_tiers
        )
        rows = np.fromiter((row_of[p] for p in bench["prompt"]), np.int64, len(bench))
        scores = Router.check_probabilities(
            Router.pair_probability(all_scores[rows], strong.tier, weak.tier), len(bench)
        )
        bench = bench.assign(group=group_labels(bench["category"], groups))
        pair_result: dict[str, Any] = {
            "strong": {
                "name": strong.name,
                "tier": strong.tier,
                "held_out": strong.name in data.assigned,
            },
            "weak": {"name": weak.name, "tier": weak.tier, "held_out": weak.name in data.assigned},
        }
        subsets = [("all", np.ones(len(bench), dtype=bool))]
        subsets += [(g, (bench["group"] == g).to_numpy()) for g in sorted(bench["group"].unique())]
        for subset, mask in subsets:
            if subset != "all" and mask.sum() < min_group:
                continue
            part = bench.loc[mask].reset_index(drop=True)
            try:
                metrics = runner.summarise(scores[mask], part, n_random, seed)
            except ValueError as err:  # e.g. both sides equally good on this subset
                log.warning("pair %s, subset %s skipped: %s", pair["name"], subset, err)
                pair_result[subset] = {"n_questions": int(mask.sum()), "undefined": str(err)}
                continue
            summary = {
                "experiment": config["name"],
                "router": router.registry_name,
                "pair": pair["name"],
                "benchmark": subset,
                "strong": pair_result["strong"],
                "weak": pair_result["weak"],
                "seed": seed,
                "holdout_groups": data.holdout_groups,
                "n_contaminated_removed": n_removed,
                **metrics,
            }
            runner.write_results(out_dir / pair["name"] / subset, summary, scores[mask], part)
            pair_result[subset] = _summary_row(summary)
        results[pair["name"]] = pair_result
    return {
        "experiment": config["name"],
        "router": router.registry_name,
        "n_test_questions": len(test_questions),
        "n_contaminated_removed": n_removed,
        "pairs": results,
        "skipped_pairs": skipped,
    }


def sweep(config: Config) -> dict[str, Any]:
    """Fit every point of ``sweep.grid`` (router params) on train and score it on val.

    The winner has the highest APGR averaged over the eval pairs. Test questions are never
    scored; nothing but ``sweep.json`` and the resolved config is written.
    """
    points = expand_grid(cfg.get(config, "sweep.grid"))
    out_dir = experiment_dir(config)
    cfg.save_resolved(config, out_dir / _RESOLVED_FILE)
    data = prepare_data(config)
    battles = train_battles(config, data)
    seed = int(cfg.get(config, "seed", 0))
    base_params = cfg.get(config, "router.params", None) or {}
    embedder = primed_embedder(config, data)
    train_embeddings = embedder.embed(unique_prompts(battles))

    def fitted(point: dict[str, Any]) -> Router:
        router = ROUTERS.create(
            cfg.get(config, "router.name"), seed=seed, **{**base_params, **point}
        )
        router.fit(
            battles,
            train_embeddings if router.uses_embeddings else None,
            embedder if router.uses_embeddings else None,
        )
        return router

    val_rows = data.rows("val")
    questions = val_rows.drop_duplicates("prompt_id")
    clean = _clean_mask(embedder, config, data, questions["prompt"].tolist())
    clean_ids = set(questions.loc[clean, "prompt_id"])
    prompts = sorted(set(questions.loc[clean, "prompt"]))
    row_of = {p: i for i, p in enumerate(prompts)}

    router = fitted(points[0])
    pairs, skipped = _resolve_pairs(config, data, router)
    n_random = int(cfg.get(config, "eval.random_seeds", 20))
    benches: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int, int]] = {}
    baseline: dict[str, Any] = {}
    for pair, _, _ in pairs:
        bench, strong, weak = pair_benchmark(
            val_rows, pair["strong"], pair["weak"], data.tiers, clean_ids, data.model_tiers
        )
        s, w = bench["strong_score"].to_numpy(float), bench["weak_score"].to_numpy(float)
        try:
            random = metrics_mod.random_baseline(s, w, n_random, seed)
        except ValueError as err:  # both sides equally good on val: APGR is undefined
            log.warning("sweep pair %s skipped: %s", pair["name"], err)
            skipped[pair["name"]] = str(err)
            continue
        rows = np.fromiter((row_of[p] for p in bench["prompt"]), np.int64, len(bench))
        benches[pair["name"]] = (rows, s, w, strong.tier, weak.tier)
        baseline[pair["name"]] = {"n_questions": len(bench), **random}
    if not benches:
        raise ValueError("no eval pair can be scored on val")

    results: list[dict[str, Any]] = []
    for i, point in enumerate(points):
        if i:
            router = fitted(point)
        scores = router.tier_scores(prompts)
        by_pair: dict[str, Any] = {}
        for name, (rows, s, w, strong_tier, weak_tier) in benches.items():
            p = Router.check_probabilities(
                Router.pair_probability(scores[rows], strong_tier, weak_tier), len(rows)
            )
            low, high = np.quantile(p, [0.2, 0.8])
            by_pair[name] = {
                "apgr": metrics_mod.apgr(p, s, w),
                "cpt_50": metrics_mod.cpt(p, s, w, 0.5),
                "cpt_80": metrics_mod.cpt(p, s, w, 0.8),
                # Width of the alpha range that moves the Strong share from 80% to 20%.
                "alpha_range_20_80": float(high - low),
            }
        mean_apgr = float(np.mean([r["apgr"] for r in by_pair.values()]))
        log.info("sweep %d/%d %s: mean APGR %.4f", i + 1, len(points), point, mean_apgr)
        results.append({"params": point, "mean_apgr": mean_apgr, "pairs": by_pair})
    payload = {
        "experiment": config["name"],
        "router": router.registry_name,
        "split": "val",
        "n_questions": len(clean_ids),
        "n_contaminated_removed": int((~clean).sum()),
        "seed": seed,
        "random": baseline,
        "skipped_pairs": skipped,
        "best": results[select_best(results)],
        "results": results,
    }
    _write_json(out_dir / _SWEEP_FILE, payload)
    return payload


def _gate_questions(config: Config, data: PreparedData, split: str) -> tuple[list[str], np.ndarray]:
    """Distinct prompts of a split with their maths label (any question of the text is maths)."""
    questions = data.rows(split).drop_duplicates(["prompt", "category"])
    labels = _is_math(questions["category"], cfg.get(config, "gate.math_categories", []))
    frame = pd.DataFrame({"prompt": questions["prompt"].to_numpy(), "is_math": labels})
    grouped = frame.groupby("prompt", sort=True)["is_math"].max()
    return grouped.index.tolist(), grouped.to_numpy(dtype=bool)


def _clean_gate_questions(
    config: Config, data: PreparedData, split: str, embedder: Embedder
) -> tuple[list[str], np.ndarray, int]:
    """``_gate_questions`` without the prompts contaminated with train; also the removed count."""
    prompts, labels = _gate_questions(config, data, split)
    clean = _clean_mask(embedder, config, data, prompts)
    kept = [p for p, keep in zip(prompts, clean, strict=True) if keep]
    return kept, labels[clean], int((~clean).sum())


def _gate_scores(gate: MathGate, prompts: list[str]) -> np.ndarray:
    return gate.math_probability(prompts) if prompts else np.empty(0)


def gate_fit(config: Config) -> dict[str, Any]:
    """Fit the math gate on train questions and choose tau on val for the target precision."""
    out_dir = experiment_dir(config)
    cfg.save_resolved(config, out_dir / _RESOLVED_FILE)
    data = prepare_data(config)
    gate = build_gate(config)
    prompts, labels = _gate_questions(config, data, "train")
    embedder: Embedder | None = None
    embeddings = None
    filter_embedder = primed_embedder(config, data)
    if gate.uses_embeddings:
        embedder = filter_embedder
        embeddings = embedder.embed(prompts)
    gate.fit(prompts, labels, embeddings, embedder)
    gate.save(out_dir / "gate")

    target = float(cfg.get(config, "gate.target_precision", 0.95))
    val_prompts, val_labels, n_val_removed = _clean_gate_questions(
        config, data, "val", filter_embedder
    )
    tau = threshold_for_precision(_gate_scores(gate, val_prompts), val_labels, target)
    val = gate_metrics(_gate_scores(gate, val_prompts), val_labels, tau)
    reached = bool(val["precision"] >= target)
    if not reached:
        log.warning("gate: no tau reaches precision %.2f on val; tau=%.4f", target, tau)
    _write_json(
        out_dir / _GATE_THRESHOLD_FILE,
        {
            "tau": tau,
            "target_precision": target,
            "target_reached": reached,
            "n_val_removed": n_val_removed,
            "val": val,
        },
    )
    return {
        "experiment": config["name"],
        "gate": gate.registry_name,
        "n_train": len(prompts),
        "train_math_share": float(np.mean(labels)),
        "tau": tau,
        "target_reached": reached,
        "val": val,
    }


def gate_evaluate(config: Config) -> dict[str, Any]:
    """Precision / recall of the fitted gate and of the baseline gate on the test questions."""
    out_dir = experiment_dir(config)
    data = prepare_data(config)
    embedder = primed_embedder(config, data)
    gate = MathGate.load(out_dir / "gate", embedder)
    tau = float(_read_json(out_dir / _GATE_THRESHOLD_FILE, "gate-fit")["tau"])
    test_prompts, test_labels, n_removed = _clean_gate_questions(config, data, "test", embedder)
    result: dict[str, Any] = {
        "experiment": config["name"],
        "n_contaminated_removed": n_removed,
        "gate": {
            "name": gate.registry_name,
            **gate_metrics(_gate_scores(gate, test_prompts), test_labels, tau),
        },
    }
    if cfg.get(config, "gate.baseline", None):
        baseline = build_gate(config, "gate.baseline")
        target = float(cfg.get(config, "gate.target_precision", 0.95))
        val_prompts, val_labels, _ = _clean_gate_questions(config, data, "val", embedder)
        base_tau = threshold_for_precision(_gate_scores(baseline, val_prompts), val_labels, target)
        result["baseline"] = {
            "name": baseline.registry_name,
            **gate_metrics(_gate_scores(baseline, test_prompts), test_labels, base_tau),
        }
    _write_json(out_dir / "eval" / "gate" / "summary.json", result)
    return result


def _load_experiment(directory: Path) -> Config:
    return _read_json(directory / _RESOLVED_FILE, "fit / gate-fit")


def build_role_router(config: Config) -> tuple[RoleRouter, RoleConfig]:
    """Load the router, reference scores and gate named by a serving config."""
    roles = RoleConfig.from_dict(cfg.get(config, "serving.roles"))
    router = gate = tau = reference = reference_is_math = None
    router_dir = cfg.get(config, "serving.router_experiment", None)
    if router_dir:
        directory = Path(router_dir)
        router_embedder = build_embedder(_load_experiment(directory), use_cache=False)
        router = Router.load(directory / "router", router_embedder)
        reference_path = directory / _REFERENCE_FILE
        if not reference_path.exists():
            raise FileNotFoundError(f"{reference_path} not found; run 'calibrate' first")
        with np.load(reference_path) as stored:
            reference = stored["scores"]
            reference_is_math = stored["is_math"] if "is_math" in stored else None
    gate_dir = cfg.get(config, "serving.gate_experiment", None)
    if gate_dir:
        directory = Path(gate_dir)
        gate = MathGate.load(
            directory / "gate", build_embedder(_load_experiment(directory), use_cache=False)
        )
        tau = float(_read_json(directory / _GATE_THRESHOLD_FILE, "gate-fit")["tau"])
    return RoleRouter(gate, tau, router, reference, reference_is_math), roles


def route(config: Config, prompts: Sequence[str]) -> list[dict[str, Any]]:
    """Role decision for each prompt under the serving config's roles and slider."""
    role_router, roles = build_role_router(config)
    decisions = role_router.decide(list(prompts), roles)
    return [{"prompt": p, **d.to_dict()} for p, d in zip(prompts, decisions, strict=True)]


def report(config: Config) -> dict[str, Any]:
    """Headline numbers of every pair and benchmark evaluated for this experiment."""
    eval_dir = experiment_dir(config) / "eval"
    rows = []
    for path in sorted(eval_dir.glob("*/*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "pair": summary["pair"],
                "benchmark": summary["benchmark"],
                "router": summary["router"],
                **_summary_row(summary),
                "random_cpt_50": summary["random"]["cpt_50_mean"],
                "random_cpt_80": summary["random"]["cpt_80_mean"],
            }
        )
    gate_path = eval_dir / "gate" / "summary.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8")) if gate_path.exists() else None
    return {"experiment": config["name"], "router": rows, "gate": gate}
