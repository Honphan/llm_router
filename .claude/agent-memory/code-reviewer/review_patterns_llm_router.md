---
name: review-patterns-llm-router
description: Recurring weak spots found reviewing llm-router three-roles refactor (2026-12-10); check these first in future reviews
metadata:
  type: project
---

Math core (tier_battles weights, battles_to_tensor, linear_bt gradient, BT MM, threshold_for_precision,
threshold_for_rate) was verified correct on 2026-12-10; 116 fast tests pass with
`.venv/Scripts/python.exe -m pytest -q -m "not slow and not network"`. Do not re-derive from scratch;
look for the integration-level problems below.

Recurring patterns:
- Invariant 6 is applied to router `evaluate` only: gate-evaluate (test) and calibrate (val reference)
  skip the cosine>=0.95 contamination filter. Split is by prompt_id, not by prompt text, so duplicate
  texts can straddle splits.
- Pipeline steps recompute prepare_data from config instead of reading tiers.json written by `fit`;
  no consistency check between router.n_tiers / tiers and the evaluate-time config.
- CachingEmbedder keys the cache on the whole set of texts: any different subset (per-pair bench,
  val, single `route` prompt) is a cache miss (bge-m3 CPU = hours) and each `route` call writes new
  cache files containing user prompt embeddings.
- Full correctness table (~4M rows with prompt string per row) is loaded in one pandas frame:
  RAM risk on 8 GB.
- evaluate loops over pairs with no per-pair error handling; one bad pair (same tier, equal means ->
  pgr ValueError) aborts the run after partial writes.

**Why:** these are cross-module integration issues that unit tests with synthetic data miss.
**How to apply:** on future reviews of pipeline/data/embeddings changes, check these first.
