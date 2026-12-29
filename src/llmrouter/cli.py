"""Command line: ``python -m llmrouter <command> --config <experiment.yaml>``.

Commands: prepare-data, info, sweep, fit, calibrate, evaluate, gate-fit, gate-evaluate, route,
report.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from typing import Any

from llmrouter import pipeline
from llmrouter.config import load_config

log = logging.getLogger("llmrouter")

DESCRIPTIONS = {
    "prepare-data": "download public raw data and convert it to the correctness table",
    "info": "describe questions, splits, model tiers and tier battles",
    "sweep": "score a grid of router parameters (sweep.grid) on the val split",
    "fit": "fit the easy/hard router on the train split and save it",
    "calibrate": "store val-set tier scores (alpha reference) and thresholds for eval pairs",
    "evaluate": "APGR / CPT of every eval pair on the test split, with the random baseline",
    "gate-fit": "fit the math gate on train and choose tau on val",
    "gate-evaluate": "precision / recall of the math gate and its baseline on test",
    "route": "pick a role (Math / Small / Strong) for prompts with a serving config",
    "report": "print the headline numbers of an experiment",
}


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="experiment or serving YAML file")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one config value, e.g. router.params.gamma=5 (repeatable)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llmrouter", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    parsers = {}
    for name, description in DESCRIPTIONS.items():
        parsers[name] = commands.add_parser(name, help=description, description=description)
        _add_common(parsers[name])
    parsers["calibrate"].add_argument(
        "--pct",
        dest="rates",
        action="append",
        type=float,
        default=[],
        help="target share of non-maths queries sent to Strong, 0-1 (repeatable)",
    )
    parsers["route"].add_argument(
        "--prompt", action="append", default=[], help="prompt to route (repeatable)"
    )
    return parser


def _run(args: argparse.Namespace) -> Any:
    config = load_config(args.config, args.overrides)
    steps = {
        "prepare-data": pipeline.prepare_sources,
        "info": pipeline.info,
        "sweep": pipeline.sweep,
        "fit": pipeline.fit,
        "evaluate": pipeline.evaluate,
        "gate-fit": pipeline.gate_fit,
        "gate-evaluate": pipeline.gate_evaluate,
        "report": pipeline.report,
    }
    if args.command in steps:
        return steps[args.command](config)
    if args.command == "calibrate":
        return pipeline.calibrate(config, args.rates or [0.2, 0.5, 0.8])
    if args.command == "route":
        if not args.prompt:
            raise ValueError("give at least one --prompt")
        return pipeline.route(config, args.prompt)
    raise ValueError(f"unknown command {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )
    try:
        result = _run(args)
    except (FileNotFoundError, KeyError, ValueError, TypeError) as error:
        log.error("%s", error)
        return 1
    sys.stdout.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return 0
