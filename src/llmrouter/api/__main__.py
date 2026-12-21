"""Run the Router API: ``python -m llmrouter.api --config configs/serving/app.yaml``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from llmrouter import config as cfg
from llmrouter.config import load_config


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m llmrouter.api", description=__doc__)
    parser.add_argument(
        "--config", required=True, help="serving YAML, e.g. configs/serving/app.yaml"
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    import uvicorn

    from llmrouter.api.app import create_app

    config = load_config(args.config, args.overrides)
    app = create_app(config)
    uvicorn.run(
        app,
        host=str(cfg.get(config, "api.host", "127.0.0.1")),
        port=int(cfg.get(config, "api.port", 8000)),
        log_level="debug" if args.verbose else "info",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
