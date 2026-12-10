"""Shared helpers for llm-router Claude Code hooks (stdlib only)."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path


def read_input() -> dict:
    try:
        return json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return {}


def project_dir() -> Path:
    return Path(os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()).resolve()


def rel_to_project(path: str) -> str | None:
    """Project-relative POSIX path, or None when the path is outside the project."""
    try:
        p = Path(path).resolve()
        return p.relative_to(project_dir()).as_posix()
    except (ValueError, OSError):
        return None


def venv_tool(name: str) -> str | None:
    """Prefer the project's .venv binary, fall back to PATH."""
    for sub in ("bin", "Scripts"):
        for filename in (name, f"{name}.exe"):  # Windows venvs only ship <name>.exe
            cand = project_dir() / ".venv" / sub / filename
            if cand.exists():
                return str(cand)
    return shutil.which(name)


def pre_tool_decision(decision: str, reason: str) -> None:
    """Emit a PreToolUse decision ('allow' | 'deny' | 'ask') and exit 0."""
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": decision,
                    "permissionDecisionReason": reason,
                }
            },
            ensure_ascii=False,
        )
    )
    sys.exit(0)
