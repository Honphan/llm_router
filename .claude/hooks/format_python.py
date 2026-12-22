#!/usr/bin/env python3
"""PostToolUse(Edit|Write): ruff-format and auto-fix the edited Python file.

Remaining lint errors are sent back to Claude (exit 2 → stderr shown to Claude).
Silently does nothing when ruff is not installed.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import project_dir, read_input, rel_to_project, venv_tool  # noqa: E402


def main() -> None:
    tool_input = read_input().get("tool_input") or {}
    path = tool_input.get("file_path") or ""
    if not path.endswith(".py") or not Path(path).exists():
        return
    rel = rel_to_project(path)
    if rel is None or rel.startswith(("third_party/", ".venv/")):
        return
    ruff = venv_tool("ruff")
    if not ruff:
        return
    cwd = project_dir()
    subprocess.run([ruff, "format", "--quiet", path], cwd=cwd, capture_output=True, timeout=30)
    subprocess.run([ruff, "check", "--fix", "--quiet", path], cwd=cwd, capture_output=True, timeout=30)
    res = subprocess.run(
        [ruff, "check", "--output-format", "concise", path],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if res.returncode != 0:
        out = (res.stdout or res.stderr).strip()
        print(f"ruff vẫn báo lỗi sau khi tự sửa {rel}:\n{out[-2000:]}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
