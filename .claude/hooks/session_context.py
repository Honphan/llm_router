#!/usr/bin/env python3
"""SessionStart: print a short snapshot of the repo; Claude Code adds stdout to context."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import project_dir  # noqa: E402


def git(*args: str) -> str:
    try:
        res = subprocess.run(["git", *args], cwd=project_dir(), capture_output=True, text=True, timeout=5)
        return res.stdout.strip() if res.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def latest_experiments(n: int = 3) -> list[str]:
    root = project_dir() / "experiments"
    if not root.is_dir():
        return []
    dirs = sorted((d for d in root.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True)
    lines = []
    for d in dirs[:n]:
        parts = []
        # layout: eval/<pair>/<subset>/summary.json; only the overall subset ("all") to stay short
        for summary in sorted((d / "eval").glob("*/all/summary.json")):
            try:
                s = json.loads(summary.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            apgr = s.get("apgr", s.get("APGR"))
            if isinstance(apgr, (int, float)):
                parts.append(f"{summary.parent.parent.name} APGR={apgr:.3f}")
        lines.append(f"- {d.name}: " + (", ".join(parts) if parts else "chưa evaluate"))
    return lines


def main() -> None:
    out: list[str] = ["Ảnh chụp repo llm-router lúc mở phiên:"]
    branch = git("branch", "--show-current")
    if branch:
        dirty = [line for line in git("status", "--porcelain").splitlines() if line.strip()]
        out.append(f"- nhánh `{branch}`, {len(dirty)} file chưa commit")
    pd = project_dir()
    if not (pd / ".venv").exists():
        out.append("- chưa có .venv: chạy lệnh cài trong CLAUDE.md trước khi test")
    if not (pd / ".env").exists():
        out.append("- chưa có .env: không gọi API trả phí; embedder local vẫn dùng được")
    if os.environ.get("CLAUDE_CODE_REMOTE") == "true":
        out.append("- phiên cloud: không có dữ liệu cục bộ trong data/, experiments/")
    exps = latest_experiments()
    if exps:
        out.append("Thí nghiệm gần nhất:")
        out.extend(exps)
    print("\n".join(out))


if __name__ == "__main__":
    main()
