#!/usr/bin/env python3
"""PreToolUse(Bash): project conventions for shell commands.

- deny bare `pip install` (dependencies go through pyproject.toml + `uv pip install -e`)
- deny recursive deletes of data/, experiments/, src/, tests/, .claude/
- deny printing secrets from .env
- ask before history-rewriting git commands
Best effort only: permission rules and the sandbox are the hard boundary.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import pre_tool_decision, read_input  # noqa: E402

DENY = [
    (
        re.compile(r"(?<![\w-])(?<!uv )(?:python3?\s+-m\s+)?pip3?\s+install\b"),
        "Không cài gói lẻ. Thêm phụ thuộc vào pyproject.toml rồi chạy `uv pip install -e \".[...]\"`.",
    ),
    (
        re.compile(r"\brm\s+(?:-\w*[rR]\w*\s+)+(?:\./)?(?:data|experiments|src|tests|\.claude)(?:/|\s|$)"),
        "Không xoá đệ quy data/, experiments/, src/, tests/ hay .claude/. Hỏi người dùng nếu thật sự cần.",
    ),
    (
        re.compile(r"\b(?:cat|less|more|head|tail|grep|sed|awk|printenv|env)\b[^|;&]*\.env\b(?!\.example)"),
        "Không đọc hay in khóa API trong .env. Kiểm tra biến có tồn tại bằng `test -n \"$TEN_BIEN\"`.",
    ),
]

ASK = [
    (re.compile(r"\bgit\s+push\b.*(?:--force\b|-f\b|--force-with-lease\b)"), "git push --force ghi đè lịch sử từ xa."),
    (re.compile(r"\bgit\s+reset\s+--hard\b"), "git reset --hard xoá thay đổi chưa commit."),
    (re.compile(r"\bgit\s+clean\s+-\w*f"), "git clean -f xoá file chưa theo dõi (có thể gồm data/ cục bộ)."),
]


def main() -> None:
    cmd = (read_input().get("tool_input") or {}).get("command") or ""
    for pattern, reason in DENY:
        if pattern.search(cmd):
            pre_tool_decision("deny", reason)
    for pattern, reason in ASK:
        if pattern.search(cmd):
            pre_tool_decision("ask", reason)


if __name__ == "__main__":
    main()
