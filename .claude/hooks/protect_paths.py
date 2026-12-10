#!/usr/bin/env python3
"""PreToolUse(Edit|Write|NotebookEdit): refuse edits to files the project treats as read-only.

Backs up the deny rules in settings.json with a reason Claude can act on.
"""

from __future__ import annotations

import fnmatch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import pre_tool_decision, read_input, rel_to_project  # noqa: E402

PROTECTED: list[tuple[str, str]] = [
    (".env", "Khóa API nằm trong .env; người dùng tự sửa file này. Dùng .env.example cho mẫu."),
    (".env.local", "Khóa API cá nhân; không sửa."),
    (
        "data/raw/*",
        "data/raw/ là dữ liệu gốc bất biến. "
        "Ghi bản biến đổi vào data/interim/ hoặc data/processed/.",
    ),
    (
        "experiments/*",
        "experiments/ chỉ do CLI ghi. Chạy lại lệnh llmrouter thay vì sửa kết quả; "
        "ghi nhận xét vào docs/experiments/log/<router>.md.",
    ),
    ("third_party/*", "third_party/ là mã nguồn bên ngoài (clone bởi make bench); không sửa."),
    (".venv/*", "Môi trường ảo; cài gói qua pyproject.toml + uv pip install."),
]


def main() -> None:
    data = read_input()
    tool_input = data.get("tool_input") or {}
    path = tool_input.get("file_path") or tool_input.get("notebook_path")
    if not path:
        return
    rel = rel_to_project(path)
    if rel is None:
        return
    for pattern, reason in PROTECTED:
        if fnmatch.fnmatch(rel, pattern):
            pre_tool_decision("deny", f"{rel}: {reason}")


if __name__ == "__main__":
    main()
