#!/usr/bin/env python3
"""Stop: before Claude ends a turn, check the code is green and the change is logged.

1. Code check: when a .py file changed since the last green run, run lint + fast tests.
   - skips when the fingerprint in .claude/.state/last_green is unchanged
   - on failure, blocks the stop and hands Claude the tail of the output to fix
2. Log check: when files under src/, configs/ or tests/ are uncommitted and newer than every
   log file in docs/experiments/, block once and ask for a log entry.
   - reminds once per set of changes (fingerprint in .claude/.state/log_reminded)

Both are skipped on the re-check after a block (stop_hook_active) to avoid loops.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import project_dir, read_input, venv_tool  # noqa: E402

PYTEST_MARKERS = "not slow and not network"
TIMEOUT_S = 240
LOG_WATCHED = ("src", "configs", "tests")
LOG_DIR = "docs/experiments"
MAX_LISTED = 8


def git(*args: str) -> str:
    res = subprocess.run(["git", *args], cwd=project_dir(), capture_output=True, text=True)
    return res.stdout if res.returncode == 0 else ""


def changed_files(*pathspecs: str) -> list[str]:
    """Uncommitted (modified, staged or untracked) files matching the pathspecs."""
    lines = git("status", "--porcelain", "--untracked-files=all", "--", *pathspecs).splitlines()
    return sorted({line[3:].split(" -> ")[-1].strip('"') for line in lines if line.strip()})


def digest(files: list[str]) -> str:
    """Hash of the file names and their content."""
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode())
        p = project_dir() / f
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def state_file(name: str) -> Path:
    return project_dir() / ".claude" / ".state" / name


def read_state(name: str) -> str:
    path = state_file(name)
    return path.read_text().strip() if path.exists() else ""


def write_state(name: str, value: str) -> None:
    path = state_file(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value)


def run(cmd: list[str]) -> tuple[int, str]:
    try:
        res = subprocess.run(
            cmd,
            cwd=project_dir(),
            capture_output=True,
            encoding="utf-8",
            errors="replace",  # child tools may write cp1252 on Windows
            timeout=TIMEOUT_S,
        )
        return res.returncode, (res.stdout + res.stderr)
    except subprocess.TimeoutExpired:
        return 1, f"{' '.join(cmd)} vượt quá {TIMEOUT_S}s"


def check_code() -> str | None:
    """Reason to block when lint or the fast tests fail; None when green or nothing changed."""
    files = changed_files("*.py")
    if not files:
        return None
    fp = digest(files)
    if read_state("last_green") == fp:
        return None

    failures: list[str] = []
    ruff = venv_tool("ruff")
    if ruff:
        code, out = run([ruff, "check", "--output-format", "concise", "src", "tests"])
        if code != 0:
            failures.append("ruff check:\n" + out[-1500:])
    python = venv_tool("python") or sys.executable
    if (project_dir() / "tests").is_dir():
        code, out = run([python, "-m", "pytest", "-q", "-x", "-m", PYTEST_MARKERS])
        if code not in (0, 5):  # 5 = no tests collected
            failures.append("pytest:\n" + out[-2500:])

    if failures:
        return (
            "Code Python đã đổi nhưng kiểm tra nhanh chưa xanh. Sửa rồi mới kết thúc.\n\n"
            + "\n\n".join(failures)
        )
    write_state("last_green", fp)
    return None


def newest_mtime(paths: list[Path]) -> float:
    return max((p.stat().st_mtime for p in paths if p.is_file()), default=0.0)


def log_files() -> list[Path]:
    root = project_dir() / LOG_DIR
    return [root / "LOG.md", *sorted((root / "log").glob("*.md"))]


def check_log() -> str | None:
    """Reason to block when uncommitted changes are newer than every log file; else None."""
    files = changed_files(*LOG_WATCHED)
    present = [project_dir() / f for f in files if (project_dir() / f).is_file()]
    if not present or newest_mtime(log_files()) >= newest_mtime(present):
        return None
    fp = digest(files)
    if read_state("log_reminded") == fp:
        return None
    write_state("log_reminded", fp)

    listed = "\n".join(f"- {f}" for f in files[:MAX_LISTED])
    if len(files) > MAX_LISTED:
        listed += f"\n- ... và {len(files) - MAX_LISTED} file khác"
    return (
        "Có thay đổi chưa được ghi log (các file dưới đây mới hơn mọi file log):\n"
        f"{listed}\n\n"
        "Ghi một mục có ngày theo khuôn ở đầu docs/experiments/log/sw_ranking.md:\n"
        "- thay đổi của một router hoặc thí nghiệm của nó -> docs/experiments/log/<router>.md\n"
        "- thay đổi phần dùng chung (data, evaluation, embeddings, llm, cli, pipeline) -> "
        "docs/experiments/log/khung.md\n"
        "- mốc đáng kể hoặc kết quả mới -> thêm vào docs/experiments/LOG.md\n"
        "Nếu chỉ là sửa vặt (chính tả, format, đổi tên) thì nói rõ là không cần ghi log rồi "
        "kết thúc; lời nhắc này không lặp lại cho cùng một trạng thái file."
    )


def main() -> None:
    data = read_input()
    if data.get("stop_hook_active"):
        return
    if not git("rev-parse", "--is-inside-work-tree").strip():
        return
    reason = check_code() or check_log()
    if reason:
        print(json.dumps({"decision": "block", "reason": reason}, ensure_ascii=False))


if __name__ == "__main__":
    main()
