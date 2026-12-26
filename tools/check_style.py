"""Repository hygiene checks run in CI.

- no em or en dash characters in tracked text files;
- no file over 1 MB;
- no long verbatim excerpt of a dataset: a test fixture over 2 KB fails, and so does any tracked
  file that contains a line typical of the raw leaderboard files (a SWE-bench docker image name
  or a provider response id).
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = {chr(0x2014): "em dash", chr(0x2013): "en dash"}
MAX_FILE_BYTES = 1_000_000
MAX_FIXTURE_BYTES = 2_048
EXCERPT_PATTERNS = [
    re.compile(r"docker\.io/swebench/sweb\.eval\.x86_64\.[a-z0-9_]+_1776_"),
    re.compile(r"\bresp_[A-Za-z0-9+/=]{40,}"),
    re.compile(r"\btoolu_[A-Za-z0-9]{20,}"),
]
TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".toml",
    ".txt",
    ".yml",
    ".yaml",
    ".json",
    ".cfg",
    ".tex",
    ".csv",
    ".jsonl",
    ".ini",
    ".html",
    ".svg",
    "",
}
SKIP = {"uv.lock"}


def tracked_files() -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
        ).stdout.decode()
        files = [ROOT / f for f in out.split("\0") if f]
    except (subprocess.CalledProcessError, FileNotFoundError):
        files = []
    # Also check new files that are not tracked yet, so the check runs before a commit.
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z", "--others", "--exclude-standard"],
            cwd=ROOT,
            capture_output=True,
            check=True,
        ).stdout.decode()
        files += [ROOT / f for f in out.split("\0") if f]
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return sorted({f for f in files if f.is_file()})


def check(files: list[Path]) -> list[str]:
    problems = []
    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        size = f.stat().st_size
        if size > MAX_FILE_BYTES:
            problems.append(f"{rel}: {size} bytes, over {MAX_FILE_BYTES}")
        if rel.startswith("tests/fixtures/") and size > MAX_FIXTURE_BYTES:
            problems.append(f"{rel}: fixture is {size} bytes, over {MAX_FIXTURE_BYTES}")
        if f.name in SKIP or f.suffix not in TEXT_SUFFIXES:
            continue
        try:
            text = f.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for ch, name in FORBIDDEN.items():
            if ch in text:
                line = text[: text.index(ch)].count("\n") + 1
                problems.append(f"{rel}:{line}: {name}")
        if rel != "tools/check_style.py":
            for pat in EXCERPT_PATTERNS:
                if pat.search(text):
                    problems.append(f"{rel}: looks like a raw dataset excerpt ({pat.pattern})")
    return problems


def main() -> int:
    problems = check(tracked_files())
    for p in problems:
        print(p)
    print(f"check_style: {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
