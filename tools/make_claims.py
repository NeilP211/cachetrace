"""Claims of the results pack and the freeze check.

``--check-freeze`` exits 0 only if
- ``results/FREEZE`` names the commit of the tag ``prereg-freeze``,
- that tag holds no file under ``results/main/``,
- every file under ``src/cachetrace`` and ``config`` is unchanged since the tag (committed or
  not, new files included) or is named in a complete entry of ``docs/deviations.md`` (files,
  reason, before, after); ``src/cachetrace/engines/`` and ``experiments/e7_replay.py`` are exempt
  because the engine check may adapt to an engine (section 7.1 of the plan),
- every ``results/main/*.json`` has ``"split": "main"`` and the freeze hash.

Usage: uv run python tools/make_claims.py --check-freeze [--repo PATH]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TAG = "prereg-freeze"
FROZEN = ("src/cachetrace", "config")
EXEMPT = ("src/cachetrace/engines/", "src/cachetrace/experiments/e7_replay.py")
FIELDS = ("files", "reason", "before", "after")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout


def changed_since_tag(repo: Path) -> list[str]:
    """Frozen paths that differ from the tag in the working tree, new untracked files included."""
    tracked = _git(repo, "diff", "--name-only", TAG, "--", *FROZEN).split()
    new = _git(repo, "ls-files", "--others", "--exclude-standard", "--", *FROZEN).split()
    return sorted(p for p in set(tracked) | set(new) if not p.startswith(EXEMPT))


def deviation_entries(text: str) -> list[dict]:
    """Entries are '## ' sections with '- Files:', '- Reason:', '- Before:', '- After:' lines."""
    entries = []
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        title, _, body = block.partition("\n")
        entry = {"title": title.strip()}
        for line in body.splitlines():
            m = re.match(r"^- (Files|Reason|Before|After):\s*(.*)$", line.strip())
            if m:
                entry[m.group(1).lower()] = m.group(2).strip()
        entry["paths"] = re.findall(r"`([^`]+)`", entry.get("files", ""))
        entries.append(entry)
    return entries


def check_freeze(repo: Path) -> list[str]:
    problems = []
    freeze_file = repo / "results" / "FREEZE"
    try:
        tagged = _git(repo, "rev-list", "-n1", TAG).strip()
    except subprocess.CalledProcessError:
        return [f"tag {TAG} does not exist"]
    if not freeze_file.exists():
        problems.append("results/FREEZE does not exist")
    elif freeze_file.read_text().strip() != tagged:
        problems.append(f"results/FREEZE does not name the commit of {TAG} ({tagged})")
    in_tag = [p for p in _git(repo, "ls-tree", "-r", TAG, "--name-only").split()]
    leaked = [p for p in in_tag if p.startswith("results/main/")]
    if leaked:
        problems.append(f"{TAG} holds main-split results: {leaked[:5]}")
    dev_path = repo / "docs" / "deviations.md"
    entries = deviation_entries(dev_path.read_text()) if dev_path.exists() else []
    covered = {}
    for e in entries:
        missing = [f for f in FIELDS if not e.get(f)]
        if missing:
            problems.append(f"deviation '{e['title']}' lacks {', '.join(missing)}")
            continue
        for p in e["paths"]:
            covered[p] = e["title"]
    for p in changed_since_tag(repo):
        if p not in covered:
            problems.append(f"{p} changed since {TAG} and is not named in docs/deviations.md")
    main = repo / "results" / "main"
    for path in sorted(main.glob("*.json")) if main.exists() else []:
        doc = json.loads(path.read_text())
        if doc.get("split") != "main":
            problems.append(f"{path.relative_to(repo)}: split is not main")
        if doc.get("freeze") != tagged:
            problems.append(f"{path.relative_to(repo)}: freeze hash is not {tagged}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check-freeze", action="store_true")
    ap.add_argument("--repo", type=Path, default=REPO)
    args = ap.parse_args(argv)
    if not args.check_freeze:
        ap.error("nothing to do: pass --check-freeze")
    problems = check_freeze(args.repo)
    for p in problems:
        print(f"freeze check: {p}")
    changed = changed_since_tag(args.repo) if not problems else []
    print(f"freeze check: {'ok' if not problems else 'FAILED'} ({len(changed)} changed files)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
