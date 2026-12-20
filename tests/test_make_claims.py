"""tools/make_claims.py --check-freeze on a throwaway git repository."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "make_claims", Path(__file__).parents[1] / "tools" / "make_claims.py"
)
mc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mc)

ENTRY = """# Deviations

## D1. Example
- Files: `src/cachetrace/a.py`
- Reason: a bug found after the freeze
- Before: 1.00
- After: 1.01
"""


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    for rel in ("src/cachetrace/a.py", "src/cachetrace/engines/e.py", "config/x.toml"):
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        (r / rel).write_text("v = 1\n")
    (r / "src/cachetrace/experiments").mkdir()
    (r / "src/cachetrace/experiments/e7_replay.py").write_text("v = 1\n")
    git(r, "init", "-q")
    git(r, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    git(r, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "plan")
    git(r, "tag", "prereg-freeze")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=r, capture_output=True, text=True
    ).stdout.strip()
    (r / "results").mkdir()
    (r / "results" / "FREEZE").write_text(head + "\n")
    return r, head


def test_clean_freeze_passes(repo, capsys):
    r, _ = repo
    assert mc.check_freeze(r) == []
    assert mc.main(["--check-freeze", "--repo", str(r)]) == 0
    assert "freeze check: ok" in capsys.readouterr().out


def test_changed_frozen_file_needs_a_complete_deviation(repo):
    r, _ = repo
    (r / "src/cachetrace/a.py").write_text("v = 2\n")
    (r / "config/new.toml").write_text("n = 1\n")
    problems = mc.check_freeze(r)
    assert any("src/cachetrace/a.py changed" in p for p in problems)
    assert any("config/new.toml changed" in p for p in problems)
    (r / "config/new.toml").unlink()
    (r / "docs").mkdir()
    (r / "docs/deviations.md").write_text(ENTRY)
    assert mc.check_freeze(r) == []
    (r / "docs/deviations.md").write_text(ENTRY.replace("- After: 1.01\n", ""))
    problems = mc.check_freeze(r)
    assert any("lacks after" in p for p in problems)
    assert mc.main(["--check-freeze", "--repo", str(r)]) == 1


def test_engine_check_is_exempt(repo):
    r, _ = repo
    (r / "src/cachetrace/engines/e.py").write_text("v = 2\n")
    (r / "src/cachetrace/experiments/e7_replay.py").write_text("v = 2\n")
    assert mc.check_freeze(r) == []


def test_freeze_file_must_name_the_tag(repo):
    r, _ = repo
    (r / "results" / "FREEZE").write_text("0" * 40 + "\n")
    assert any("does not name the commit" in p for p in mc.check_freeze(r))
    (r / "results" / "FREEZE").unlink()
    assert any("FREEZE does not exist" in p for p in mc.check_freeze(r))


def test_main_results_carry_split_and_freeze(repo):
    r, head = repo
    (r / "results" / "main").mkdir()
    out = r / "results" / "main" / "e2_gap.json"
    out.write_text(json.dumps({"split": "main", "freeze": head}))
    assert mc.check_freeze(r) == []
    out.write_text(json.dumps({"split": "dev", "freeze": None}))
    problems = mc.check_freeze(r)
    assert any("split is not main" in p for p in problems)
    assert any("freeze hash" in p for p in problems)


def test_tag_with_main_results_fails(tmp_path):
    r = tmp_path / "r"
    (r / "results" / "main").mkdir(parents=True)
    (r / "results" / "main" / "e1.json").write_text("{}")
    git(r, "init", "-q")
    git(r, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    git(r, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x")
    git(r, "tag", "prereg-freeze")
    assert any("holds main-split results" in p for p in mc.check_freeze(r))


def test_missing_tag(tmp_path):
    git(tmp_path, "init", "-q")
    assert mc.check_freeze(tmp_path) == ["tag prereg-freeze does not exist"]
