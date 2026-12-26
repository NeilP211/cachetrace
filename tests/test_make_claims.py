"""tools/make_claims.py: --check-freeze on a throwaway git repository, and --check."""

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


# ---------------------------------------------------------------- --check


DOC = {
    "split": "main",
    "cells": [
        {"dataset": "d", "entry": "a/b", "summary": {"U_ratio": 3.5, "ci95": {"U_ratio": [3, 4]}}},
        {"dataset": "d", "entry": "c", "summary": {"U_ratio": 1.0, "flag": True}},
    ],
    "p4": {"by_scaffold": {"d:s": {"arrive.lru_W": {"median": 0.97}}}},
}


def test_pointer_selects_list_elements_and_escapes():
    assert mc.resolve(DOC, "/cells/[dataset=d,entry=a~1b]/summary/U_ratio") == 3.5
    assert mc.resolve(DOC, "/cells/1/summary/U_ratio") == 1.0
    assert mc.resolve(DOC, "/p4/by_scaffold/d:s/arrive.lru_W/median") == 0.97
    for bad in ("/cells/[dataset=d]/summary", "/cells/[entry=z]", "/missing", "cells"):
        with pytest.raises(KeyError):
            mc.resolve(DOC, bad)


def _claims(r, entries):
    import yaml

    (r / "results" / "main").mkdir(parents=True, exist_ok=True)
    (r / "results" / "main" / "x.json").write_text(json.dumps(DOC))
    (r / "paper").mkdir(exist_ok=True)
    (r / "paper" / "claims.yaml").write_text(yaml.safe_dump({"claims": entries}))


def _claim(cid, hyp, pointer, **extra):
    base = {
        "id": cid,
        "hypothesis": hyp,
        "text": "v {value:.2f}",
        "evidence": "results/main/x.json",
    }
    return {**base, "pointer": pointer, **extra}


def test_check_resolves_every_claim(tmp_path, capsys):
    good = [
        _claim(
            "a",
            "H1",
            "/cells/[entry=a~1b]/summary/U_ratio",
            ci="/cells/[entry=a~1b]/summary/ci95/U_ratio",
            text="U {value:.1f} ({lo}..{hi})",
        ),
        _claim("b", "H2", "/cells/[entry=c]/summary/U_ratio"),
        _claim("c", "H3", "/cells/1/summary/U_ratio"),
        _claim("d", "H4", "/p4/by_scaffold/d:s/arrive.lru_W/median"),
        _claim("e", "H5", "/cells/1/summary/U_ratio"),
    ]
    _claims(tmp_path, good)
    assert mc.main(["--check", "--repo", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "claim: a [H1] U 3.5 (3..4) (results/main/x.json)" in out
    assert "claims check: ok (5 claims resolved, 0 problems)" in out


@pytest.mark.parametrize(
    "bad, message",
    [
        (_claim("x", "H1", "/cells/[entry=c]/summary/flag"), "is not a number"),
        (_claim("x", "H1", "/cells/[entry=zz]/summary/U_ratio"), "matches 0 elements"),
        (_claim("x", "H1", "/cells/0/summary/U_ratio", ci="/cells/0/summary/U_ratio"), "pair"),
        (_claim("x", "H1", "/cells/0/summary/U_ratio", text="{nope}"), "does not format"),
        (_claim("x", "H1", "/a", evidence="results/dev/x.json"), "not a JSON file under"),
        ({"id": "x", "hypothesis": "H1"}, "lacks text, evidence, pointer"),
    ],
)
def test_check_reports_unresolved_claims(tmp_path, capsys, bad, message):
    others = [_claim(h, h, "/cells/0/summary/U_ratio") for h in ("H1", "H2", "H3", "H4", "H5")]
    _claims(tmp_path, [*others, bad])
    assert mc.main(["--check", "--repo", str(tmp_path)]) == 1
    assert message in capsys.readouterr().out


def test_check_needs_every_hypothesis(tmp_path, capsys):
    _claims(tmp_path, [_claim("a", "H1", "/cells/0/summary/U_ratio")])
    assert mc.main(["--check", "--repo", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "no claim for H2" in out and "no claim for H5" in out


@pytest.mark.parametrize(
    "flags, word",
    [
        ({"provisional": True}, "provisional"),
        ({"provisional": False, "simulated": True}, "simulated"),
        ({"provisional": False, "valid": False}, "invalid"),
    ],
)
def test_check_refuses_flagged_evidence(tmp_path, capsys, flags, word):
    entries = [_claim(h, h, "/cells/0/summary/U_ratio") for h in ("H1", "H2", "H3", "H4")]
    entries.append(_claim("t", "H5", "/r2", evidence="results/main/e7.json"))
    _claims(tmp_path, entries)
    path = tmp_path / "results" / "main" / "e7.json"
    path.write_text(json.dumps({"r2": 0.97, "provisional": False, "valid": True}))
    assert mc.main(["--check", "--repo", str(tmp_path)]) == 0
    path.write_text(json.dumps({"r2": 0.97, **flags}))
    assert mc.main(["--check", "--repo", str(tmp_path)]) == 1
    assert f"results/main/e7.json is {word}" in capsys.readouterr().out


VALUES = {"A.b": 2.5, "A.b.lo": 1.0, "A.n": 1960}


def test_verdict_checks_hold_or_are_reported():
    ok = {"hypothesis": "H1", "checks": ["A.b > 2", "A.b.lo >= 1", "A.n == 1960"]}
    assert mc.check_verdicts([ok], VALUES) == []
    bad = {"hypothesis": "H1", "checks": ["A.b < 2", "A.c > 0"]}
    assert mc.check_verdicts([bad], VALUES) == [
        "verdict H1: A.b < 2 does not hold (2.5)",
        "verdict H1: no claim A.c",
    ]


def test_fill_takes_names_with_dots_and_refuses_unknown_ones():
    assert mc.fill("x {A.b:.2f} of {A.n:,}, {A.b.lo}", VALUES) == "x 2.50 of 1,960, 1.0"
    with pytest.raises(KeyError):
        mc.fill("{A.c}", VALUES)


def test_committed_outline_is_current_and_covers_every_hypothesis():
    repo = Path(__file__).parents[1]
    text = (repo / "paper" / "claims.md").read_text()
    assert text == mc.render_claims(repo)
    doc = mc.load_claims(repo)
    assert [v["hypothesis"] for v in doc["verdicts"]] == list(mc.REQUIRED_HYPOTHESES)
    assert all(v["checks"] for v in doc["verdicts"])
    assert text.count("\n- **") == len(doc["claims"])
