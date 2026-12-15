import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cachetrace import ledger
from cachetrace.cli import FreezeError, app, freeze_guard
from cachetrace.fetch import save_plan
from cachetrace.store import iter_dataset

FIX = Path(__file__).parent / "fixtures" / "mini_v2"


def test_ledger_balance_and_roundtrip(tmp_path):
    led = ledger.DatasetLedger("d")
    e = led.entry("E")
    e.listed = 3
    e.kept = 1
    e.drop("duplicate", "E/a")
    assert not e.balanced()
    with pytest.raises(AssertionError):
        ledger.save(led, tmp_path)
    e.drop("not_append_only", "E/b")
    assert e.balanced()
    ledger.save(led, tmp_path)
    back = ledger.load("d", tmp_path)
    assert back.entries["E"].dropped == {"duplicate": 1, "not_append_only": 1}
    with pytest.raises(ValueError):
        e.drop("bored", "E/c")


def test_freeze_guard(tmp_path):
    freeze_guard("dev", tmp_path)
    for s in ("main", "all"):
        with pytest.raises(FreezeError):
            freeze_guard(s, tmp_path)
    (tmp_path / "FREEZE").write_text("abc\n")
    freeze_guard("main", tmp_path)
    freeze_guard("all", tmp_path)
    with pytest.raises(ValueError):
        freeze_guard("test", tmp_path)


def _install(cache_home, entries):
    """Put fixture files where a plan says they are and write that plan."""
    items, manifest = [], []
    selected = []
    for entry, files in entries.items():
        for iid, src in files.items():
            rel = f"raw/mini_v2/{entry}/{iid}.traj.json"
            dst = cache_home / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            doc = json.loads(src.read_text())
            doc["instance_id"] = iid
            data = json.dumps(doc).encode()
            dst.write_bytes(data)
            url = f"https://h/{entry}/{iid}"
            items.append(dict(entry=entry, iid=iid, url=url, size=len(data), etag="e", path=rel))
            manifest.append(
                dict(url=url, etag="e", bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            )
            if iid not in selected:
                selected.append(iid)
    save_plan(
        {
            "dataset": "mini_v2",
            "entries": list(entries),
            "per_file_cap_bytes": 10**6,
            "selected": selected,
            "missing": {},
            "over_cap_in_entry": {},
            "planned_bytes": 0,
            "items": items,
        }
    )
    (cache_home / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in manifest))


def test_normalize_ledger_and_split_check(cache_home):
    _install(
        cache_home,
        {
            "E1": {"a__a-1": FIX / "chat.traj.json", "a__a-2": FIX / "responses.traj.json"},
            "E2": {"a__a-1": FIX / "chat.traj.json", "a__a-2": FIX / "chat.traj.json"},
        },
    )
    # E2/a__a-1 is byte-identical to E1/a__a-1: dropped as a duplicate of the earlier entry.
    runner = CliRunner()
    r = runner.invoke(app, ["normalize", "mini_v2", "--split", "all"])
    assert r.exit_code == 0, r.output
    assert "listed==kept+dropped True" in r.output
    led = ledger.load("mini_v2")
    assert led.entries["E1"].kept == 2
    assert led.entries["E2"].kept == 1 and led.entries["E2"].dropped == {"duplicate": 1}
    trajs = list(iter_dataset("mini_v2"))
    assert sorted(t.traj_id for t in trajs) == ["E1/a__a-1", "E1/a__a-2", "E2/a__a-2"]
    r = runner.invoke(app, ["split-check"])
    assert r.exit_code == 0, r.output
    assert "tasks in both splits: 0" in r.output
    r = runner.invoke(app, ["ledger"])
    assert r.exit_code == 0 and "E2" in r.output


def test_normalize_drops_and_partial_split(cache_home, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    doc = json.loads((FIX / "chat.traj.json").read_text())
    doc["messages"][3]["tool_call_id"] = "zz"
    orphan = tmp_path / "orphan.json"
    orphan.write_text(json.dumps(doc))
    _install(cache_home, {"E1": {"a__a-1": FIX / "chat.traj.json", "a__a-3": orphan}})
    shutil.copy(bad, cache_home / "raw/mini_v2/E1/a__a-1.traj.json")
    r = CliRunner().invoke(app, ["normalize", "mini_v2"])
    assert r.exit_code == 0, r.output
    e = ledger.load("mini_v2").entries["E1"]
    assert e.dropped == {"parse_error": 1, "not_append_only": 1} and e.kept == 0
    assert e.balanced()
    r = CliRunner().invoke(app, ["normalize", "mini_v2", "--split", "dev"])
    assert r.exit_code == 0 and "store and ledger not written" in r.output


def test_check_style_finds_problems(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
    import check_style

    monkeypatch.setattr(check_style, "ROOT", tmp_path)
    (tmp_path / "tests" / "fixtures").mkdir(parents=True)
    ok = tmp_path / "ok.md"
    ok.write_text("plain - text\n")
    dash = tmp_path / "dash.md"
    dash.write_text("a " + chr(0x2014) + " b\n")
    big_fix = tmp_path / "tests" / "fixtures" / "big.json"
    big_fix.write_text("x" * 3000)
    excerpt = tmp_path / "ex.txt"
    image = "docker.io/swebench/sweb.eval.x86_64." + "astropy" + "_1776_" + "astropy-1:latest"
    excerpt.write_text(image + "\n")
    probs = check_style.check([ok, dash, big_fix, excerpt])
    assert len(probs) == 3
    assert any("em dash" in p for p in probs)
    assert check_style.check([ok]) == []
