"""E3 command, the real-data elision check, T4 and F3 on handwritten trajectories."""

import importlib.util
import json
import runpy
import sys
from pathlib import Path

import pytest
from test_breaks import synthetic
from test_e2_gap import trajectory
from typer.testing import CliRunner

from cachetrace import cli, ledger
from cachetrace.config import cache_root
from cachetrace.experiments import e3_breaks as e3
from cachetrace.schema import split_of
from cachetrace.store import PartWriter, part_path

ROOT = Path(__file__).resolve().parents[1]
FIGURE = ROOT / "figures" / "f3_breaks.py"
SPEC = importlib.util.spec_from_file_location("make_tables", ROOT / "tools" / "make_tables.py")
make_tables = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(make_tables)


def _write(dataset: str, trajs) -> None:
    led = ledger.DatasetLedger(dataset)
    with PartWriter(part_path(dataset, "part")) as writer:
        for t in trajs:
            writer.write(t, "dev")
            e = led.entry(t.flags["entry"])
            e.listed += 1
            e.kept += 1
            e.calls += len(t.calls)
    ledger.save(led)


@pytest.fixture
def e3_input(tmp_path, monkeypatch):
    home = tmp_path / "data"
    home.mkdir()
    (home / "tok").symlink_to(cache_root() / "tok", target_is_directory=True)
    monkeypatch.setenv("CACHETRACE_HOME", str(home))
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path / "results")
    d3 = []
    for entry, elide in (("E_elide", True), ("E_cc", False)):
        i = 0
        while sum(t.flags["entry"] == entry for t in d3) < 3:
            i += 1
            t = trajectory(i, 8 + i % 4, entry, elide)
            if split_of(t) == "dev":
                d3.append(t)
    _write("sweagent", d3)
    d1 = [t for t in (synthetic(i, 8 + i % 3) for i in range(60)) if split_of(t) == "dev"][:3]
    assert len(d1) == 3
    _write("mini_v2", d1)
    for ds in ("sweagent", "mini_v2"):
        v = CliRunner().invoke(cli.app, ["verify-tokens", "--split", "dev", "--datasets", ds])
        assert v.exit_code == 0, v.output
    return tmp_path / "results" / "dev"


@pytest.mark.parametrize("split", ["main", "all"])
def test_breaks_guard(tmp_path, monkeypatch, split):
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path / "results")
    r = CliRunner().invoke(cli.app, ["breaks", "--split", split])
    assert r.exit_code == 2 and "results/FREEZE" in r.output


def test_breaks_end_to_end_table_and_figure(e3_input, monkeypatch):
    r = CliRunner().invoke(cli.app, ["breaks", "--split", "dev", "--datasets", "sweagent"])
    assert r.exit_code == 0, (r.output, r.exception)
    out = r.output
    assert "real-data check E_elide: history_elided share of lost tokens 1.0000" in out
    assert "unknown share" in out and "est_main_s" in out
    assert "injection on mini_v2: trajectories 3 skipped (breaks without an injection) 0" in out
    assert "merge configuration matches recall target 0.95: yes" in out
    doc = json.loads((e3_input / "e3_breaks.json").read_text())
    cells = {c["entry"]: c for c in doc["cells"]}
    assert set(cells) == {"E_elide", "E_cc"}
    el = cells["E_elide"]["summary"]
    assert cells["E_elide"]["elision_entry"] and not cells["E_cc"]["elision_entry"]
    assert el["breaks"] > 0 and el["lost_by_cause"]["history_elided"] == el["lost_tokens"]
    assert el["lost_by_label_raw"] == {"history_elided/marker": el["lost_tokens"]}
    assert el["unknown_share"] == 0.0 and el["thread_starts"] == 0
    cc = cells["E_cc"]["summary"]
    assert cc["breaks"] == 0 and cc["unknown_share"] is None
    assert doc["real_data_checks"] == [
        {"entry": "E_elide", "history_elided_share": 1.0, "ok": True}
    ]
    inj = doc["injection"]
    assert inj["per_cause"]["history_elided"]["recall"] == 1.0
    assert inj["per_cause"]["reasoning_dropped"]["recall"] == 1.0

    assert make_tables.main(["T4", "--split", "dev"]) == 0
    table = (e3_input / "tables" / "t4_injection.tex").read_text()
    assert r"\texttt{history\_elided} &" in table and "kept" in table
    assert r"\texttt{metadata\_only} & 0 & 0 & 0 & -- & -- & not injected" in table
    monkeypatch.setattr(sys, "argv", ["f3_breaks.py", "--split", "dev"])
    runpy.run_path(str(FIGURE), run_name="__main__")
    for ext in ("pdf", "png"):
        assert (e3_input / "fig" / f"f3_breaks.{ext}").stat().st_size > 1000


def test_merged_causes_are_reported_as_unknown():
    rows = [
        {
            "calls": 3,
            "prompt": 100,
            "breaks": 2,
            "lost": 30,
            "lost_by_cause": {"compaction": 20, "history_elided": 10},
            "breaks_by_cause": {"compaction": 1, "history_elided": 1},
            "lost_by_label": {"compaction": 20, "history_elided/marker": 10},
            "unknown_message_append_only": 0,
            "unknown_message_append_only_lost": 0,
            "thread_starts": 0,
            "thread_start_lost": 0,
        }
    ]
    s = e3.summarize(rows, {"compaction"})
    assert "compaction" not in s["lost_by_cause"]
    assert s["lost_by_cause"]["unknown"] == 20 and s["unknown_share"] == pytest.approx(2 / 3)
    assert s["lost_by_cause_raw"]["compaction"] == 20


def test_config_names_only_known_causes(tmp_path, monkeypatch):
    cfg = e3.load_config() | {"merged_into_unknown": ["no_such_cause"]}
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path / "results")
    with pytest.raises(ValueError, match="unknown causes"):
        e3.run("dev", ["sweagent"], "qwen3", tmp_path, lambda s: None, cfg)
