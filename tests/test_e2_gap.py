"""E2 command, control check and the F2 figure on handwritten SWE-agent style trajectories."""

import json
import runpy
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cachetrace import cli, ledger
from cachetrace.config import cache_root
from cachetrace.experiments import e2_gap as e2
from cachetrace.schema import Call, Message, MessageTable, Trajectory, split_of
from cachetrace.store import PartWriter, part_path

FIGURE = Path(__file__).resolve().parents[1] / "figures" / "f2_gap.py"
ARGS = ["gap", "--split", "dev", "--datasets", "sweagent"]
MARK = "Old environment output: (3 lines omitted)"


def trajectory(i: int, steps: int, entry: str, elide: bool) -> Trajectory:
    """system, task, then (assistant k, observation k); with ``elide`` every observation but
    the newest is replaced by a marker in the exact inputs (the published history keeps all)."""
    table = MessageTable()
    head = [
        table.add(Message.make("system", "You are a software agent.")),
        table.add(Message.make("user", f"Task {i}: fix the failing test.")),
    ]
    marker = table.add(Message.make("user", MARK))
    turns: list[tuple[int, int]] = []
    calls = []
    for k in range(steps):
        inp = list(head)
        for j, (a, o) in enumerate(turns):
            inp += [a, marker if elide and j < len(turns) - 1 else o]
        a = table.add(Message.make("assistant", f"step {k} of task {i}", None, (("bash", "ls"),)))
        calls.append(Call(k, inp, a))
        obs = "\n".join(f"output line {j} of step {k} in task {i}" for j in range(3))
        turns.append((a, table.add(Message.make("user", obs))))
    history = list(head) + [m for pair in turns for m in pair]
    procs = ["last_n_observations"] if elide else ["cache_control"]
    return Trajectory(
        f"{entry}/task-{i}",
        "sweagent",
        "swe-agent",
        "1.0",
        "swe-bench",
        f"task-{i}",
        "m",
        "exact",
        table.msgs,
        calls,
        history,
        {
            "entry": entry,
            "final_kind": "published",
            "history_processors": procs,
            "tokens_sent": 100 * steps,
        },
    )


@pytest.fixture
def e2_input(tmp_path, monkeypatch):
    home = tmp_path / "data"
    home.mkdir()
    (home / "tok").symlink_to(cache_root() / "tok", target_is_directory=True)
    monkeypatch.setenv("CACHETRACE_HOME", str(home))
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path / "results")
    led = ledger.DatasetLedger("sweagent")
    with PartWriter(part_path("sweagent", "part")) as writer:
        for entry, elide in (("E_elide", True), ("E_cc1", False), ("E_cc2", False)):
            n = i = 0
            while n < 4:
                i += 1
                t = trajectory(i, 3 + i % 4, entry, elide)
                if split_of(t) != "dev":
                    continue
                writer.write(t, "dev")
                e = led.entry(entry)
                e.listed += 1
                e.kept += 1
                e.calls += len(t.calls)
                n += 1
    ledger.save(led)
    v = CliRunner().invoke(cli.app, ["verify-tokens", "--split", "dev", "--datasets", "sweagent"])
    assert v.exit_code == 0, v.output
    return tmp_path / "results" / "dev"


@pytest.mark.parametrize("split", ["main", "all"])
def test_gap_guard(tmp_path, monkeypatch, split):
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path / "results")
    r = CliRunner().invoke(cli.app, ["gap", "--split", split])
    assert r.exit_code == 2 and "results/FREEZE" in r.output


def test_gap_refuses_other_datasets(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path / "results")
    r = CliRunner().invoke(cli.app, ["gap", "--split", "dev", "--datasets", "mini_v2"])
    assert r.exit_code == 2


def test_gap_end_to_end_control_cells_and_figure(e2_input, monkeypatch):
    r = CliRunner().invoke(cli.app, ARGS)
    assert r.exit_code == 0, (r.output, r.exception)
    assert "decomposition identity: ok (12 trajectories)" in r.output
    assert "control cells within 1%: yes" in r.output and "est_main_s" in r.output
    doc = json.loads((e2_input / "e2_gap.json").read_text())
    assert doc["split"] == "dev" and doc["r_grid"] == [0.0, 0.1, 0.25]
    assert doc["control"]["within_tolerance"] is True
    cells = {c["entry"]: c for c in doc["cells"]}
    assert set(cells) == {"E_elide", "E_cc1", "E_cc2"}  # D3 entries are never pooled
    for name in ("E_cc1", "E_cc2"):
        s = cells[name]["summary"]
        assert cells[name]["control"] and cells[name]["within_tolerance"]
        assert s["U_ratio"] == 1.0 and s["cost_ratio"]["0.1"] == 1.0 and s["R_diff_pp"] == 0.0
    el = cells["E_elide"]
    assert not el["control"]
    s = el["summary"]
    assert s["final_kind"] == ["published"] and s["trajectories"] == 4
    assert s["U_ratio"] > 1 and s["cost_ratio"]["0.1"] > 1 and s["R_diff_pp"] > 0
    assert s["decomposition"]["tokens"]["side_thread"] == 0
    assert s["decomposition"]["tokens"]["prefix_break"] == s["U_exact"] - s["U_recon"]
    assert s["ci95"] is None and not s["ci_reportable"]
    assert s["tokens_sent"]["trajectories"] == 4 and s["tokens_sent"]["missing"] == 0
    assert s["tokens_sent"]["ratio_exact_to_tokens_sent"] == pytest.approx(
        s["prompt_exact"] / s["tokens_sent"]["tokens_sent"]
    )

    monkeypatch.setattr(sys, "argv", ["f2_gap.py", "--split", "dev"])
    runpy.run_path(str(FIGURE), run_name="__main__")
    for ext in ("pdf", "png"):
        assert (e2_input / "fig" / f"f2_gap.{ext}").stat().st_size > 1000


def test_a_control_cell_off_by_more_than_one_percent_prints_no():
    s = {"U_ratio": 1.02, "cost_ratio": {"0.1": 1.0}}
    assert not e2.within_tolerance(s)
    assert e2.within_tolerance({"U_ratio": 1.009, "cost_ratio": {"0.1": 0.991}})


def test_merge_keeps_other_datasets():
    old = {
        "split": "dev",
        "source_sha256": "old",
        "dataset_revisions": {"lmcache": "r1"},
        "cells": [{"dataset": "lmcache", "level": "entry", "entry": "x", "control": False}],
    }
    new = {
        "split": "dev",
        "dataset_revisions": {"sweagent": "s"},
        "control": {"within_tolerance": True},
        "cells": [
            {"dataset": "sweagent", "level": "entry", "entry": "a", "control": True}
            | {"within_tolerance": True}
        ],
    }
    out = e2.merge(old, new)
    assert [c["dataset"] for c in out["cells"]] == ["lmcache", "sweagent"]
    assert out["cells"][0]["source_sha256"] == "old"
    assert out["control"]["within_tolerance"] is True
