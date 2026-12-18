"""E6 grid, profiles and the fleet command on local handwritten data and the pinned tokenizer."""

import json
import math
import re
import runpy
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cachetrace import cli, ledger
from cachetrace.config import cache_root
from cachetrace.experiments import e6_fleet as e6
from cachetrace.schema import Call, Message, Trajectory, split_of
from cachetrace.store import PartWriter, part_path

FLEET = ["fleet", "--split", "dev", "--dataset", "mini_v2"]


def test_full_grid_settings():
    grid = e6.load_config()
    s = e6.settings(grid)
    # Per publish: 5 finite capacities x 2 policies + the unbounded row, 3 finite TTLs,
    # and the session-scope row.
    assert len(s) == 2 * (5 * 2 + 1 + 3 + 1)
    assert sum(x.is_ideal for x in s) == 2
    assert {x.publish for x in s} == {"done", "arrive"}


def test_grid_without_an_unbounded_capacity_still_has_the_ideal():
    grid = {**e6.load_config(), "capacity_x": [1.0], "ttl_s": [math.inf], "scopes": ["global"]}
    s = e6.settings(grid)
    assert [(x.capacity_x, x.policy) for x in s if x.publish == "done"] == [
        (1.0, "lru"),
        (1.0, "clairvoyant"),
        (math.inf, "lru"),
    ]


def test_profile_capacity_is_a_multiple_of_the_working_set():
    grid = e6.load_config()
    p = e6.Setting(0.5, "lru", None, "global", "done").profile(64, 10_000.0, grid)
    assert p.capacity_blocks == round(0.5 * 10_000 / 64)
    assert p.min_prefill == 0 and p.cache_output is False and p.capacity_counts == "all"
    assert e6.Setting(math.inf, "lru", 30.0, "global", "arrive").profile(16, 1.0, grid).ttl_s == 30


@pytest.mark.parametrize("split", ["main", "all"])
def test_fleet_guards_before_data_access(tmp_path, monkeypatch, split):
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path / "results")
    r = CliRunner().invoke(cli.app, ["fleet", "--split", split])
    assert r.exit_code == 2 and "results/FREEZE" in r.output


@pytest.fixture
def fleet_input(tmp_path, monkeypatch):
    """Twenty dev sessions of two entries with completion stamps and a shared system prompt."""
    home = tmp_path / "data"
    home.mkdir()
    (home / "tok").symlink_to(cache_root() / "tok", target_is_directory=True)
    monkeypatch.setenv("CACHETRACE_HOME", str(home))
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path / "results")
    # Fleets hold whole cells here, whatever the configured fleet size.
    config = e6.load_config()
    monkeypatch.setattr(e6, "load_config", lambda: {**config, "max_sessions": 2000})
    ds = "mini_v2"
    led = ledger.DatasetLedger(ds)
    system = "You are a careful agent. " * 20
    with PartWriter(part_path(ds, "part")) as writer:
        n = i = 0
        while n < 20:
            i += 1
            entry = "A" if n < 10 else "B"
            msgs = [Message.make("system", system), Message.make("user", f"task {i} " * 30)]
            calls = []
            for k in range(3):
                calls.append(Call(k, list(range(len(msgs))), len(msgs), None, 10.0 * k + 5.0))
                msgs.append(Message.make("assistant", f"step {k} of {i} " * 8))
                msgs.append(Message.make("user", f"output {k} " * (10 + i)))
            t = Trajectory(
                f"session-{i}",
                ds,
                "mini",
                None,
                "bench",
                f"task-{i}",
                "same-model",
                "append_only_by_design",
                msgs,
                calls,
                flags={"entry": entry},
            )
            if split_of(t) != "dev":
                continue
            writer.write(t, "dev")
            e = led.entry(entry)
            e.listed += 1
            e.kept += 1
            e.calls += len(t.calls)
            n += 1
    ledger.save(led)
    verify = CliRunner().invoke(cli.app, ["verify-tokens", "--split", "dev", "--datasets", ds])
    assert verify.exit_code == 0, (verify.output, verify.exception)
    census = CliRunner().invoke(
        cli.app, ["census", "--split", "dev", "--datasets", ds, "--tokenizers", "qwen3"]
    )
    assert census.exit_code == 0, (census.output, census.exception)
    return tmp_path / "results" / "dev" / "e6_fleet.json"


def test_fleet_command_checks_and_writes_rows(fleet_input):
    args = [*FLEET, "--concurrency", "4", "--capacity-x", "0.25,1,inf", "--block", "16"]
    r = CliRunner().invoke(cli.app, [*args, "--ttl", "5,inf", "--seeds", "2"])
    assert r.exit_code == 0, (r.output, r.exception)
    out = re.sub(r"\x1b\[[0-9;]*m", "", r.output)
    assert "longest match over all earlier requests: ok (4 fleets, tolerance 0)" in out
    assert "vs E1 best scope: ok (4 fleets, tolerance 0)" in out
    assert "vs results e1_census.json: ok (4 fleets, tolerance 0)" in out
    assert "simulated requests per second" in out and "est_main_s" in out
    doc = json.loads(fleet_input.read_text())
    assert doc["split"] == "dev" and len(doc["cells"]) == 2
    cell = doc["cells"][0]
    assert cell["sessions_in_cell"] == 10 and cell["calls_in_cell"] == 30
    assert cell["static_prefix_tokens"] > 100
    publishes = {r["publish"] for r in cell["rows"]}
    assert publishes == {"done", "arrive"}
    for row in cell["rows"]:
        assert len(row["overflow_blocks"]) == 2 and len(row["R"]) == 2
        if row["capacity_x"] == "inf" and row["scope"] == "global" and row["ttl_s"] == "none":
            assert row["R_rel_ideal"] == [1.0, 1.0]

    # Sessions of one entry share the system prompt, so the global ideal beats the session one.
    def ideal(scope):
        return next(
            r
            for r in cell["rows"]
            if r["capacity_x"] == "inf"
            and r["scope"] == scope
            and r["ttl_s"] == "none"
            and r["publish"] == "arrive"
        )

    assert ideal("global")["cached"][0] > ideal("session")["cached"][0]
    # A rerun takes every cell from the work cache.
    again = CliRunner().invoke(cli.app, [*args, "--ttl", "5,inf", "--seeds", "2"])
    assert again.exit_code == 0 and "cells computed: 0" in again.output


def test_fleet_command_fails_on_a_check_difference(fleet_input, monkeypatch):
    real = e6.expected_global_cached
    monkeypatch.setattr(e6, "expected_global_cached", lambda f, b: real(f, b) + 1)
    r = CliRunner().invoke(cli.app, [*FLEET, "--concurrency", "4", "--block", "16", "--seeds", "1"])
    assert r.exit_code == 1
    assert "FAILED (2 of 2 fleets differ)" in r.output


@pytest.mark.parametrize("name", ["f6_capacity", "f7_ttl"])
def test_figures_write_both_formats(fleet_input, monkeypatch, name):
    args = [*FLEET, "--concurrency", "4", "--block", "16", "--ttl", "5,inf", "--seeds", "2"]
    r = CliRunner().invoke(cli.app, args)
    assert r.exit_code == 0, (r.output, r.exception)
    script = Path(__file__).resolve().parents[1] / "figures" / f"{name}.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--split", "dev"])
    runpy.run_path(str(script), run_name="__main__")
    out = fleet_input.parent / "fig"
    assert (out / f"{name}.pdf").read_bytes().startswith(b"%PDF")
    assert (out / f"{name}.png").read_bytes().startswith(b"\x89PNG")


def test_fleets_smaller_than_the_cell_skip_only_the_whole_cell_check(fleet_input, monkeypatch):
    config = e6.load_config()
    monkeypatch.setattr(e6, "load_config", lambda: {**config, "max_sessions": 4})
    r = CliRunner().invoke(cli.app, [*FLEET, "--concurrency", "4", "--block", "16", "--seeds", "1"])
    assert r.exit_code == 0, (r.output, r.exception)
    assert "longest match over all earlier requests: ok (2 fleets, tolerance 0)" in r.output
    assert "vs results e1_census.json: not run" in r.output
    doc = json.loads(fleet_input.read_text())
    assert {f["sessions"] for c in doc["cells"] for f in c["fleets"]} == {4}
