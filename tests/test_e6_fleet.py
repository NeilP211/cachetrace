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
    return make_input(tmp_path, monkeypatch, "dev")


def make_input(tmp_path, monkeypatch, split):
    """Twenty sessions of one split, two entries, verified and censused; main needs FREEZE."""
    if split == "main":
        (tmp_path / "results").mkdir(exist_ok=True)
        (tmp_path / "results" / "FREEZE").write_text("0" * 40 + "\n")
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
            if split_of(t) != split:
                continue
            writer.write(t, split)
            e = led.entry(entry)
            e.listed += 1
            e.kept += 1
            e.calls += len(t.calls)
            n += 1
    ledger.save(led)
    verify = CliRunner().invoke(cli.app, ["verify-tokens", "--split", split, "--datasets", ds])
    assert verify.exit_code == 0, (verify.output, verify.exception)
    census = CliRunner().invoke(
        cli.app, ["census", "--split", split, "--datasets", ds, "--tokenizers", "qwen3"]
    )
    assert census.exit_code == 0, (census.output, census.exception)
    return tmp_path / "results" / split / "e6_fleet.json"


def test_fleet_command_checks_and_writes_rows(fleet_input):
    args = [*FLEET, "--concurrency", "4,64", "--capacity-x", "0.25,1,inf", "--block", "64"]
    r = CliRunner().invoke(cli.app, [*args, "--ttl", "5,inf", "--seeds", "2"])
    assert r.exit_code == 0, (r.output, r.exception)
    out = re.sub(r"\x1b\[[0-9;]*m", "", r.output)
    # 2 cells x 2 concurrency levels x 2 seeds; fleets without a session row run it as a check.
    assert "longest match over all earlier requests: ok (8 fleets, tolerance 0)" in out
    assert "vs E1 best scope: ok (8 fleets, tolerance 0)" in out
    assert "vs results e1_census.json: ok (8 fleets, tolerance 0)" in out
    assert "simulated requests per second" in out and "est_main_s total" in out
    doc = json.loads(fleet_input.read_text())
    assert doc["split"] == "dev" and len(doc["cells"]) == 2
    cell = doc["cells"][0]
    assert cell["sessions_in_cell"] == 10 and cell["calls_in_cell"] == 30
    assert cell["static_prefix_tokens"] > 100
    publishes = {r["publish"] for r in cell["rows"]}
    assert publishes == {"done", "arrive"}
    # Core: 2 concurrency levels x (2 capacities x 2 policies + unbounded) x 2 publish settings.
    # Sensitivity at concurrency 64: one TTL row and the session row per publish setting.
    assert cell["grid_cells"] == {"core": 2 * 2 * 5 * 2, "sensitivity": 2 * 2}
    tiers = {(r["tier"], r["group"]) for r in cell["rows"]}
    assert tiers == {("core", "core"), ("sensitivity", "ttl_and_scope")}
    for row in cell["rows"]:
        n = 2 if row["tier"] == "core" else 1
        assert len(row["overflow_blocks"]) == n and len(row["R"]) == n
        assert row["note"] is None
        if row["tier"] == "sensitivity":
            assert row["concurrency"] == 64 and row["seed"] == [20261214]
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
    r = CliRunner().invoke(cli.app, [*FLEET, "--concurrency", "4", "--block", "64", "--seeds", "1"])
    assert r.exit_code == 1
    assert "FAILED (2 of 2 fleets differ)" in r.output


@pytest.mark.parametrize("name", ["f6_capacity", "f7_ttl"])
def test_figures_write_both_formats(fleet_input, monkeypatch, name):
    args = [*FLEET, "--concurrency", "4,64", "--block", "64", "--ttl", "5,inf", "--seeds", "2"]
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
    r = CliRunner().invoke(cli.app, [*FLEET, "--concurrency", "4", "--block", "64", "--seeds", "1"])
    assert r.exit_code == 0, (r.output, r.exception)
    assert "longest match over all earlier requests: ok (2 fleets, tolerance 0)" in r.output
    assert "vs results e1_census.json: not run" in r.output
    doc = json.loads(fleet_input.read_text())
    assert {f["sessions"] for c in doc["cells"] for f in c["fleets"]} == {4}


def test_fleet_command_runs_the_whole_tiered_grid(fleet_input):
    r = CliRunner().invoke(cli.app, FLEET)
    assert r.exit_code == 0, (r.output, r.exception)
    out = re.sub(r"\x1b\[[0-9;]*m", "", r.output)
    # 16 fleets per cell (15 core, 1 at B=16), 2 cells.
    assert "longest match over all earlier requests: ok (32 fleets, tolerance 0)" in out
    assert "vs E1 best scope: ok (32 fleets, tolerance 0)" in out
    assert "vs results e1_census.json: ok (32 fleets, tolerance 0)" in out
    assert "grid cells per mini_v2 cell: core 336 sensitivity 20" in out
    for tier in ("core", "sensitivity", "prepare", "total"):
        assert f"est_main_s {tier}: " in out
    doc = json.loads(fleet_input.read_text())
    for cell in doc["cells"]:
        assert cell["grid_cells"] == {"core": 336, "sensitivity": 20}
        tiers = [r["tier"] for r in cell["rows"]]
        assert tiers.count("core") == 112 and tiers.count("sensitivity") == 20
        assert {f["tier"] for f in cell["fleets"]} == {"core", "sensitivity"}
        assert {s for r in cell["rows"] for s in r["seed"]} == {20261214, 20261215, 20261216}
    est = doc["estimate_main"]
    assert set(est["by_tier"]) == {"core", "sensitivity", "prepare"}
    assert est["est_main_s"] == sum(est["by_tier"].values())


def test_fleet_command_refuses_options_that_leave_no_cell(fleet_input):
    r = CliRunner().invoke(cli.app, [*FLEET, "--concurrency", "4", "--block", "16"])
    assert r.exit_code == 1 and "no grid cell" in r.output
