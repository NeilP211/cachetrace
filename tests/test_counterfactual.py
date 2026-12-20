"""E4 driver, its statistics and the F4 figure on handwritten trajectories."""

import json
import runpy
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cachetrace import cli, ledger
from cachetrace.config import cache_root
from cachetrace.experiments import e4_counterfactual as e4
from cachetrace.schema import Call, Message, MessageTable, Trajectory, split_of
from cachetrace.store import PartWriter, part_path

FIGURE = Path(__file__).resolve().parents[1] / "figures" / "f4_counterfactual.py"
CENSUS = ["census", "--split", "dev", "--datasets", "mini_v2", "--tokenizers", "qwen3"]
ARGS = ["counterfactual", "--split", "dev", "--datasets", "mini_v2"]


@pytest.mark.parametrize("split", ["main", "all"])
def test_counterfactual_guard(tmp_path, monkeypatch, split):
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path / "results")
    r = CliRunner().invoke(cli.app, ["counterfactual", "--split", split])
    assert r.exit_code == 2 and "results/FREEZE" in r.output


def test_settings_grid_matches_the_plan():
    names = [s["name"] for s in e4.settings()]
    assert names[0] == "identity" and len(names) == 1 + 9 + 3 + 4 + 3 + 1
    assert "elide_k5_b1" in names and "compact_65536_0.2" in names
    assert [s["name"] for s in e4.settings(["elide"])][1:] == [
        f"elide_k{k}_b{b}" for k in (1, 5, 20) for b in (1, 5, 20)
    ]


def row(ident, setting):
    # [calls, prompt, cached at B = 1, 16, 64, 128, 256]
    return {
        "identity": [2, ident[0], ident[1], 0, 0, 0, 0],
        "x": [2, setting[0], setting[1], 0, 0, 0, 0],
    }


def test_contrast_by_hand():
    # identity: T0 = 200, K0 = 150, U0 = 50; setting: Tt = 120, Kt = 40, Ut = 80
    rows = [row((100, 75), (60, 20)), row((100, 75), (60, 20))]
    c = e4.contrast(rows, "x")
    assert c["rel_change_total"] == pytest.approx(120 / 200 - 1)
    assert c["rel_change_U"] == pytest.approx(80 / 50 - 1)
    assert c["cost_ratio"]["0.1"] == pytest.approx((80 + 4) / (50 + 15))
    assert c["cost_ratio"]["1.0"] == pytest.approx(120 / 200)
    assert c["r_star"] == pytest.approx((80 - 50) / (150 - 40))
    assert c["ci95"] is None
    # At r = r* the two costs are equal.
    r = c["r_star"]
    assert 80 + r * 40 == pytest.approx(50 + r * 150)
    many = e4.contrast(rows * 15, "x")
    lo, hi = many["ci95"]["r_star"]
    assert lo == pytest.approx(many["r_star"]) and hi == pytest.approx(many["r_star"])


def test_r_star_absent_when_cached_tokens_do_not_drop():
    c = e4.contrast([row((100, 50), (110, 60))], "x")
    assert c["r_star"] is None


def trajectory(i: int, n_steps: int, entry: str) -> Trajectory:
    table = MessageTable()
    final = [
        table.add(Message.make("system", "You are an agent.")),
        table.add(Message.make("user", f"Task {i}: fix it.")),
    ]
    calls = []
    for k in range(n_steps):
        a = table.add(Message.make("assistant", f"run {k}", None, (("bash", f'{{"c":"{k}"}}'),)))
        calls.append(Call(k, list(final), a, None, 5000.0 + 40.0 * k))
        final.append(a)
        body = "\n".join(f"line {j} of output {k} in task {i}" for j in range(4))
        final.append(table.add(Message.make("tool", body, tool_call_id=f"c{k}")))
    return Trajectory(
        f"session-{i}",
        "mini_v2",
        "mini",
        None,
        "bench",
        f"task-{i}",
        "model",
        "append_only_by_design",
        table.msgs,
        calls,
        final,
        {"entry": entry},
    )


@pytest.fixture
def e4_input(tmp_path, monkeypatch):
    home = tmp_path / "data"
    home.mkdir()
    (home / "tok").symlink_to(cache_root() / "tok", target_is_directory=True)
    monkeypatch.setenv("CACHETRACE_HOME", str(home))
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path / "results")
    led = ledger.DatasetLedger("mini_v2")
    with PartWriter(part_path("mini_v2", "part")) as writer:
        n = i = 0
        while n < 31:
            i += 1
            t = trajectory(i, 3 + i % 5, "A" if n < 30 else "B")
            split = split_of(t)
            if split != "dev":
                continue
            writer.write(t, split)
            e = led.entry(t.flags["entry"])
            e.listed += 1
            e.kept += 1
            e.calls += len(t.calls)
            n += 1
    ledger.save(led)
    runner = CliRunner()
    v = runner.invoke(cli.app, ["verify-tokens", "--split", "dev", "--datasets", "mini_v2"])
    assert v.exit_code == 0, v.output
    c = runner.invoke(cli.app, CENSUS)
    assert c.exit_code == 0, c.output
    return tmp_path / "results" / "dev"


def test_counterfactual_end_to_end_resume_and_figure(e4_input, monkeypatch):
    runner = CliRunner()
    r = runner.invoke(cli.app, ARGS)
    assert r.exit_code == 0, (r.output, r.exception)
    assert "identity reproduces E1: ok" in r.output and "est_main_s" in r.output
    doc = json.loads((e4_input / "e4_counterfactual.json").read_text())
    assert doc["split"] == "dev" and doc["r_grid"] == [0.0, 0.1, 0.25, 0.5, 1.0]
    levels = sorted((c["level"], c["entry"], c["trajectories"]) for c in doc["cells"])
    assert levels == [("entry", "A", 30), ("entry", "B", 1), ("scaffold", "all entries", 31)]
    a = next(c for c in doc["cells"] if c["entry"] == "A")
    assert a["settings"]["reorder_tools"] == {
        "skipped": "tool definitions are not rendered for this dataset"
    }
    ident = a["settings"]["identity"]
    k1 = a["settings"]["elide_k1_b1"]
    # Elision lowers the total and raises the uncached tokens on append-only inputs.
    assert k1["prompt_tokens"] < ident["prompt_tokens"]
    assert k1["blocks"][0]["U"] > ident["blocks"][0]["U"]
    assert k1["vs_identity"]["ci95"] is not None and 0 < k1["vs_identity"]["r_star"]
    # Windows above every call length change nothing.
    w = a["settings"]["window_65536"]
    assert w["prompt_tokens"] == ident["prompt_tokens"] and w["vs_identity"]["r_star"] is None
    assert "session-" not in (e4_input / "e4_counterfactual.json").read_text()
    # Both grids are written as compact JSON (one line) so result files stay under 1 MB.
    for name in ("e4_counterfactual.json", "e1_census.json"):
        assert (e4_input / name).read_text().count("\n") == 1
    again = runner.invoke(cli.app, ARGS)
    assert again.exit_code == 0 and "cells computed: 0" in again.output
    assert json.loads((e4_input / "e4_counterfactual.json").read_text())["cells"] == doc["cells"]
    monkeypatch.setattr(sys, "argv", ["f4_counterfactual.py", "--split", "dev"])
    runpy.run_path(str(FIGURE), run_name="__main__")
    assert (e4_input / "fig" / "f4_counterfactual.pdf").stat().st_size > 0
    assert (e4_input / "fig" / "f4_counterfactual.png").stat().st_size > 0


def test_median_call_interval_reads_the_clock_of_the_source(e4_input):
    # Fixture calls finish every 40 s (no start times): the clock dynamic_system reads.
    assert e4.median_call_interval("mini_v2", "dev") == 40.0
    assert e4.SYNTHETIC_CLOCK == ("open_swe_traces",) and e4.CLOCK_FROM == ("mini_v2", "dev")


def test_dynamic_setting_without_call_times_uses_the_synthetic_gap():
    timed = trajectory(1, 5, "A")
    untimed = Trajectory(
        **{**timed.__dict__, "calls": [Call(c.idx, c.input, c.output) for c in timed.calls]}
    )
    setting = next(s for s in e4.settings(["dynamic"]) if s.get("where") == "start")
    renderer = e4.renderer_for("chatml_generic", {})
    with pytest.raises(ValueError, match="synthetic_gap_s"):
        e4.apply(setting, untimed, None, renderer)
    got = e4.apply(setting, untimed, None, renderer, synthetic_gap_s=40.0)
    want = e4.transforms.dynamic_system(untimed, "start", synthetic_gap_s=40.0)
    assert [c.input for c in got.calls] == [c.input for c in want.calls]
    assert got.msgs == want.msgs
    # Recorded times win over the synthetic gap.
    timed_got = e4.apply(setting, timed, None, renderer, synthetic_gap_s=40.0)
    assert timed_got.msgs == e4.transforms.dynamic_system(timed, "start").msgs


def test_identity_check_fails_on_a_changed_census(e4_input):
    path = e4_input / "e1_census.json"
    doc = json.loads(path.read_text())
    doc["cells"][0]["grid"]["best"]["0"][0]["U"] += 1
    path.write_text(json.dumps(doc))
    r = CliRunner().invoke(cli.app, ARGS)
    assert r.exit_code == 1 and "identity differs from E1" in r.output
