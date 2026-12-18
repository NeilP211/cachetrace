"""Exercise E1 and F1 with local handwritten data and the pinned tokenizer."""

import json
import re
import runpy
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cachetrace import cli, ledger
from cachetrace.config import cache_root
from cachetrace.experiments import e1_census
from cachetrace.schema import Call, Message, Trajectory, split_of
from cachetrace.store import PartWriter, part_path

FIGURE = Path(__file__).resolve().parents[1] / "figures" / "f1_census.py"
ARGS = ["census", "--split", "dev", "--datasets", "mini_v2", "--tokenizers", "qwen3"]


@pytest.mark.parametrize("split", ["main", "all"])
def test_census_guards_before_data_access(tmp_path, monkeypatch, split):
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path / "results")
    r = CliRunner().invoke(cli.app, ["census", "--split", split])
    assert r.exit_code == 2 and "results/FREEZE" in r.output


@pytest.fixture
def census_input(tmp_path, monkeypatch):
    home = tmp_path / "data"
    home.mkdir()
    (home / "tok").symlink_to(cache_root() / "tok", target_is_directory=True)
    monkeypatch.setenv("CACHETRACE_HOME", str(home))
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path / "results")
    ds = "mini_v2"
    led = ledger.DatasetLedger(ds)
    with PartWriter(part_path(ds, "part")) as writer:
        n = 0
        i = 0
        while n < 31:
            i += 1
            entry = "A" if n < 30 else "B"
            t = Trajectory(
                f"session-{i}",
                ds,
                "mini",
                None,
                "bench",
                f"task-{i}",
                "same-model",
                "append_only_by_design",
                [Message.make("user", "hello")],
                [Call(0, [0])],
                flags={"entry": entry},
            )
            if split_of(t) != "dev":
                continue
            if n % 2:
                t.calls.append(Call(1, [0]))
            writer.write(t, "dev")
            e = led.entry(entry)
            e.listed += 1
            e.kept += 1
            e.calls += len(t.calls)
            n += 1
        t.task_id = "other"
        while split_of(t) != "main":
            t.task_id += "x"
        t.traj_id = "held-out"
        writer.write(t, "main")
        e.listed += 1
        e.kept += 1
        e.calls += len(t.calls)
    ledger.save(led)
    verify = CliRunner().invoke(cli.app, ["verify-tokens", "--split", "dev", "--datasets", ds])
    assert verify.exit_code == 0, (verify.output, verify.exception)
    assert "calls checked: 46" in verify.output and "mismatches: 0" in verify.output
    return tmp_path / "results" / "dev" / "e1_census.json"


def test_census_grid_split_reference_and_resume(census_input):
    runner = CliRunner()
    r = runner.invoke(cli.app, ARGS)
    assert r.exit_code == 0, (r.output, r.exception)
    assert "monotone in B: ok" in r.output and "reference agreement: ok" in r.output
    assert "est_main_s" in r.output
    doc = json.loads(census_input.read_text())
    assert doc["split"] == "dev" and doc["reference_trajectories"] == 20
    assert doc["block_sizes"] == [1, 16, 64, 128, 256]
    assert doc["n_boot"] == 2000 and doc["seed"] == 20261214
    a, b = sorted(doc["cells"], key=lambda cell: cell["entry"])
    assert not a["whole_call"] and not b["whole_call"]
    assert (a["entry"], a["trajectories"], a["calls"]) == ("A", 30, 45)
    assert (b["entry"], b["trajectories"], b["calls"]) == ("B", 1, 1)
    assert set(a["grid"]) == {"prev", "thread", "best"}
    for scope in a["grid"].values():
        assert set(scope) == {"0", "1024", "4096"}
        for series in scope.values():
            assert len(series) == 5
            assert all(row["R_ci95"] and row["U_ci95"] for row in series)
            for row in series:
                assert row["R"] == pytest.approx(1 - row["U"] / a["prompt_tokens"])
    assert a["grid"]["best"]["0"][0]["R"] == 1 / 3
    assert a["grid"]["thread"]["0"][0]["R"] == 0  # only one message in common
    assert a["grid"]["best"]["1024"][0]["R"] == 0
    assert b["grid"]["best"]["0"][0]["R_ci95"] is None
    assert "session-" not in census_input.read_text()
    again = runner.invoke(cli.app, ARGS)
    assert again.exit_code == 0 and "cells computed: 0" in again.output
    assert json.loads(census_input.read_text())["cells"] == doc["cells"]


@pytest.mark.parametrize("missing", ["file", "run"])
def test_missing_verification_blocks_qwen3_resume_only(census_input, missing):
    runner = CliRunner()
    assert runner.invoke(cli.app, ARGS).exit_code == 0
    path = census_input.with_name("verify_tokens.json")
    if missing == "file":
        path.unlink()
    else:
        doc = json.loads(path.read_text())
        doc["runs"]["qwen3/exgentic_v2"] = doc["runs"].pop("qwen3/mini_v2")
        path.write_text(json.dumps(doc))
    r = runner.invoke(cli.app, ARGS)
    assert r.exit_code == 1 and "verify-tokens" in r.output
    assert runner.invoke(cli.app, [*ARGS[:-1], "o200k"]).exit_code == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dataset", "exgentic_v2"),
        ("split", "main"),
        ("tokenizer", "o200k"),
        ("tokenizer_sha256", "wrong"),
        ("renderer", "other"),
        ("include_tools", True),
        ("keep_reasoning", False),
        ("trajectories", 30),
        ("calls_checked", 45),
        ("inputs_sha256", "stale"),
        ("mismatches", None),
        ("mismatches", False),
    ],
)
def test_census_requires_matching_verification(census_input, field, value):
    path = census_input.with_name("verify_tokens.json")
    doc = json.loads(path.read_text())
    run = doc["runs"]["qwen3/mini_v2"]
    if value is None:
        del run[field]
    else:
        run[field] = value
    path.write_text(json.dumps(doc))
    r = CliRunner().invoke(cli.app, ARGS)
    assert r.exit_code == 1 and "verify-tokens" in r.output
    assert not census_input.exists()


def test_verified_mismatch_uses_whole_calls(census_input):
    path = census_input.with_name("verify_tokens.json")
    doc = json.loads(path.read_text())
    doc["runs"]["qwen3/mini_v2"].update(mismatches=1, fallback="whole-call")
    path.write_text(json.dumps(doc))
    r = CliRunner().invoke(cli.app, ARGS)
    assert r.exit_code == 0, (r.output, r.exception)
    assert "whole-call" in r.output
    assert all(c["whole_call"] for c in json.loads(census_input.read_text())["cells"])


@pytest.mark.parametrize("change", ["drop_call", "replace_message"])
def test_census_rejects_changed_inputs_before_caching(census_input, monkeypatch, change):
    original = e1_census.iter_dataset
    passes = 0

    def changing_store(dataset, split):
        nonlocal passes
        passes += 1
        for i, t in enumerate(original(dataset, split)):
            if passes == 2 and i == 1:
                if change == "drop_call":
                    t.calls.pop()
                else:
                    t.msgs[0] = Message.make("user", "changed")
            yield t

    monkeypatch.setattr(e1_census, "iter_dataset", changing_store)
    runner = CliRunner()
    r = runner.invoke(cli.app, ARGS)
    assert r.exit_code == 1 and "normalized store changed" in r.output
    assert not census_input.exists()
    assert not list((cache_root() / "work").rglob("*.json"))
    retry = runner.invoke(cli.app, ARGS)
    assert retry.exit_code == 0 and "cells computed: 2" in retry.output


def test_self_check_rejects_even_one_token_difference(census_input, monkeypatch):
    from cachetrace import reuse_reference

    monkeypatch.setattr(reuse_reference, "cached_tokens", lambda *args: 1)
    r = CliRunner().invoke(cli.app, ARGS)
    assert r.exit_code != 0
    assert "reference" in (r.output + str(r.exception)).lower()
    assert not census_input.exists()


SIM_ARGS = [*ARGS, "--check-sim", "reference"]


def test_check_sim_reports_zero_differences_without_writing_the_census(census_input):
    r = CliRunner().invoke(cli.app, [*SIM_ARGS, "--limit", "5"])
    assert r.exit_code == 0, (r.output, r.exception)
    assert "mini_v2 qwen3: trajectories 5 calls 7 " in r.output
    assert "sim vs census: 0 differences" in r.output
    assert not census_input.exists()


def test_check_sim_without_limit_covers_the_whole_split(census_input):
    r = CliRunner().invoke(cli.app, SIM_ARGS)
    assert r.exit_code == 0, (r.output, r.exception)
    assert "mini_v2 qwen3: trajectories 31 calls 46 " in r.output
    assert "sim vs census: 0 differences" in r.output


def test_check_sim_fails_on_any_difference(census_input, monkeypatch):
    from cachetrace.sim import census_check
    from cachetrace.sim.profile import Outcome

    real = census_check.simulate_trajectory

    def shifted(traj, prompts):
        out = real(traj, prompts)
        if len(out) > 1:
            o = out[1]
            out[1] = Outcome(o.session, o.idx, o.cached_tokens - 1, o.prefill_tokens + 1)
        return out

    monkeypatch.setattr(census_check, "simulate_trajectory", shifted)
    r = CliRunner().invoke(cli.app, [*SIM_ARGS, "--limit", "5"])
    assert r.exit_code == 1
    assert "sim vs census: 2 differences" in r.output
    assert not census_input.exists()


def test_limit_needs_check_sim(census_input):
    r = CliRunner().invoke(cli.app, [*ARGS, "--limit", "5"])
    # CI forces colored help output, which wraps option names in escape codes.
    plain = re.sub(r"\x1b\[[0-9;]*m", "", r.output)
    assert r.exit_code == 2 and "--limit applies only with --check-sim" in plain
    assert not census_input.exists()


def test_check_sim_rejects_unknown_simulators(census_input):
    r = CliRunner().invoke(cli.app, [*ARGS, "--check-sim", "fast"])
    assert r.exit_code == 2 and "reference" in r.output


def test_check_sim_on_main_is_refused_before_data_access(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path / "results")
    r = CliRunner().invoke(cli.app, ["census", "--split", "main", "--check-sim", "reference"])
    assert r.exit_code == 2 and "results/FREEZE" in r.output


def test_monotonicity_failure_is_fatal():
    from cachetrace.experiments.e1_census import check_monotone

    with pytest.raises(ValueError, match="monotone"):
        check_monotone([20, 16, 64, 0, 0])


def test_figure_writes_both_formats_from_local_census(census_input, monkeypatch):
    r = CliRunner().invoke(cli.app, ARGS)
    assert r.exit_code == 0, (r.output, r.exception)
    monkeypatch.setattr(sys, "argv", [str(FIGURE), "--split", "dev"])
    runpy.run_path(str(FIGURE), run_name="__main__")
    out = census_input.parent / "fig"
    assert (out / "f1_census.pdf").read_bytes().startswith(b"%PDF")
    assert (out / "f1_census.png").read_bytes().startswith(b"\x89PNG")


def test_figure_shared_scale_includes_lower_confidence_limits():
    figure = runpy.run_path(str(FIGURE))
    cells = []
    for tokenizer, low in [("qwen3", 0.83), ("o200k", 0.67)]:
        row = {"B": 1, "R": 0.92, "R_ci95": [low, 0.96]}
        cells.append(
            {
                "dataset": "mini_v2",
                "scaffold": "mini",
                "entry": "A",
                "tokenizer": tokenizer,
                "trajectories": 50,
                "grid": {"best": {"0": [row]}},
            }
        )
    fig = figure["plot"]({"cells": cells, "min_trajectories_for_ci": 30, "split": "dev"})
    left, right = fig.axes
    assert left.get_xlim() == right.get_xlim()
    assert 50 < left.get_xlim()[0] < 67
    assert left.get_xlim()[1] >= 100
    figure["plt"].close(fig)


def test_full_previous_prefix_share_is_counted_and_printed(census_input):
    r = CliRunner().invoke(cli.app, ARGS)
    assert r.exit_code == 0, (r.output, r.exception)
    a = next(c for c in json.loads(census_input.read_text())["cells"] if c["entry"] == "A")
    # Every second trajectory resends the same input, so its second call extends the first.
    assert a["prev_full_prefix"] == {"calls_after_first": 15, "lcp_prev_eq_n_prev": 15, "share": 1}
    assert "A qwen3: share of calls with lcp_prev == n_prev 1.0000 (15/15)" in r.output
    assert "B qwen3: share of calls with lcp_prev == n_prev n/a (0/0)" in r.output
    assert all(
        c["source_sha256"] == json.loads(census_input.read_text())["source_sha256"]
        for c in json.loads(census_input.read_text())["cells"]
    )


def test_census_merges_cells_of_other_datasets(census_input):
    foreign = {"dataset": "exgentic_v2", "tokenizer": "o200k", "scaffold": "s", "entry": "e"}
    stale = {"dataset": "mini_v2", "tokenizer": "qwen3", "scaffold": "mini", "entry": "A"}
    census_input.parent.mkdir(parents=True, exist_ok=True)
    census_input.write_text(
        json.dumps(
            {
                "split": "dev",
                "source_sha256": "old",
                "dataset_revisions": {"exgentic_v2": "r"},
                "cells": [foreign, stale],
            }
        )
    )
    r = CliRunner().invoke(cli.app, ARGS)
    assert r.exit_code == 0, (r.output, r.exception)
    doc = json.loads(census_input.read_text())
    assert {"source_sha256": "old", **foreign} in doc["cells"]
    assert stale not in doc["cells"] and len(doc["cells"]) == 3
    assert set(doc["dataset_revisions"]) == {"exgentic_v2", "mini_v2"}
    assert e1_census.merge({"split": "main", "cells": [foreign]}, doc) == doc


NATIVE = ["--datasets", "open_swe_traces", "--tokenizers", "qwen38"]


@pytest.fixture
def native_input(tmp_path, monkeypatch):
    """Reconstructed D4-style trajectories (tools, system, task, two assistant turns)."""
    home = tmp_path / "data"
    home.mkdir()
    (home / "tok").symlink_to(cache_root() / "tok", target_is_directory=True)
    monkeypatch.setenv("CACHETRACE_HOME", str(home))
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path / "results")
    ds = "open_swe_traces"
    led = ledger.DatasetLedger(ds)
    tools = '[{"type":"function","function":{"name":"bash"}}]'
    with PartWriter(part_path(ds, "part")) as writer:
        n = i = 0
        while n < 21:
            i += 1
            msgs = [
                Message.make("tools", tools),
                Message.make("system", "You fix bugs."),
                Message.make("user", f"Task {i}"),
                Message.make("assistant", "", "look", (("bash", '{"command": "ls"}'),)),
                Message.make("tool", "a.py"),
                Message.make("assistant", "Done.", "finish"),
            ]
            t = Trajectory(
                f"traj-{i}",
                ds,
                "sweagent",
                None,
                "scale-swe",
                f"task-{i}",
                "qwen38_27b",
                "reconstructed",
                msgs,
                [Call(0, [0, 1, 2], output=3), Call(1, [0, 1, 2, 3, 4], output=5)],
                final_transcript=[0, 1, 2, 3, 4, 5],
                flags={"entry": "sweagent/qwen38_27b"},
            )
            if split_of(t) != "dev":
                continue
            writer.write(t, "dev")
            e = led.entry("sweagent/qwen38_27b")
            e.listed += 1
            e.kept += 1
            e.calls += 2
            n += 1
    ledger.save(led)
    return tmp_path / "results" / "dev"


def test_native_renderer_census_needs_its_own_verification(native_input):
    runner = CliRunner()
    r = runner.invoke(cli.app, ["census", "--split", "dev", *NATIVE, "--renderer", "native_jinja"])
    assert r.exit_code == 1 and "RENDERER=native_jinja" in r.output
    v = runner.invoke(
        cli.app,
        ["verify-tokens", "--split", "dev", "--datasets", "open_swe_traces"]
        + ["--tokenizer", "qwen38", "--renderer", "native_jinja"],
    )
    assert v.exit_code == 0, (v.output, v.exception)
    assert "calls checked: 42" in v.output and "mismatches: 0" in v.output
    runs = json.loads((native_input / "verify_tokens.json").read_text())["runs"]
    assert set(runs) == {"qwen38/open_swe_traces/native_jinja"}
    assert runs["qwen38/open_swe_traces/native_jinja"]["template_sha256"].startswith("af16f6")
    # The chatml_generic census with the same tokenizer is not covered by that run.
    r = runner.invoke(cli.app, ["census", "--split", "dev", *NATIVE])
    assert r.exit_code == 1 and "verify-tokens" in r.output
    r = runner.invoke(cli.app, ["census", "--split", "dev", *NATIVE, "--renderer", "native_jinja"])
    assert r.exit_code == 0, (r.output, r.exception)
    assert "reference agreement: ok" in r.output
    doc = json.loads((native_input / "e1_census.json").read_text())
    (cell,) = doc["cells"]
    assert cell["renderer"] == "native_jinja" and cell["tokenizer"] == "qwen38"
    assert cell["template_kwargs"] == {} and cell["trajectories"] == 21
    # Call 2 starts with every token of call 1, generation prompt included: the template's
    # "<|im_start|>assistant\n<think>\n" is also how the next prompt opens that turn.
    assert cell["prev_full_prefix"]["share"] == 1.0
    assert 0 < cell["grid"]["best"]["0"][0]["R"] < 1


def test_native_renderer_is_refused_for_other_datasets(census_input):
    r = CliRunner().invoke(cli.app, [*ARGS, "--renderer", "native_jinja"])
    assert r.exit_code == 1 and "native_template" in r.output


def test_merge_keeps_cells_of_other_renderers():
    native = {"dataset": "d", "tokenizer": "t", "renderer": "native_jinja", "scaffold": "s"}
    old = {"split": "dev", "source_sha256": "old", "cells": [native | {"entry": "e"}]}
    new = {
        "split": "dev",
        "dataset_revisions": {},
        "cells": [
            {"dataset": "d", "tokenizer": "t", "renderer": "chatml_generic"}
            | {"scaffold": "s", "entry": "e"}
        ],
    }
    merged = e1_census.merge(old, new)
    assert len(merged["cells"]) == 2
    assert e1_census.verification_key("t", "d") == "t/d"
    assert e1_census.verification_key("t", "d", "native_jinja") == "t/d/native_jinja"
