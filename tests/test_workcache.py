"""Work units of E2, E3 and E5: identity, reuse on rerun, the recorded-time estimate, and the
freeze hash in result files."""

import json

import pytest
from test_e2_gap import ARGS
from test_e2_gap import e2_input as e2_input  # noqa: F401 (fixture)
from test_e3_breaks import e3_input as e3_input  # noqa: F401 (fixture)
from typer.testing import CliRunner

from cachetrace import cli, ledger
from cachetrace.experiments import workcache
from cachetrace.store import PartWriter, part_path


def test_package_hash_leaves_out_the_engine_check(tmp_path):
    root = tmp_path / "pkg"
    (root / "engines").mkdir(parents=True)
    (root / "experiments").mkdir()
    (root / "a.py").write_text("x = 1\n")
    (root / "experiments" / "e1.py").write_text("y = 1\n")
    (root / "experiments" / "e7_replay.py").write_text("z = 1\n")
    (root / "engines" / "mlx.py").write_text("w = 1\n")
    before = workcache.package_sha256(root)
    (root / "engines" / "mlx.py").write_text("w = 2\n")
    (root / "experiments" / "e7_replay.py").write_text("z = 2\n")
    assert workcache.package_sha256(root) == before
    (root / "experiments" / "e1.py").write_text("y = 2\n")
    assert workcache.package_sha256(root) != before


def test_store_hash_follows_parts_and_ledger(tmp_path, cache_home):
    with pytest.raises(ValueError, match="not normalized"):
        workcache.store_sha256("sweagent")
    path = part_path("sweagent", "p")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"a")
    ledger.save(ledger.DatasetLedger("sweagent"))
    first = workcache.store_sha256("sweagent")
    path.write_bytes(b"b")
    assert workcache.store_sha256("sweagent") != first
    assert isinstance(PartWriter, type)


def test_load_or_compute_stores_once(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return {"cells": [(1, 2)], "elapsed_s": 3.0}

    path = workcache.unit_path("e2_gap", "dev", ["id"], root=tmp_path)
    unit, fresh = workcache.load_or_compute(path, compute)
    assert fresh and unit == {"cells": [[1, 2]], "elapsed_s": 3.0}  # read back as JSON
    again, fresh = workcache.load_or_compute(path, compute)
    assert not fresh and again == unit and len(calls) == 1
    assert workcache.unit_path("e2_gap", "dev", ["other"], root=tmp_path) != path


def test_estimate_from_recorded_unit_times_by_hand():
    units = [
        {"elapsed_s": 10.0, "calls_split": 100, "calls_all": 1000},
        {"elapsed_s": 2.0, "calls_split": 50, "calls_all": 150},
        {"elapsed_s": 5.0, "calls_split": 0, "calls_all": 0},
    ]
    assert workcache.est_main_s(units) == pytest.approx(10 * 9 + 2 * 2)
    assert workcache.est_main_s([]) is None


def test_gap_rerun_reads_the_work_cache_and_records_the_freeze(e2_input):  # noqa: F811
    first = CliRunner().invoke(cli.app, ARGS)
    assert first.exit_code == 0, first.output
    assert "cells computed: 1" in first.output
    doc1 = json.loads((e2_input / "e2_gap.json").read_text())
    assert doc1["freeze"] is None
    (e2_input.parent / "FREEZE").write_text("abc123\n")
    second = CliRunner().invoke(cli.app, ARGS)
    assert second.exit_code == 0, second.output
    assert "cells computed: 0" in second.output and "est_main_s" in second.output
    doc2 = json.loads((e2_input / "e2_gap.json").read_text())
    assert doc2["freeze"] == "abc123" and doc2["cells"] == doc1["cells"]
    assert doc2["seed"] == doc1["seed"] and doc2["dataset_revisions"]


def test_breaks_rerun_reads_the_work_cache(e3_input):  # noqa: F811
    args = ["breaks", "--split", "dev", "--datasets", "sweagent"]
    first = CliRunner().invoke(cli.app, args)
    assert first.exit_code == 0, first.output
    assert "cells computed: 2" in first.output  # sweagent and the injection run
    doc1 = json.loads((e3_input / "e3_breaks.json").read_text())
    second = CliRunner().invoke(cli.app, args)
    assert second.exit_code == 0, second.output
    assert "cells computed: 0" in second.output
    doc2 = json.loads((e3_input / "e3_breaks.json").read_text())
    assert doc2["cells"] == doc1["cells"] and doc2["injection"] == doc1["injection"]
    assert "seed" in doc2 and "freeze" in doc2


def test_verify_tokens_skips_a_current_run(e2_input):  # noqa: F811
    args = ["verify-tokens", "--split", "dev", "--datasets", "sweagent", "--skip-verified"]
    r = CliRunner().invoke(cli.app, args)
    assert r.exit_code == 0, r.output
    assert "recorded run is current" in r.output and "mismatches: 0" in r.output
    doc = json.loads((e2_input / "verify_tokens.json").read_text())
    run = next(iter(doc["runs"].values()))
    run["code_sha256"] = "stale"
    (e2_input / "verify_tokens.json").write_text(json.dumps(doc))
    r = CliRunner().invoke(cli.app, args)
    assert r.exit_code == 0 and "recorded run is current" not in r.output


def test_verify_tokens_records_split_freeze_revisions_and_seed(e2_input):  # noqa: F811
    doc = json.loads((e2_input / "verify_tokens.json").read_text())
    assert doc["split"] == "dev" and doc["freeze"] is None
    assert set(doc["dataset_revisions"]) == {"sweagent"}
    assert "seed" in doc and doc["seed"] is None  # no random draw in a token check
    (e2_input.parent / "FREEZE").write_text("abc123\n")
    args = ["verify-tokens", "--split", "dev", "--datasets", "sweagent", "--skip-verified"]
    r = CliRunner().invoke(cli.app, args)
    assert r.exit_code == 0, r.output
    doc = json.loads((e2_input / "verify_tokens.json").read_text())
    assert doc["freeze"] == "abc123" and len(doc["runs"]) == 1
