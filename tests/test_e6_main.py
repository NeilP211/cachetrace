"""E6 on the main split: shards, CSV result files, the P4 summary and per-dataset calibration."""

import json
import math
import re
import runpy
import sys
from collections import Counter
from pathlib import Path

import pytest
from test_e6_fleet import FLEET, make_input
from test_e6_tiers import _calibration
from typer.testing import CliRunner

from cachetrace import cli
from cachetrace.config import cache_root
from cachetrace.experiments import e6_fleet as e6
from cachetrace.experiments.e1_census import Cell

MAIN = ["fleet", "--split", "main", "--dataset", "mini_v2", "--concurrency", "4,16,64"]
NARROW = ["--capacity-x", "1,2,inf", "--block", "64", "--ttl", "inf", "--seeds", "2"]


def _plain(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def test_estimate_uses_each_datasets_own_calibration():
    grid = e6.load_config()
    slow, fast = _calibration(grid, 1e-3), _calibration(grid, 1e-4)
    fast["dataset"] = "open_swe_traces"
    work = {"mini_v2": [(100.0, 10.0)], "open_swe_traces": [(100.0, 10.0)]}
    est = e6.estimate(grid, work, slow, 0.0, {"open_swe_traces": fast}, {"open_swe_traces": 1e-3})
    d = est["datasets"]
    assert d["mini_v2"]["core_s"] == pytest.approx(330.0)
    assert d["open_swe_traces"]["core_s"] == pytest.approx(33.0)
    assert d["open_swe_traces"]["calibrated_on"] == "open_swe_traces"
    # Preparation: every main call once at the dataset's own cost (D1 falls back to 0).
    assert d["open_swe_traces"]["prepare_s"] == pytest.approx(1.0)
    assert d["mini_v2"]["prepare_s"] == 0


def test_shard_owner_is_longest_first_and_deterministic():
    keys = {Cell("d", "s", e): w for e, w in (("a", 10.0), ("b", 7.0), ("c", 4.0), ("e", 4.0))}
    owner = e6.shard_owner(keys, 2)
    # 10 -> shard 0; 7 -> shard 1; 4 (c) -> shard 1 (7 < 10); 4 (e) -> shard 0 (10 < 11).
    assert [owner[Cell("d", "s", e)] for e in "abce"] == [0, 1, 1, 0]
    assert e6.shard_owner(dict(reversed(list(keys.items()))), 2) == owner
    assert set(e6.shard_owner(keys, 1).values()) == {0}


def test_cell_weights_cap_sessions_at_the_fleet_size():
    grid = {**e6.load_config(), "max_sessions": 3, "max_sessions_synthetic": 2}
    a, b = Cell("mini_v2", "mini", "A"), Cell("open_swe_traces", "x", "B")
    sizes = {a: Counter(b=5), b: Counter(b=4)}
    index = {("mini_v2", "mini", "A"): {"calls": 50, "trajectories": 5}}
    w = e6.cell_weights(sizes, index, grid)
    assert w[a] == 3 * 10.0
    assert w[b] == 2 * 1.0


def _cell(rows):
    return {"dataset": "mini_v2", "scaffold": "mini", "entry": "A", "rows": rows}


def _row(publish, scope, cap, policy, cached, rel, seeds=(1, 2), conc=16, b=64, tier="core"):
    return {
        "tier": tier,
        "group": "core",
        "note": None,
        "concurrency": conc,
        "gap_scale": None,
        "block_size": b,
        "capacity_x": cap,
        "policy": policy,
        "ttl_s": "none",
        "scope": scope,
        "publish": publish,
        "seed": list(seeds),
        "prompt_tokens": [1000, 1000],
        "w_tokens": [500.0, 500.0],
        "cached": list(cached),
        "evicted": [0, 0],
        "overflow_blocks": [0, 0],
        "expired": [0, 0],
        "capacity_blocks": [8, 8] if cap != "inf" else [None, None],
        "R": [c / 1000 for c in cached],
        "R_rel_ideal": list(rel),
    }


def test_p4_cell_by_hand():
    rows = [
        _row("arrive", "global", "inf", "lru", (800, 600), (1.0, 1.0)),
        _row("arrive", "session", "inf", "lru", (600, 300), (0.75, 0.5)),
        _row("arrive", "global", 1.0, "lru", (760, 540), (0.95, 0.9)),
        _row("arrive", "global", 2.0, "clairvoyant", (800, 600), (1.0, 1.0)),
        # Not the P4 cell: other concurrency.
        _row("arrive", "global", 1.0, "lru", (0, 0), (0.0, 0.0), conc=64),
    ]
    p = e6.p4_cell(_cell(rows))["arrive"]
    assert p["lru_W"] == [0.9, 0.95]
    assert p["clairvoyant_2W"] == [1.0, 1.0]
    # (800 - 600) / 800 = 0.25 and (600 - 300) / 600 = 0.5.
    assert p["cross_trajectory_share"] == [0.25, 0.5]
    assert p["seeds"] == [1, 2]
    s = e6.p4_summary([_cell(rows)])
    share = s["by_scaffold"]["mini_v2:mini"]["arrive.cross_trajectory_share"]
    assert share == {"median": 0.375, "min": 0.25, "max": 0.5, "cells": 1}
    assert s["share_ratio_max_over_min"]["arrive"]["max_over_min"] == 1.0


def test_tables_round_trip_and_split_by_concurrency(tmp_path):
    rows = [
        _row("arrive", "global", "inf", "lru", (800, 600), (1.0, 1.0)),
        _row("done", "global", 0.25, "clairvoyant", (100, 50), (0.125, None)),
        _row("done", "global", 0.25, "lru", (90, 40), (0.1, 0.1), conc=64, tier="sensitivity"),
    ]
    names = e6.write_tables([_cell(rows)], tmp_path)
    assert names == ["mini_v2_core.csv", "mini_v2_sensitivity.csv"]
    read = e6.read_tables(tmp_path)[0]["rows"]
    back = {(r["publish"], r["policy"], r["concurrency"]): r for r in read}
    for r in rows:
        got = back[(r["publish"], r["policy"], r["concurrency"])]
        for k, v in r.items():
            assert got[k] == v, k
    assert back[("done", "clairvoyant", 16)]["R_rel_ideal_range"] is None
    assert back[("arrive", "lru", 16)]["R_range"] == [0.6, 0.8]
    small = e6.write_tables([_cell(rows[:2] + [{**rows[0], "concurrency": 4}])], tmp_path, 700)
    assert small == ["mini_v2_core_c4.csv", "mini_v2_core_c16.csv"]
    assert not (tmp_path / "mini_v2_core.csv").exists()
    with pytest.raises(ValueError, match="over 10 bytes"):
        e6.write_tables([_cell(rows)], tmp_path, 10)


def _two_scaffolds_one_entry():
    """Two cells with the same dataset and entry name under different scaffolds (as in D2)."""
    rows = {
        "s1": [
            _row("arrive", "global", "inf", "lru", (800, 600), (1.0, 1.0)),
            _row("arrive", "session", "inf", "lru", (600, 300), (0.75, 0.5)),
            _row("arrive", "global", 1.0, "lru", (760, 540), (0.95, 0.9)),
        ],
        "s2": [
            _row("arrive", "global", "inf", "lru", (500, 500), (1.0, 1.0)),
            _row("arrive", "session", "inf", "lru", (450, 400), (0.9, 0.8)),
            _row("arrive", "global", 1.0, "lru", (150, 100), (0.3, 0.2)),
        ],
    }
    return [{**_cell(r), "scaffold": s} for s, r in rows.items()]


def test_p4_summary_keeps_scaffolds_with_the_same_entry_apart():
    s = e6.p4_summary(_two_scaffolds_one_entry())
    assert len(s["per_cell"]) == 2
    one, two = s["by_scaffold"]["mini_v2:s1"], s["by_scaffold"]["mini_v2:s2"]
    assert one["arrive.lru_W"] == {"median": 0.925, "min": 0.9, "max": 0.95, "cells": 1}
    assert two["arrive.lru_W"] == {"median": 0.25, "min": 0.2, "max": 0.3, "cells": 1}
    # s1: (800 - 600) / 800 = 0.25, (600 - 300) / 600 = 0.5; s2: 0.1 and 0.2.
    assert one["arrive.cross_trajectory_share"]["median"] == 0.375
    assert two["arrive.cross_trajectory_share"]["median"] == pytest.approx(0.15)
    assert s["share_ratio_max_over_min"]["arrive"]["max_over_min"] == pytest.approx(2.5)


def test_load_result_gives_each_scaffold_its_own_rows(tmp_path):
    cells = _two_scaffolds_one_entry()
    e6.write_tables(cells, tmp_path / "main" / "e6")
    doc = {"split": "main", "cells": [{k: v for k, v in c.items() if k != "rows"} for c in cells]}
    (tmp_path / "main" / "e6_fleet.json").write_text(json.dumps(doc))
    full = e6.load_result(tmp_path, "main")
    for want, got in zip(cells, full["cells"], strict=True):
        assert got["scaffold"] == want["scaffold"]
        lru_w = next(r for r in got["rows"] if r["capacity_x"] == 1.0)
        assert lru_w["cached"] == next(r for r in want["rows"] if r["capacity_x"] == 1.0)["cached"]


def test_main_shards_then_collect(tmp_path, monkeypatch):
    out = make_input(tmp_path, monkeypatch, "main")
    lines = []
    for k in (1, 2):
        r = CliRunner().invoke(cli.app, [*MAIN, *NARROW, "--shard", f"{k}/2"])
        assert r.exit_code == 0, (r.output, r.exception)
        text = _plain(r.output)
        lines.append(text)
        assert f"shard {k}/2: cells computed: 1" in text
        assert "calibration" not in text and "est_main_s" not in text
    assert not out.exists()
    # Shards cover every cell once: a full run computes nothing and collects both.
    r = CliRunner().invoke(cli.app, [*MAIN, *NARROW])
    assert r.exit_code == 0, (r.output, r.exception)
    text = _plain(r.output)
    assert "cells computed: 0" in text
    assert "longest match over all earlier requests: ok (12 fleets, tolerance 0)" in text
    # Session rows are core at concurrency 16 (2 seeds) and sensitivity at 64 (1 seed).
    assert "vs E1 best scope: ok (6 fleets, tolerance 0)" in text
    doc = json.loads(out.read_text())
    assert doc["split"] == "main" and doc["freeze"] == "0" * 40 and doc["seed"] == 20261214
    assert all("rows" not in c for c in doc["cells"]) and len(doc["cells"]) == 2
    assert doc["calibration"] is None and doc["estimate_main"] is None
    assert doc["rows_files"] == ["mini_v2_core.csv", "mini_v2_sensitivity.csv"]
    full = e6.load_result(cli.RESULTS_DIR, "main")
    cached = {}
    for p in (cache_root() / "work" / "e6_fleet" / "main").glob("*.json"):
        c = json.loads(p.read_text())
        if "rows" in c:
            cached[c["entry"]] = c
    for c in full["cells"]:
        want = {json.dumps(r, sort_keys=True) for r in cached[c["entry"]]["rows"]}
        got = {json.dumps(r, sort_keys=True) for r in c["rows"]}
        assert got == want
    p4 = doc["p4"]["per_cell"]
    assert set(p4) == {f"mini_v2:{c['scaffold']}:{c['entry']}" for c in doc["cells"]}
    assert {k.rsplit(":", 1)[1] for k in p4} == {"A", "B"}
    for entry in p4.values():
        assert set(entry) == {"arrive", "done"}
        assert entry["arrive"]["lru_W"] is not None
        assert 0 <= entry["arrive"]["cross_trajectory_share"][0] <= 1
    # A second full run writes the same files.
    before = {p.name: p.read_bytes() for p in (out.parent / "e6").glob("*.csv")}
    again = CliRunner().invoke(cli.app, [*MAIN, *NARROW])
    assert again.exit_code == 0 and "cells computed: 0" in again.output
    assert {p.name: p.read_bytes() for p in (out.parent / "e6").glob("*.csv")} == before
    # F6 and F7 read the main rows back from the CSV files.
    for name in ("f6_capacity", "f7_ttl"):
        script = Path(__file__).resolve().parents[1] / "figures" / f"{name}.py"
        monkeypatch.setattr(sys, "argv", [str(script), "--split", "main"])
        runpy.run_path(str(script), run_name="__main__")
        assert (out.parent / "fig" / f"{name}.pdf").read_bytes().startswith(b"%PDF")
        assert (out.parent / "fig" / f"{name}.png").read_bytes().startswith(b"\x89PNG")


def test_shard_option_is_checked(tmp_path, monkeypatch):
    make_input(tmp_path, monkeypatch, "dev")
    r = CliRunner().invoke(cli.app, [*FLEET, "--shard", "3/2"])
    assert r.exit_code == 2


def test_dev_run_calibrates_and_estimates_per_dataset(tmp_path, monkeypatch):
    make_input(tmp_path, monkeypatch, "dev")
    args = [*FLEET, "--concurrency", "16", "--capacity-x", "1,inf", "--block", "64", "--seeds", "1"]
    r = CliRunner().invoke(cli.app, args)
    assert r.exit_code == 0, (r.output, r.exception)
    text = _plain(r.output)
    assert "calibration B=64 (mini_v2):" in text
    assert "est_main worker-s mini_v2 (costs of mini_v2)" in text
    assert "est_main_s session_core (added 2026-12-19, not budgeted):" in text
    doc = json.loads((tmp_path / "results" / "dev" / "e6_fleet.json").read_text())
    est = doc["estimate_main"]
    added = est["added"]["session_core"]
    assert math.isclose(est["est_main_s_with_added"], est["est_main_s"] + added)
    assert set(doc["calibration_by_dataset"]) == {"mini_v2"}
