"""E6 tier rules: grid expansion against hand counts, fleet sizes, and the estimate by tier."""

import math
from collections import Counter

import pytest
from test_sim_fleet import session

from cachetrace.experiments import e6_fleet as e6
from cachetrace.sim.fleet import TimingModel

SEED = 20261214

# Hand count per cell of each dataset. A grid cell is one fleet simulated under one setting.
# Core: 5 concurrency levels x 3 seeds x B=64 = 15 fleets. Per fleet and publish setting:
# 5 finite capacities x 2 policies + the unbounded row = 11, so 22 per fleet and 330 in all.
# Plus the session-scope row at concurrency 16 (dated change 2026-12-19): 3 seeds x 2 = 6.
# Sensitivity, at concurrency 64, seed_base, both publish settings:
#   (a) B=64: 3 finite TTLs + 1 session-scope row = 4, x 2 = 8 (on a core fleet);
#   (b) B=16: 5 lru capacities + the unbounded row = 6, x 2 = 12 (one more fleet);
#   (c) synthetic timing only, gap scales 0.25 and 4: 2 more fleets x 12 = 24.
HAND = {
    "mini_v2": {"core": 336, "sensitivity": 20},
    "exgentic_v2": {"core": 336, "sensitivity": 20},
    "lmcache": {"core": 336, "sensitivity": 20},
    "open_swe_traces": {"core": 336, "sensitivity": 44},
}
HAND_FLEETS = {"mini_v2": 16, "exgentic_v2": 16, "lmcache": 16, "open_swe_traces": 18}
# Result rows hold every seed of a setting, so core has 5 x 22 = 110 rows plus 2 session rows
# at concurrency 16, and each sensitivity cell is its own row (one seed).
HAND_ROWS = {
    "mini_v2": {"core": 112, "sensitivity": 20},
    "exgentic_v2": {"core": 112, "sensitivity": 20},
    "lmcache": {"core": 112, "sensitivity": 20},
    "open_swe_traces": {"core": 112, "sensitivity": 44},
}


def test_config_fleet_sizes_and_budget():
    grid = e6.load_config()
    assert grid["max_sessions"] == 2000 and grid["max_sessions_synthetic"] == 1000
    assert e6.fleet_size(grid, "recorded") == 2000
    assert e6.fleet_size(grid, "synthetic") == 1000
    assert grid["budget_s"] == 14400 and grid["workers"] == 2
    assert [t["tier"] for t in grid["tiers"]] == ["core"] * 2 + ["sensitivity"] * 3
    assert grid["tiers"][1]["group"] == "session_core"


@pytest.mark.parametrize("ds", sorted(HAND))
def test_grid_cells_per_dataset_match_the_hand_count(ds):
    cells = e6.expand(e6.load_config(), e6.TIMING[ds])
    assert dict(Counter(c.tier for c in cells)) == HAND[ds]
    assert len({c.fleet for c in cells}) == HAND_FLEETS[ds]
    rows = {(c.concurrency, c.gap_scale, c.block_size, c.setting): c.tier for c in cells}
    assert dict(Counter(rows.values())) == HAND_ROWS[ds]
    assert len(set(cells)) == len(cells)


@pytest.mark.parametrize("timing", ["recorded", "synthetic"])
def test_core_cells_follow_the_rules(timing):
    core = [c for c in e6.expand(e6.load_config(), timing) if c.tier == "core"]
    assert {c.block_size for c in core} == {64}
    assert {c.concurrency for c in core} == {1, 4, 16, 64, 256}
    assert {c.seed for c in core} == {SEED, SEED + 1, SEED + 2}
    assert {c.gap_scale for c in core} == ({None} if timing == "recorded" else {1.0})
    assert {c.setting.publish for c in core} == {"done", "arrive"}
    assert {c.setting.policy for c in core} == {"lru", "clairvoyant"}
    assert all(c.setting.ttl_s is None for c in core)
    session = [c for c in core if c.setting.scope == "session"]
    # The session rows of P4: concurrency 16, unbounded, three seeds, both publish settings.
    assert {(c.concurrency, c.setting.capacity_x, c.setting.policy) for c in session} == {
        (16, math.inf, "lru")
    }
    assert len(session) == 6 and {c.group for c in session} == {"session_core"}
    caps = {c.setting.capacity_x for c in core}
    assert caps == {0.25, 0.5, 1.0, 2.0, 4.0, math.inf}


def test_sensitivity_cells_follow_the_rules():
    sens = [c for c in e6.expand(e6.load_config(), "synthetic") if c.tier == "sensitivity"]
    assert {c.concurrency for c in sens} == {64} and {c.seed for c in sens} == {SEED}
    by_group = {}
    for c in sens:
        by_group.setdefault(c.group, []).append(c)
    a, b, g = by_group["ttl_and_scope"], by_group["block_16"], by_group["gap_scale"]
    assert {c.block_size for c in a} == {64} and {c.gap_scale for c in a} == {1.0}
    assert {c.setting.ttl_s for c in a} == {30.0, 300.0, 3600.0, None}
    assert {c.setting.scope for c in a if c.setting.ttl_s is None} == {"session"}
    assert {c.block_size for c in b} == {16} and {c.setting.policy for c in b} == {"lru"}
    assert {c.gap_scale for c in g} == {0.25, 4.0} and {c.block_size for c in g} == {64}
    assert all(c.setting.scope == "global" and c.setting.ttl_s is None for c in b + g)
    # Recorded timing has no gap-scale group.
    recorded = e6.expand(e6.load_config(), "recorded")
    assert {c.group for c in recorded} == {"core", "session_core", "ttl_and_scope", "block_16"}


def test_seeds_four_and_five_are_never_run():
    for timing in ("recorded", "synthetic"):
        seeds = {c.seed - SEED for c in e6.expand(e6.load_config(), timing)}
        assert seeds == {0, 1, 2}


@pytest.mark.parametrize("timing", ["recorded", "synthetic"])
def test_every_fleet_has_its_unbounded_rows(timing):
    grid = e6.load_config()
    fleets = {}
    for c in e6.expand(grid, timing):
        fleets.setdefault(c.fleet, set()).add(c.setting)
    for settings in fleets.values():
        for pub in grid["publish"]:
            assert e6.Setting(math.inf, "lru", None, "global", pub) in settings


def test_a_fleet_without_its_unbounded_row_is_refused():
    grid = e6.load_config()
    # TTL rows on a B=16 fleet, which no rule gives an unbounded row.
    lone = {**grid["tiers"][1], "block_sizes": [16]}
    with pytest.raises(ValueError, match="unbounded"):
        e6.expand({**grid, "tiers": [grid["tiers"][0], lone]}, "recorded")


def test_command_line_axes_narrow_the_cells():
    grid = {
        **e6.load_config(),
        "concurrency": [16],
        "capacity_x": [0.5, 1, 2, math.inf],
        "block_sizes": [64],
    }
    cells = e6.expand(grid, "recorded")
    # 3 seeds x (3 capacities x 2 policies + unbounded + session) x 2 publish settings, all core.
    assert len(cells) == 3 * 8 * 2 and {c.tier for c in cells} == {"core"}
    one_seed = e6.expand({**e6.load_config(), "max_seeds": 1}, "recorded")
    assert Counter(c.tier for c in one_seed) == {"core": 112, "sensitivity": 20}
    with pytest.raises(ValueError, match="no grid cell"):
        e6.expand({**e6.load_config(), "concurrency": [2]}, "recorded")


def test_short_steady_state_note_marks_synthetic_concurrency_256_only():
    grid = e6.load_config()
    assert e6.row_note(grid, "synthetic", 256) == "short steady state"
    assert e6.row_note(grid, "synthetic", 64) is None
    assert e6.row_note(grid, "recorded", 256) is None


def test_check_settings_fill_in_only_the_missing_check_rows():
    grid = e6.load_config()
    ideal = e6.Setting(math.inf, "lru", None, "global", "arrive")
    session = e6.Setting(math.inf, "lru", None, "session", "arrive")
    assert e6.check_settings([ideal], grid) == [session]
    assert e6.check_settings([ideal, session], grid) == []
    done = e6.Setting(math.inf, "lru", None, "global", "done")
    assert e6.check_settings([done], grid) == [ideal, session]
    assert e6.check_settings([done], {**grid, "min_prefill": 1}) == []


def _calibration(grid, s_per_request, build=0.0, prepare=0.0):
    per = {}
    for b in grid["block_sizes"]:
        keys = set()
        for t in ("recorded", "synthetic"):
            keys |= {e6.setting_key(c.setting) for c in e6.expand(grid, t)}
        per[str(b)] = {
            "build_s_per_request": build,
            "prepare_s_per_request": dict.fromkeys(
                ["slots/global", "slots/session", "references/global"], prepare
            ),
            "settings": dict.fromkeys(keys, s_per_request),
        }
    return {"per_block_size": per}


def test_estimate_by_tier_by_hand():
    grid = e6.load_config()
    # One recorded cell: 100 main sessions of 10 calls, so 1,000 requests per fleet.
    est = e6.estimate(grid, {"mini_v2": [(100.0, 10.0)]}, _calibration(grid, 1e-3), 0.0)
    # One second per simulation, 2 workers: 330 core cells of the 2026-12-18 grid, the 6
    # session_core cells added 2026-12-19 (printed apart, not budgeted) and 20 sensitivity cells.
    # The main split runs no check-only simulations.
    assert est["by_tier"]["core"] == pytest.approx(330 / 2)
    assert est["added"] == {"session_core": pytest.approx(6 / 2)}
    assert est["by_tier"]["sensitivity"] == pytest.approx(20 / 2)
    assert est["by_tier"]["prepare"] == 0
    assert est["est_main_s"] == pytest.approx(350 / 2)
    assert est["est_main_s_with_added"] == pytest.approx(356 / 2)
    assert est["within_budget"] is True
    assert est["grid_cells"]["mini_v2"] == {"core": 336, "sensitivity": 20}


def test_estimate_charges_fleet_costs_once_per_fleet_and_its_scopes():
    grid = e6.load_config()
    calib = _calibration(grid, 0.0, build=1e-3, prepare=1e-3)
    est = e6.estimate(grid, {"open_swe_traces": [(1500.0, 2.0)]}, calib, 1e-3)
    # Fleets hold 1,000 of the 1,500 sessions (synthetic timing): 2,000 requests, so 2 s per
    # charge. Core fleets: build, global slots and the clairvoyant index (3 charges) on 15
    # fleets, plus session slots on the one at concurrency 64 (its sensitivity session rows).
    # The session slots of the three fleets at concurrency 16 serve only the session_core rows
    # and are charged to that group. Sensitivity-only fleets (B=16 and two gap scales, lru only):
    # build and global slots on 3 fleets.
    assert est["by_tier"]["core"] == pytest.approx((15 * 3 + 1) * 2.0 / 2)
    assert est["added"]["session_core"] == pytest.approx(3 * 2.0 / 2)
    assert est["by_tier"]["sensitivity"] == pytest.approx(3 * 2 * 2.0 / 2)
    # Preparation tokenizes every main session, not only the fleet: 3,000 calls.
    assert est["by_tier"]["prepare"] == pytest.approx(3.0 / 2)
    over = e6.estimate({**grid, "budget_s": 1}, {"open_swe_traces": [(1500.0, 2.0)]}, calib, 1e-3)
    assert over["within_budget"] is False


def test_check_only_runs_are_optional_and_preparation_is_timed():
    grid = e6.load_config()
    sessions = [
        session(f"s{i}", f"t{i}", [[1, 2, 3, 4], [1, 2, 3, 4, 5, i]], arrive=[0, 2], done=[1, 3])
        for i in range(4)
    ]
    ideal = e6.Setting(math.inf, "lru", None, "global", "arrive")
    clv = e6.Setting(1.0, "clairvoyant", None, "global", "arrive")
    for check_only, names in ((True, {"global", "session"}), (False, {"global"})):
        detail = {}
        _, totals, checks = e6.run_fleet(
            sessions,
            2,
            4,
            TimingModel("recorded"),
            1,
            grid,
            [ideal, clv],
            e6.Clock(),
            10,
            detail,
            check_only=check_only,
        )
        assert set(totals) == {ideal, clv} and set(checks) == names
        assert all(got == want for got, want in checks.values())
        scopes = {"slots/global", "references/global"} | (
            {"slots/session"} if check_only else set()
        )
        assert set(detail["prepare"]) == scopes
