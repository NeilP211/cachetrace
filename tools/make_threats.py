"""Threats list with measured magnitudes: ``paper/threats.md`` from ``paper/threats.in.md``.

    uv run python tools/make_threats.py

The template holds the text; every ``{name}`` or ``{name:format}`` in it is a number computed in
``numbers`` from committed result files, or a claim id of ``paper/claims.yaml``.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_claims as mc  # noqa: E402

GENERIC = "chatml_generic"


def _load(repo: Path, name: str) -> dict:
    return json.loads((repo / "results" / "main" / name).read_text())


def census_r(cell: dict, scope: str = "best") -> float:
    """Reuse fraction in percent at B = 1, m = 0."""
    u = next(g["U"] for g in cell["grid"][scope]["0"] if g["B"] == 1)
    return 100 * (1 - u / cell["prompt_tokens"])


def _census(repo: Path) -> dict:
    by: dict[tuple, dict] = {}
    for c in _load(repo, "e1_census.json")["cells"]:
        key = (c["dataset"], c["scaffold"], c["entry"])
        by.setdefault(key, {})[c["tokenizer"], c["renderer"]] = c
    q3 = {k: v["qwen3", GENERIC] for k, v in by.items()}
    o200k = {k: abs(census_r(q3[k]) - census_r(v["o200k", GENERIC])) for k, v in by.items()}
    native = [
        abs(census_r(q3[k]) - census_r(v["qwen38", "native_jinja"]))
        for k, v in by.items()
        if ("qwen38", "native_jinja") in v
    ]
    return {
        "census_cells": len(by),
        "tok_max_pp": max(o200k.values()),
        "tok_median_pp": statistics.median(o200k.values()),
        "native_cells": len(native),
        "native_max_pp": max(native),
        "prev_max_pp": max(census_r(c) - census_r(c, "prev") for c in q3.values()),
        "thread_max_pp": max(census_r(c) - census_r(c, "thread") for c in q3.values()),
    }


def _breaks(repo: Path) -> dict:
    doc = _load(repo, "e3_breaks.json")
    inj = {k: v for k, v in doc["injection"]["per_cause"].items() if v["injected"]}
    scaffold = {c["scaffold"]: c["summary"] for c in doc["cells"] if c["level"] == "scaffold"}
    short = scaffold["tool_calling_with_shortlisting"]
    return {
        "recall_min": min(v["recall"] for v in inj.values()),
        "causes_injected": len(inj),
        "unknown_max_d2": max(s["unknown_share"] for s in scaffold.values()),
        "tools_changed_claude_code": scaffold["claude_code"]["lost_share_by_cause"][
            "tools_changed"
        ],
        "short_break_lost": short["lost_tokens"],
        "short_start_lost": short["thread_start_lost"],
    }


def _provider(repo: Path) -> dict:
    doc = _load(repo, "e5_provider.json")
    entries = {k.split("_", 2)[-1]: e for k, e in doc["entries"].items()}
    bad = doc["flags"]["usage_unreliable"]
    ok = [e["anomaly_share"] for k, e in doc["entries"].items() if k not in bad]
    return {
        "provider_entries": len(entries),
        "unreliable": len(bad),
        "deepseek_anomalies": entries["deepseek-3-2-high"]["anomaly_share"],
        "anomaly_max_rest": max(ok),
        "null_reads": sum(e["cached_null_read_as_zero_calls"] for e in entries.values()),
        "ttl_max": max(e["lost_share"]["ttl"] for e in entries.values()),
        "retest_tasks": doc["retest"]["tasks"],
        "retest_same": doc["retest"]["tasks_with_identical_usage_sequence"],
    }


def _fleet(repo: Path) -> dict:
    cells = _load(repo, "e6_fleet.json")["cells"]
    sessions = [(c["timing"], c["dataset"], max(f["sessions"] for f in c["fleets"])) for c in cells]
    ttl = []
    for path in sorted((repo / "results" / "main" / "e6").glob("*_sensitivity.csv")):
        with open(path, newline="") as f:
            ttl += [
                float(r["R_rel_ideal"])
                for r in csv.DictReader(f)
                if r["group"] == "ttl_and_scope"
                and r["scope"] == "global"
                and r["ttl_s"] == "300.0"
                and not r["dataset"].startswith("open_swe")
            ]
    return {
        "fleet_cells": len(cells),
        "synthetic_cells": sum(t == "synthetic" for t, _, _ in sessions),
        "recorded_max_sessions": max(n for t, _, n in sessions if t == "recorded"),
        "d1_max_sessions": max(n for _, d, n in sessions if d == "mini_v2"),
        "ttl300_min": min(ttl),
        "ttl300_median": statistics.median(ttl),
    }


def _counterfactual(repo: Path) -> dict:
    cells = _load(repo, "e4_counterfactual.json")["cells"]
    pooled = [c for c in cells if c["level"] == "scaffold"]

    def cost(cell: dict, setting: str) -> float:
        def c_r(s: dict) -> float:
            u = next(b["U"] for b in s["blocks"] if b["B"] == 1)
            return u + 0.1 * (s["prompt_tokens"] - u)

        return c_r(cell["settings"][setting]) / c_r(cell["settings"]["identity"])

    small = [cost(c, "compact_32768_0.05") for c in pooled]
    large = [cost(c, "compact_32768_0.2") for c in pooled]
    return {
        "compact_small_lo": min(small),
        "compact_small_hi": max(small),
        "compact_large_lo": min(large),
        "compact_large_hi": max(large),
    }


def _engine(repo: Path) -> dict:
    doc = _load(repo, "e7_replay.json")
    rs1 = doc["sets"]["rs1"]
    per_cell = rs1["calls_per_cell"]
    return {
        "rs1_calls": rs1["calls"],
        "rs1_sessions": rs1["sessions"],
        "rs1_cells": len(per_cell),
        "rs1_empty_cells": sum(n == 0 for n in per_cell.values()),
        "rs1_elision_calls": rs1["elision_rule"]["calls"],
        "rs1_elision_breaks": rs1["elision_rule"]["breaks"],
        "timed_calls": doc["engines"]["mlx"]["timing"]["calls"],
        "heldout_mlx": doc["engines"]["mlx"]["timing"]["calls_heldout"],
        "heldout_slip": doc["engines"]["slipstream"]["timing"]["saving"]["calls"],
        "load_before": doc["load"]["max_before_timed"],
        "load_after": doc["load"]["max_after_timed"],
    }


def _control(repo: Path) -> dict:
    cells = _load(repo, "diag_h1b_control.json")["cells"]
    kimi = next(c for k, c in cells.items() if "kimi" in k)
    sonnet = next(c for k, c in cells.items() if "sonnet" in k)
    out = {}
    for name, c in (("kimi", kimi), ("sonnet", sonnet)):
        out[f"{name}_extra"] = c["sums"]["unpaired_recon_calls"]
        out[f"{name}_exit_notes"] = c["sums"]["exit_notes"]
        out[f"{name}_absent"] = c["sums"]["unpaired_exact_calls"]
        out[f"{name}_paired_U"] = c["paired_calls"]["U_ratio"]
        out[f"{name}_paired_cost"] = c["paired_calls"]["cost_ratio_r0.1"]
    return out


def _followups(repo: Path) -> dict:
    timing, h1 = _load(repo, "e7_followup_timing.json"), _load(repo, "followup_h1.json")
    sonnet = next(c for c in h1["cells"] if "sonnet" in c["entry"])
    out = {
        "fu_runs": len(timing["runs"]),
        "fu_runs_with_input": sum(
            r["history"][-1]["machine"]["input_during_run"] for r in timing["runs"]
        ),
        "fu_timed_calls": timing["sets"]["timing"]["calls"],
        "fu_load_before": timing["load"]["max_before_timed"],
        "fu_load_after": timing["load"]["max_after_timed"],
        "fu_coverage_min": min(v for c in h1["cells"] for v in c["coverage"].values()),
        "fu_sonnet_lost_prompt": sonnet["unpaired"]["exact_prompt"],
    }
    for e, x in timing["engines"].items():
        for c in ("on", "off"):
            out[f"{e}_spread_{c}"] = x["registered"]["spread_median"][f"cache_{c}"]
    return out


def _ledger(repo: Path) -> dict:
    doc = json.loads((repo / "results" / "ledger.json").read_text())
    kept = {d: sum(e["kept"] for e in v["entries"].values()) for d, v in doc.items()}
    exact = kept["exgentic_v2"] + kept["sweagent"] + kept["lmcache"]
    return {
        **{f"kept_{d}": n for d, n in kept.items()},
        "d2_share_exact": kept["exgentic_v2"] / exact,
        "d1_excluded": doc["mini_v2"]["excluded_by_size_rule"],
        "verified_calls": sum(
            r["calls_checked"] for r in _load(repo, "verify_tokens.json")["runs"].values()
        ),
        "verify_mismatches": sum(
            r["mismatches"] for r in _load(repo, "verify_tokens.json")["runs"].values()
        ),
        "deviations": len(mc.deviation_entries((repo / "docs" / "deviations.md").read_text())),
    }


def numbers(repo: Path) -> dict:
    out = mc.values_of(mc.resolve_claims(repo, mc.load_claims(repo)["claims"])[1])
    study = (_census, _breaks, _provider, _fleet, _counterfactual, _engine, _control, _ledger)
    for part in (*study, _followups):
        out.update(part(repo))
    return out


def render(repo: Path) -> str:
    return mc.fill((repo / "paper" / "threats.in.md").read_text(), numbers(repo))


def main() -> int:
    (mc.REPO / "paper" / "threats.md").write_text(render(mc.REPO))
    print("written: paper/threats.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
