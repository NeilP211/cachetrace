"""The H1 follow-up: selection of unseen files, paired sums, the statistic, the outcome table."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from sweagent_docs import query_doc

from cachetrace import fetch
from cachetrace.experiments import e2_gap as e2
from cachetrace.schema import Call, Message, MessageTable, Trajectory
from cachetrace.store import iter_part

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("followup_h1", ROOT / "tools" / "followup_h1.py")
fh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fh)

KIMI, SONNET, LM = fh.ENTRIES


# ---------------------------------------------------------------- selection


def test_followup_ids_continue_the_registered_order_and_skip_large_files():
    sizes = {f"task-{i}": 10 for i in range(12)}
    order = sorted(sizes, key=fetch.sha1_hex)
    sizes[order[4]] = 99  # over the per-file cap: never eligible
    eligible = [i for i in order if i != order[4]]
    assert fh.followup_ids(sizes, registered=3, count=4, cap=50) == eligible[3:7]
    assert not set(fh.followup_ids(sizes, 3, 4, 50)) & set(eligible[:3])
    with pytest.raises(RuntimeError, match="eligible"):
        fh.followup_ids(sizes, registered=3, count=9, cap=50)


def listing(n: int = 12):
    def lister(bucket: str, prefix: str):
        return [fetch.ObjectInfo(f"{prefix}t-{i}.traj", 100 + i, f"etag{i}") for i in range(n)]

    return lister


def test_plan_names_only_files_outside_the_registered_selection(monkeypatch):
    monkeypatch.setattr(
        fh,
        "ENTRIES",
        {"e1": {"role": "control", "registered": 3, "followup": 2}, "e2": dict(fh.ENTRIES[LM])},
    )
    monkeypatch.setitem(fh.ENTRIES["e2"], "registered", 4)
    monkeypatch.setitem(fh.ENTRIES["e2"], "followup", 5)
    order = sorted((f"t-{i}" for i in range(12)), key=fetch.sha1_hex)
    registered = {"e1": order[:3], "e2": order[:4]}
    plan = fh.make_plan(listing(), registered)
    assert plan["selected_by_entry"] == {"e1": order[3:5], "e2": order[4:9]}
    assert plan["planned_bytes"] == sum(it["size"] for it in plan["items"])
    assert len(plan["items"]) == 7
    # A listing whose first files are not the registered ones is refused.
    with pytest.raises(RuntimeError, match="registered selection"):
        fh.make_plan(listing(), {"e1": order[1:4], "e2": order[:4]})
    monkeypatch.setattr(fh, "CAP_BYTES", 500)
    with pytest.raises(fetch.CapExceeded):
        fh.make_plan(listing(), registered)


# ---------------------------------------------------------------- paired sums


def test_call_sums_split_paired_and_unpaired_calls():
    # Exact calls 0, 1, 2 (call 1 is a retry with no partner); reconstructed calls 0, 1, 2, of
    # which the last is a closing note no model call produced.
    s = fh.call_sums(
        [10, 12, 20], [0, 10, 10], [10, 20, 30], [0, 10, 20], [0, None, 1], [False, False, True]
    )
    assert s["all"] == {
        "prompt_exact": 42,
        "cached_exact": 20,
        "prompt_recon": 60,
        "cached_recon": 30,
    }
    assert s["paired"] == {
        "prompt_exact": 30,
        "cached_exact": 10,
        "prompt_recon": 30,
        "cached_recon": 10,
    }
    assert s["unpaired"] == {
        "exact_calls": 1,
        "exact_prompt": 12,
        "exact_uncached": 2,
        "recon_calls": 1,
        "recon_prompt": 30,
        "recon_uncached": 10,
        "recon_closing_notes": 1,
    }
    assert (s["calls_exact"], s["calls_recon"], s["pairs"]) == (3, 3, 2)


def trajectory(i: int, steps: int, entry: str, *, elide: bool, note: bool) -> Trajectory:
    """system, task, then (assistant k, observation k). With ``elide`` the exact inputs replace
    every observation but the newest by a marker. With ``note`` the published history ends
    with a closing note that no model call produced."""
    table = MessageTable()
    head = [
        table.add(Message.make("system", "You are a software agent.")),
        table.add(Message.make("user", f"Task {i}: fix the failing test.")),
    ]
    marker = table.add(Message.make("user", "Old environment output: (3 lines omitted)"))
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
    if note:
        history.append(table.add(Message.make("assistant", "Exit due to cost limit")))
        history.append(table.add(Message.make("user", "diff --git a/x b/x")))
    return Trajectory(
        f"{entry}/task-{i}",
        fh.DATASET,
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
            "history_processors": ["last_n_observations"] if elide else ["cache_control"],
        },
    )


@pytest.fixture(scope="module")
def prompts():
    return fh.prompts()


def test_closing_note_is_unpaired_and_paired_ratios_are_exactly_one(prompts):
    t = trajectory(1, 5, KIMI, elide=False, note=True)
    row = fh.measure(t, prompts)
    assert (row["calls_exact"], row["calls_recon"], row["pairs"]) == (5, 6, 5)
    assert row["unpaired"]["recon_calls"] == row["unpaired"]["recon_closing_notes"] == 1
    assert row["unpaired"]["exact_calls"] == 0
    assert row["paired"]["prompt_exact"] == row["paired"]["prompt_recon"]
    assert row["paired"]["cached_exact"] == row["paired"]["cached_recon"]
    # The registered instrument counts the note as a call, so its arms differ.
    assert row["all"]["prompt_recon"] > row["all"]["prompt_exact"]
    extra = row["all"]["prompt_recon"] - row["all"]["prompt_exact"]
    assert extra == row["unpaired"]["recon_prompt"]


def test_all_calls_arm_is_the_registered_instrument(prompts):
    for t in (
        trajectory(2, 6, LM, elide=True, note=True),
        trajectory(3, 4, KIMI, elide=False, note=False),
    ):
        row = fh.measure(t, prompts)
        registered = e2.measure(t, prompts, prompts.store.tokenizer_id)
        assert row["all"] == {k: registered[k] for k in fh.SUMS}
        assert row["pairs"] == registered["matched"]
        assert row["unpaired"]["recon_calls"] == registered["extra_recon"]


def test_elision_shows_in_the_paired_arm(prompts):
    row = fh.measure(trajectory(4, 8, LM, elide=True, note=True), prompts)
    p = row["paired"]
    assert p["prompt_exact"] - p["cached_exact"] > p["prompt_recon"] - p["cached_recon"]
    assert p["prompt_exact"] < p["prompt_recon"]


# ---------------------------------------------------------------- statistic and outcome


def rows_for(entry: str, n: int, prompts, **kw) -> list[dict]:
    return [fh.measure(trajectory(i, 3 + i % 5, entry, **kw), prompts) for i in range(n)]


def test_ratios_equal_the_registered_summary_on_the_same_sums(prompts):
    rows = rows_for(LM, 32, prompts, elide=True, note=False)
    got = fh.ratios(rows, "all")
    filler = {c: 0 for c in e2.COMPONENTS} | {
        "final_kind": "published",
        "calls_exact": 0,
        "calls_recon": 0,
        "matched": 0,
        "break_calls": 0,
        "extra_recon": 0,
        "absent_other_thread": 0,
        "absent_no_turn": 0,
        "trailing_call": False,
        "tokens_sent": None,
    }
    want = e2.summarize([filler | r["all"] for r in rows])
    assert got["U_ratio"] == want["U_ratio"]
    assert got["cost_ratio"] == want["cost_ratio"]
    assert got["ci95"]["U_ratio"] == list(want["ci95"]["U_ratio"])
    assert got["ci95"]["cost_ratio"]["0.1"] == list(want["ci95"]["cost_ratio"]["0.1"])
    assert fh.ratios(rows[:29], "all")["ci95"] is None


def cell(role, u, cost, *, lo=None, hi=None, cost_ci=None, cover=1.0, n=40) -> dict:
    ci = None if lo is None else {"U_ratio": [lo, hi], "cost_ratio": {"0.1": list(cost_ci)}}
    return {
        "role": role,
        "trajectories": n,
        "paired": {"U_ratio": u, "cost_ratio": {"0.1": cost}, "ci95": ci},
        "coverage": {"exact": cover, "recon": cover},
    }


def outcome(h1a: dict, kimi=None, sonnet=None) -> dict:
    ok = cell("control", 1.0, 1.0)
    return fh.verdict({KIMI: kimi or ok, SONNET: sonnet or ok, LM: h1a})


def test_outcome_table():
    met = cell("h1a", 3.5, 1.05, lo=3.3, hi=3.7, cost_ci=(1.01, 1.09))
    assert outcome(met)["outcome"] == fh.OUTCOMES["met"]
    u_only = cell("h1a", 3.5, 0.96, lo=3.3, hi=3.7, cost_ci=(0.92, 1.002))
    v = outcome(u_only)
    assert v["outcome"] == fh.OUTCOMES["u_only"]
    assert v["controls_pass"] and v["h1a"]["U_clause"] and not v["h1a"]["cost_clause"]
    assert not v["h1a"]["cost_ci_below_1"]
    below = cell("h1a", 3.5, 0.94, lo=3.3, hi=3.7, cost_ci=(0.91, 0.97))
    assert outcome(below)["h1a"]["cost_ci_below_1"]
    # A point estimate above 1 whose interval includes 1 does not meet the cost clause.
    wide = cell("h1a", 3.5, 1.02, lo=3.3, hi=3.7, cost_ci=(0.99, 1.05))
    assert outcome(wide)["outcome"] == fh.OUTCOMES["u_only"]
    cost_only = cell("h1a", 1.5, 1.05, lo=1.3, hi=1.7, cost_ci=(1.01, 1.09))
    assert outcome(cost_only)["outcome"] == fh.OUTCOMES["cost_only"]
    neither = cell("h1a", 1.5, 0.97, lo=1.3, hi=1.7, cost_ci=(0.9, 1.01))
    assert outcome(neither)["outcome"] == fh.OUTCOMES["neither"]
    null = cell("h1a", 1.02, 1.0, lo=0.99, hi=1.09, cost_ci=(0.99, 1.01))
    assert outcome(null)["outcome"] == fh.OUTCOMES["null"]
    few = cell("h1a", 3.5, 1.05, n=12)
    assert outcome(few)["outcome"] == fh.OUTCOMES["not_scorable"]


def test_a_failed_control_or_thin_coverage_blocks_the_claim():
    met = cell("h1a", 3.5, 1.05, lo=3.3, hi=3.7, cost_ci=(1.01, 1.09))
    for bad in (cell("control", 1.0, 0.9897), cell("control", 1.0101, 1.0)):
        v = outcome(met, kimi=bad)
        assert v["outcome"] == fh.OUTCOMES["control_failed"] and not v["controls_pass"]
        assert v["h1a"]["U_clause"]  # still reported
    assert (
        outcome(met, sonnet=cell("control", 1.0, 1.0, cover=0.94))["outcome"]
        == (fh.OUTCOMES["control_failed"])
    )
    thin = cell("h1a", 3.5, 1.05, lo=3.3, hi=3.7, cost_ci=(1.01, 1.09), cover=0.9499)
    assert outcome(thin)["outcome"] == fh.OUTCOMES["control_failed"]
    edge = cell("control", 1.0099, 0.9901, cover=0.95)
    assert outcome(met, kimi=edge)["outcome"] == fh.OUTCOMES["met"]


def test_summarize_cell_reports_coverage_and_unpaired_calls(prompts):
    rows = rows_for(KIMI, 6, prompts, elide=False, note=True)
    c = fh.summarize(rows)
    assert c["trajectories"] == 6
    assert c["paired"]["U_ratio"] == 1.0 and c["paired"]["cost_ratio"]["0.1"] == 1.0
    assert c["all_calls"]["U_ratio"] < 1.0
    assert c["unpaired"]["recon_calls"] == c["unpaired"]["recon_closing_notes"] == 6
    assert c["coverage"]["exact"] == 1.0
    assert c["coverage"]["recon"] == pytest.approx(
        c["paired"]["prompt_recon"] / c["all_calls"]["prompt_recon"]
    )
    assert c["coverage"]["recon"] < 1.0


# ---------------------------------------------------------------- fetch without raw files


def test_fetch_keeps_normalized_trajectories_and_no_raw_file(tmp_path, monkeypatch):
    monkeypatch.setenv("CACHETRACE_HOME", str(tmp_path))
    body = json.dumps(query_doc()).encode()
    md5 = hashlib.md5(body).hexdigest()
    plan = {
        "selected_by_entry": {KIMI: ["a__b-1", "a__b-2"]},
        "items": [
            {"entry": KIMI, "iid": i, "url": f"https://x/{i}.traj", "size": len(body), "etag": md5}
            for i in ("a__b-1", "a__b-2")
        ],
    }
    record = fh.fetch_entry(plan, KIMI, get=lambda url, max_bytes=None: body)
    assert record["kept"] == 2 and record["dropped"] == {}
    assert record["main"] + record["dev"] == 2
    assert all(f["sha256"] == hashlib.sha256(body).hexdigest() for f in record["files"])
    stored = list(iter_part(fh.part(KIMI)))
    assert [t.traj_id for _, t in stored] == [f"{KIMI}/a__b-1", f"{KIMI}/a__b-2"]
    assert not list(tmp_path.rglob("*.traj"))
    with pytest.raises(RuntimeError, match="differs from the listing"):
        fh.fetch_entry(plan, KIMI, get=lambda url, max_bytes=None: body + b" ")


def test_numbers_are_json_safe():
    assert (
        fh.ratios([{"all": dict(zip(fh.SUMS, (10, 10, 10, 10), strict=True))}], "all")["U_ratio"]
        is None
    )
    assert np.isfinite(fh.TOLERANCE)


# ---------------------------------------------------------------- the committed result


def committed(name: str) -> dict:
    return json.loads((ROOT / "results/main" / name).read_text(encoding="utf-8"))


def test_the_committed_follow_up_is_labelled_and_its_outcome_follows_from_its_cells():
    doc = committed("followup_h1.json")
    assert doc["followup"] is True and doc["split"] == "main"
    assert doc["freeze"] == committed("e2_gap.json")["freeze"]
    assert [c["entry"] for c in doc["cells"]] == list(fh.ENTRIES)  # controls first
    v = fh.verdict({c["entry"]: c for c in doc["cells"]})
    assert {k: doc[k] for k in v} == v
    assert doc["outcome"] in fh.OUTCOMES.values()
    for c in doc["cells"]:
        want = fh.ENTRIES[c["entry"]]
        data = doc["data"]["entries"][c["entry"]]
        assert c["role"] == want["role"] and data["listed"] == want["followup"]
        assert c["trajectories"] == data["main"] == data["kept"] - data["dev"]
        for arm, n in (("exact", "calls_exact"), ("recon", "calls_recon")):
            assert c["pairs"] + c["unpaired"][f"{arm}_calls"] == c[n]
            lone = c["unpaired"][f"{arm}_prompt"]
            assert c["paired"][f"prompt_{arm}"] + lone == c["all_calls"][f"prompt_{arm}"]
    assert doc["data"]["registered_selection_checked"] is True
    assert doc["lines"] == {
        "control_tolerance": e2.CONTROL_TOLERANCE,
        "coverage_min": 0.95,
        "U_min": 2.0,
        "U_null_upper": 1.10,
        "r": e2.CONTROL_R,
    }


def test_the_report_states_the_numbers_of_the_committed_follow_up():
    doc = committed("followup_h1.json")
    report = (ROOT / "docs/experiments.md").read_text(encoding="utf-8")
    lines = report.splitlines()
    assert [r for r in fh.report_rows(doc, committed("e2_gap.json")) if r not in lines] == []
    assert doc["outcome"].replace(" ", "") in report.replace("\n", "").replace(" ", "")


def test_the_registered_h1_verdict_is_unchanged():
    text = (ROOT / "paper/claims.yaml").read_text(encoding="utf-8")
    verdicts = text.split("\nheadline:")[0]
    assert "- hypothesis: H1\n  role: primary\n  status: 'not claimed: control failed'" in verdicts
    assert "follow" not in verdicts.split("- hypothesis: H2")[0].lower()


def test_the_follow_up_claims_carry_the_outcome_of_the_result_file():
    import yaml

    doc = committed("followup_h1.json")
    claims = yaml.safe_load((ROOT / "paper/claims.yaml").read_text(encoding="utf-8"))["claims"]
    own = [c for c in claims if c["evidence"] == "results/main/followup_h1.json"]
    assert own and all(c["id"].startswith("H1.followup.") for c in own)
    assert all(c["text"].startswith("Follow-up, ") and c["hypothesis"] == "H1" for c in own)
    assert not any("preregistered" in c for c in own)
    notes = {c["id"]: " ".join(c["note"].split()) for c in own if c.get("note")}
    for key in ("H1.followup.lm_32b.U_ratio", "H1.followup.lm_32b.cost_ratio_r0.1"):
        assert f"follow-up outcome: {doc['outcome']}" in notes[key]
