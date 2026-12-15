"""Provider delivery analysis (oracle 8): synthetic usage sequences with a known cause."""

import json

import numpy as np
import pytest

from cachetrace import provider as pv
from cachetrace.experiments import e5_provider as e5
from cachetrace.schema import Call, Message, Trajectory, Usage
from cachetrace.stats import cluster_bootstrap, ratio_of_sums_ci

URL = "https://example.invalid/doc"


def prof(m=None, g=None, ttl=None, status="documented"):
    def v(x):
        if x is None:
            return pv.Value(None, "unknown")
        return pv.Value(x, status, URL if status == "documented" else None, "2026-12-15")

    return pv.Profile("E", "p", v(m), v(g), v(ttl))


def traj(usages, times=None, format_error_before=(), entry="E", task="t1", cache_flag=None):
    """Append-only trajectory: call k's input is everything before the k-th response."""
    msgs = [Message.make("system", "sys"), Message.make("user", "task")]
    seq = [0, 1]
    calls = []
    for k, u in enumerate(usages):
        if k in format_error_before:
            msgs.append(Message.make("user", "Tool call error: bad format " + str(k)))
            seq.append(len(msgs) - 1)
        calls.append(Call(k, list(seq), None, None, times[k] if times else float(k), Usage(*u)))
        msgs.append(Message.make("assistant", f"a{k}"))
        calls[-1].output = len(msgs) - 1
        seq.append(len(msgs) - 1)
        msgs.append(Message.make("tool", f"o{k}", tool_call_id=f"c{k}"))
        seq.append(len(msgs) - 1)
    return Trajectory(
        f"{entry}/{task}",
        "mini_v2",
        "mini-swe-agent",
        None,
        "swe-bench",
        task,
        "m",
        "append_only_by_design",
        msgs,
        calls,
        list(seq),
        {"entry": entry, "set_cache_control": cache_flag},
    )


def one(u0, u1, p=None, gap=1.0, earlier=()):
    """The single transition of a two-call trajectory (or the last one, with earlier calls)."""
    us = list(earlier) + [u0, u1]
    t = traj(us, times=[float(i) for i in range(len(us) - 1)] + [len(us) - 2 + gap])
    tr = pv.transitions(t)[-1]
    return tr, pv.anomaly(tr), (pv.attribute(tr, p) if p and pv.anomaly(tr) is None else None)


# (prompt, completion, cached, cache_write, route)


def test_ideal_bounds_and_delivered():
    tr, a, _ = one((1000, 50, 0, None, None), (1100, 5, 1000, None, None))
    assert (tr.ideal_lo, tr.ideal_hi, tr.delivered) == (1000, 1050, 1000)
    assert a is None and tr.lost == 0
    assert pv.attribute(tr, prof()) == (None, None)


def test_anomaly_missing():
    _, a, _ = one((1000, 50, 0, None, None), (1100, 5, None, None, None))
    assert a == "missing"
    _, a, _ = one((None, 50, 0, None, None), (1100, 5, 900, None, None))
    assert a == "missing"


def test_anomaly_over():
    _, a, _ = one((1000, 50, 0, None, None), (1100, 5, 1051, None, None))
    assert a == "over"


def test_anomaly_nonmonotone():
    _, a, _ = one((1000, 50, 0, None, None), (900, 5, 800, None, None))
    assert a == "nonmonotone"


def test_over_checked_before_nonmonotone():
    _, a, _ = one((1000, 50, 0, None, None), (900, 5, 950, None, None))
    assert a == "over"


def test_hidden_call_raises_ideal_hi_to_next_prompt():
    t = traj([(1000, 50, 0, None, None), (1300, 5, 1200, None, None)], format_error_before={1})
    tr = pv.transitions(t)[0]
    assert tr.spans_hidden and tr.ideal_hi == 1300 and pv.anomaly(tr) is None
    t2 = traj([(1000, 50, 0, None, None), (1300, 5, 1200, None, None)])
    assert pv.anomaly(pv.transitions(t2)[0]) == "over"


def test_cause_below_min():
    _, _, c = one((1000, 50, 0, None, None), (1100, 5, 0, None, None), prof(m=1024))
    assert c == ("below_min", None)


def test_cause_ttl():
    _, _, c = one((5000, 50, 0, None, None), (5100, 5, 0, None, None), prof(ttl=300), gap=301)
    assert c == ("ttl", None)
    _, _, c = one((5000, 50, 0, None, None), (5100, 5, 0, None, None), prof(ttl=300), gap=300)
    assert c == ("full_miss", None)


def test_cause_route_change():
    _, _, c = one((5000, 50, 0, None, "A"), (5100, 5, 0, None, "B"), prof())
    assert c == ("route_change", None)
    _, _, c = one((5000, 50, 0, None, "A"), (5100, 5, 0, None, None), prof())
    assert c == ("full_miss", None)


def test_cause_rounding_uses_max_of_g_and_16():
    _, _, c = one((5000, 50, 0, None, None), (5100, 5, 4985, None, None), prof(g=1))
    assert c == ("rounding", None)
    _, _, c = one((5000, 50, 0, None, None), (5100, 5, 4984, None, None), prof(g=1))
    assert c == ("partial_other", None)
    _, _, c = one((5000, 50, 0, None, None), (5100, 5, 4992 - 128, None, None), prof(g=128))
    assert c == ("partial_other", None)
    _, _, c = one((5000, 50, 0, None, None), (5100, 5, 4992 - 112, None, None), prof(g=128))
    assert c == ("rounding", None)


def test_cause_stale_prefix_smallest_k():
    earlier = [(3000, 10, 0, None, None), (4000, 10, 2990, None, None)]
    tr, _, c = one(
        (5000, 50, 0, None, None), (5100, 5, 3005, None, None), prof(g=1), earlier=earlier
    )
    assert tr.earlier_prompts == (4000, 3000)
    assert c == ("stale_prefix", 2)
    _, _, c = one(
        (5000, 50, 0, None, None), (5100, 5, 4001, None, None), prof(g=1), earlier=earlier
    )
    assert c == ("stale_prefix", 1)


def test_cause_full_miss_and_partial_other():
    _, _, c = one((5000, 50, 0, None, None), (5100, 5, 0, None, None), prof(g=1))
    assert c == ("full_miss", None)
    _, _, c = one((5000, 50, 0, None, None), (5100, 5, 2500, None, None), prof(g=1))
    assert c == ("partial_other", None)


def test_first_match_order():
    # Every rule matches this transition; each removal exposes the next cause in order.
    earlier = [(10, 1, 0, None, None)]
    u0, u1 = (1000, 50, 0, None, "A"), (1100, 5, 0, None, "B")
    gap = 400
    seen = []
    for p in (
        prof(m=2000, g=1, ttl=300),
        prof(g=2000, ttl=300),
        prof(g=2000),
    ):
        seen.append(one(u0, u1, p, gap=gap, earlier=earlier)[2][0])
    assert seen == ["below_min", "ttl", "route_change"]
    u0, u1 = (1000, 50, 0, None, None), (1100, 5, 0, None, None)
    assert one(u0, u1, prof(g=2000), gap=gap, earlier=earlier)[2][0] == "rounding"
    # delivered 0 is within tolerance of no earlier prompt here, so stale_prefix needs a match:
    u1s = (1100, 5, 12, None, None)
    assert one(u0, u1s, prof(g=1), earlier=earlier)[2] == ("stale_prefix", 1)
    assert one(u0, (1100, 5, 0, None, None), prof(g=1))[2][0] == "full_miss"
    assert pv.CAUSES == (
        "below_min",
        "ttl",
        "route_change",
        "rounding",
        "stale_prefix",
        "full_miss",
        "partial_other",
    )


def test_unknown_profile_values_disable_their_rules():
    p = prof()  # every value unknown
    assert p.tolerance == 16 and not p.documented
    _, _, c = one((100, 50, 0, None, None), (150, 5, 0, None, None), p, gap=1e9)
    assert c == ("full_miss", None)


def test_profile_validation(tmp_path):
    f = tmp_path / "p.toml"
    f.write_text(
        '[entries.E]\nprovider = "x"\nm = { value = 1, status = "documented" }\n'
        'g = { status = "unknown" }\nttl_s = { status = "unknown" }\n'
    )
    with pytest.raises(pv.ProfileError, match="URL or fetch date"):
        pv.load_profiles(f)
    f.write_text(
        '[entries.E]\nprovider = "x"\nm = { value = 1, status = "documented", '
        f'url = "{URL}" }}\ng = {{ status = "unknown" }}\nttl_s = {{ status = "unknown" }}\n'
    )
    with pytest.raises(pv.ProfileError, match="URL or fetch date"):
        pv.load_profiles(f)
    f.write_text(
        '[entries.E]\nprovider = "x"\nm = { status = "inferred-dev" }\n'
        'g = { status = "unknown" }\nttl_s = { status = "unknown" }\n'
    )
    profs = pv.load_profiles(f)
    with pytest.raises(pv.ProfileError, match="infer-profiles"):
        pv.require_inferred(profs)


def test_profiles_round_trip_and_repo_file_is_valid(tmp_path):
    from cachetrace.config import CONFIG_DIR

    profs = pv.load_profiles(CONFIG_DIR / "provider_profiles.toml")
    assert len(profs) == 13
    out = tmp_path / "p.toml"
    out.write_text(pv.dump_profiles(profs, pv.PROFILES_HEADER))
    assert pv.load_profiles(out) == profs
    for p in profs.values():
        for v in (p.m, p.g, p.ttl_s):
            assert v.status != "documented" or (v.url and v.fetched)


def test_infer_and_apply_keep_documented_values():
    t = traj(
        [
            (2000, 10, 0, None, None),
            (2100, 10, 0, None, None),
            (5000, 10, 1920, None, None),
            (5100, 10, 4928, None, None),
        ]
    )
    inferred = pv.infer_values([t])
    assert inferred == {"g": 64, "m": 2100}
    p = pv.Profile(
        "E",
        "x",
        pv.Value(4096, "documented", URL, "2026-12-15"),
        pv.Value(None, "inferred-dev"),
        pv.Value(None, "unknown"),
    )
    q = pv.apply_inferred(p, inferred, "dev", "2026-12-15")
    assert q.m.value == 4096 and q.m.status == "documented"
    assert q.g.value == 64 and q.g.status == "inferred-dev"
    assert q.ttl_s.status == "unknown"
    r = pv.apply_inferred(p, {"g": None, "m": None}, "dev", "2026-12-15")
    assert r.g.status == "unknown" and r.g.value is None


def test_entry_summary_on_synthetic_entry(monkeypatch):
    p = prof(m=1000, g=1, ttl=300)
    acc = e5.EntryAcc("E")
    # traj 1: first call reads 100 (cross-session), one full delivery, one rounding loss.
    t1 = traj(
        [(1500, 10, 100, None, None), (1600, 10, 1500, None, None), (1700, 10, 1590, None, None)],
        task="a",
    )
    # traj 2: below_min loss then a missing anomaly.
    t2 = traj(
        [(900, 10, 0, None, None), (1200, 10, 0, None, None), (1300, 10, None, None, None)],
        task="b",
    )
    for t in (t1, t2):
        e5.accumulate(acc, t, p)
    s = e5.summarize(acc, p, {"share": 1.0, "flag_under_95": False})
    assert s["transitions"] == 4 and s["transitions_used"] == 3
    assert s["anomalies"] == {"missing": 1, "over": 0, "nonmonotone": 0}
    assert s["usage_unreliable"] is True  # 1 of 4 > 5%
    assert s["delivery_all"]["delivered"] == 1500 + 1590 + 0
    assert s["delivery_all"]["ideal"] == 1500 + 1600 + 900
    assert s["delivery_eligible"]["ideal"] == 1500 + 1600
    assert s["lost_tokens"]["rounding"] == 10 and s["lost_tokens"]["below_min"] == 900
    assert s["documented_rule_share"] == 1.0 and s["cause_claims_allowed"]
    assert s["first_call"]["cross_session_read_trajectories"] == 1
    assert s["first_call"]["cross_session_read_tokens"] == 100
    assert s["ci_reportable"] is False
    json.dumps(s)


def test_group_contrast_and_retest():
    p = prof(g=1)
    accs = {}
    for e, flag, frac in (("A", "default_end", 1.0), ("B", None, 0.5)):
        acc = e5.EntryAcc(e)
        for k in range(4):
            u = [(1000, 10, 0, None, None), (1100, 10, int(1000 * frac), None, None)]
            e5.accumulate(acc, traj(u, entry=e, task=f"t{k}", cache_flag=flag), p)
        accs[e] = acc
    sums = {e: e5.summarize(a, p, {"flag_under_95": False}) for e, a in accs.items()}
    g = e5.group_contrast(accs, sums)
    assert g["tasks"] == 4 and g["explicit_entries"] == ["A"]
    assert g["difference"] == pytest.approx(0.5)
    assert g["difference_ci95"] == pytest.approx([0.5, 0.5])
    r = e5.retest(accs["A"], accs["A"])
    assert r["tasks_with_identical_usage_sequence"] == 4 and r["difference"] == 0


def test_bootstrap_is_seeded_and_covers_ratio():
    rng = np.random.default_rng(1)
    den = rng.integers(100, 200, 50).astype(float)
    num = den * 0.7
    lo, hi = ratio_of_sums_ci(num, den)
    assert lo == pytest.approx(0.7) and hi == pytest.approx(0.7)
    a = cluster_bootstrap([den], lambda s: s, n_boot=10)
    b = cluster_bootstrap([den], lambda s: s, n_boot=10)
    assert (a == b).all()


def test_provider_command_refuses_main_and_bad_profiles(tmp_path, monkeypatch, cache_home):
    from typer.testing import CliRunner

    from cachetrace import cli

    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path)
    r = CliRunner().invoke(cli.app, ["provider", "--split", "main"])
    assert r.exit_code != 0 and "FREEZE" in r.output
    bad = tmp_path / "p.toml"
    bad.write_text(
        '[entries.E]\nprovider = "x"\nm = { value = 1, status = "documented", '
        'fetched = "2026-12-15" }\ng = { status = "unknown" }\nttl_s = { status = "unknown" }\n'
    )
    for extra in ([], ["--infer-profiles"]):
        r = CliRunner().invoke(
            cli.app, ["provider", "--split", "dev", "--profiles", str(bad), *extra]
        )
        assert r.exit_code == 1 and "URL or fetch date" in r.output
    r = CliRunner().invoke(cli.app, ["provider", "--split", "main", "--infer-profiles"])
    assert r.exit_code != 0
