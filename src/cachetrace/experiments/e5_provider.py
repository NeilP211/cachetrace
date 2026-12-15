"""E5: provider cache delivery per model entry of D1 (section 7.3 of the analysis plan)."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .. import ledger as ledger_mod
from ..provider import (
    ANOMALIES,
    CAUSES,
    DOCUMENTED_RULE_CAUSES,
    UNRELIABLE_SHARE,
    Profile,
    anomaly,
    attribute,
    transitions,
)
from ..schema import Trajectory
from ..stats import MIN_N_FOR_CI, SEED, ratio, ratio_difference_ci, ratio_of_sums_ci

PREFIX_SHARE_FLAG = 0.95
REFERENCE_ENTRY_FOR_RETEST = "20260217_mini-v2.0.0_gemini-3-pro-high"


@dataclass
class TrajSums:
    task_id: str | None
    delivered: int = 0
    ideal_lo: int = 0
    ideal_hi: int = 0
    delivered_elig: int = 0
    ideal_lo_elig: int = 0
    transitions: int = 0
    usage_key: tuple = ()


@dataclass
class EntryAcc:
    entry: str
    model: str | None = None
    explicit_breakpoints: bool = False
    trajs: list[TrajSums] = field(default_factory=list)
    anomalies: Counter = field(default_factory=Counter)
    transitions: int = 0
    used: int = 0
    eligible: int = 0
    lost: Counter = field(default_factory=Counter)
    lost_n: Counter = field(default_factory=Counter)
    stale_k: Counter = field(default_factory=Counter)
    surplus_tokens: int = 0
    surplus_n: int = 0
    no_loss_n: int = 0
    spans_hidden: int = 0
    route_known: int = 0
    first_trajs: int = 0
    first_with_read: int = 0
    first_read_tokens: int = 0
    first_prompt_tokens: int = 0
    first_missing: int = 0
    cached_null_text_split: int = 0


def accumulate(acc: EntryAcc, traj: Trajectory, prof: Profile) -> None:
    acc.model = traj.model
    acc.explicit_breakpoints = traj.flags.get("set_cache_control") is not None
    acc.cached_null_text_split += int(traj.flags.get("cached_null_text_split") or 0)
    s = TrajSums(traj.task_id)
    s.usage_key = tuple(
        (c.usage.prompt, c.usage.completion, c.usage.cached) if c.usage else None
        for c in traj.calls
    )
    first = traj.calls[0].usage if traj.calls else None
    acc.first_trajs += 1
    if first is None or first.cached is None or first.prompt is None:
        acc.first_missing += 1
    else:
        acc.first_prompt_tokens += first.prompt
        if first.cached > 0:
            acc.first_with_read += 1
            acc.first_read_tokens += first.cached
    m = prof.m.value
    for tr in transitions(traj):
        acc.transitions += 1
        if tr.route_t is not None:
            acc.route_known += 1
        a = anomaly(tr)
        if a is not None:
            acc.anomalies[a] += 1
            continue
        acc.used += 1
        s.transitions += 1
        acc.spans_hidden += int(tr.spans_hidden)
        s.delivered += tr.delivered
        s.ideal_lo += tr.ideal_lo
        s.ideal_hi += tr.ideal_hi
        if m is None or tr.prompt_t >= m:
            acc.eligible += 1
            s.delivered_elig += tr.delivered
            s.ideal_lo_elig += tr.ideal_lo
        if tr.delivered > tr.ideal_lo:
            acc.surplus_n += 1
            acc.surplus_tokens += tr.delivered - tr.ideal_lo
        cause, k = attribute(tr, prof)
        if cause is None:
            acc.no_loss_n += 1
            continue
        acc.lost[cause] += tr.lost
        acc.lost_n[cause] += 1
        if k is not None:
            acc.stale_k["1" if k == 1 else "2" if k == 2 else "3+"] += 1
    acc.trajs.append(s)


def _ratio_block(trajs: list[TrajSums], num: str, den: str) -> dict:
    nums = [getattr(t, num) for t in trajs]
    dens = [getattr(t, den) for t in trajs]
    r = ratio(sum(nums), sum(dens))
    out = {"value": r, "delivered": sum(nums), "ideal": sum(dens), "ci95": None}
    if r is not None and len(trajs) >= 2:
        out["ci95"] = list(ratio_of_sums_ci(nums, dens))
    return out


def summarize(acc: EntryAcc, prof: Profile, prefix: dict) -> dict:
    n = len(acc.trajs)
    anomalous = sum(acc.anomalies.values())
    unreliable = acc.transitions > 0 and anomalous / acc.transitions > UNRELIABLE_SHARE
    total_lost = sum(acc.lost.values())
    doc_lost = sum(acc.lost[c] for c in DOCUMENTED_RULE_CAUSES)
    return {
        "entry": acc.entry,
        "model": acc.model,
        "provider": prof.provider,
        "explicit_breakpoints": acc.explicit_breakpoints,
        "profile": {
            "label": prof.label(),
            "m": prof.m.to_dict(),
            "g": prof.g.to_dict(),
            "ttl_s": prof.ttl_s.to_dict(),
            "tolerance": prof.tolerance,
        },
        "trajectories": n,
        "ci_reportable": n >= MIN_N_FOR_CI,
        "transitions": acc.transitions,
        "transitions_used": acc.used,
        "transitions_eligible": acc.eligible,
        "transitions_spanning_hidden_call": acc.spans_hidden,
        "transitions_with_route": acc.route_known,
        "anomalies": {a: acc.anomalies[a] for a in ANOMALIES},
        "anomaly_share": anomalous / acc.transitions if acc.transitions else None,
        "usage_unreliable": unreliable,
        "cached_null_read_as_zero_calls": acc.cached_null_text_split,
        "delivery_all": _ratio_block(acc.trajs, "delivered", "ideal_lo"),
        "delivery_eligible": _ratio_block(acc.trajs, "delivered_elig", "ideal_lo_elig"),
        "delivery_vs_ideal_hi": _ratio_block(acc.trajs, "delivered", "ideal_hi"),
        "no_loss_transitions": acc.no_loss_n,
        "surplus": {"transitions": acc.surplus_n, "tokens": acc.surplus_tokens},
        "lost_tokens": {c: acc.lost[c] for c in CAUSES},
        "lost_transitions": {c: acc.lost_n[c] for c in CAUSES},
        "lost_total": total_lost,
        "lost_share": {c: (acc.lost[c] / total_lost if total_lost else None) for c in CAUSES},
        "stale_prefix_k": dict(acc.stale_k),
        "documented_rule_share": doc_lost / total_lost if total_lost else None,
        "cause_claims_allowed": prof.documented,
        "first_call": {
            "trajectories": acc.first_trajs,
            "missing": acc.first_missing,
            "cross_session_read_trajectories": acc.first_with_read,
            "cross_session_read_tokens": acc.first_read_tokens,
            "first_prompt_tokens": acc.first_prompt_tokens,
        },
        "prefix_check": prefix,
    }


def prefix_check_share(dataset: str, entry: str) -> dict:
    """Share of parsed files passing the message-prefix check, from the ledger (all splits).

    The check reads only message structure, never an outcome, so using both splits is safe.
    """
    try:
        e = ledger_mod.load(dataset).entries.get(entry)
    except FileNotFoundError:
        e = None
    if e is None or not e.parsed:
        return {"parsed": None, "passed": None, "share": None, "flag_under_95": True}
    share = e.passed_prefix_check / e.parsed
    return {
        "parsed": e.parsed,
        "passed": e.passed_prefix_check,
        "share": share,
        "flag_under_95": share < PREFIX_SHARE_FLAG,
    }


def group_contrast(accs: dict[str, EntryAcc], summaries: dict[str, dict]) -> dict:
    """Explicit-breakpoint entries minus the rest, delivery over all transitions, by task.

    Entries flagged usage_unreliable are left out. Only tasks present in every included entry
    enter, so both groups see the same tasks.
    """
    groups: dict[bool, list[str]] = defaultdict(list)
    excluded = []
    for e, acc in accs.items():
        if summaries[e]["usage_unreliable"]:
            excluded.append(e)
        else:
            groups[acc.explicit_breakpoints].append(e)
    if not groups[True] or not groups[False]:
        return {"available": False, "reason": "a group is empty", "excluded_unreliable": excluded}
    per_task: dict[str, dict[str, TrajSums]] = defaultdict(dict)
    for e in groups[True] + groups[False]:
        for s in accs[e].trajs:
            per_task[s.task_id][e] = s
    included = groups[True] + groups[False]
    tasks = sorted(t for t, d in per_task.items() if all(e in d for e in included))
    cols = {k: [] for k in ("na", "da", "nb", "db")}
    for t in tasks:
        d = per_task[t]
        cols["na"].append(sum(d[e].delivered for e in groups[True]))
        cols["da"].append(sum(d[e].ideal_lo for e in groups[True]))
        cols["nb"].append(sum(d[e].delivered for e in groups[False]))
        cols["db"].append(sum(d[e].ideal_lo for e in groups[False]))
    ra = ratio(sum(cols["na"]), sum(cols["da"]))
    rb = ratio(sum(cols["nb"]), sum(cols["db"]))
    ci = None
    if tasks and ra is not None and rb is not None:
        ci = list(ratio_difference_ci(cols["na"], cols["da"], cols["nb"], cols["db"]))
    return {
        "available": True,
        "explicit_entries": sorted(groups[True]),
        "other_entries": sorted(groups[False]),
        "excluded_unreliable": sorted(excluded),
        "tasks": len(tasks),
        "ci_reportable": len(tasks) >= MIN_N_FOR_CI,
        "delivery_explicit": ra,
        "delivery_other": rb,
        "difference": (ra - rb) if ra is not None and rb is not None else None,
        "difference_ci95": ci,
        "unit": "task",
        "seed": SEED,
    }


def retest(ref: EntryAcc | None, rep: EntryAcc | None) -> dict:
    """Exploratory test-retest: the same model's later run on the same tasks."""
    if ref is None or rep is None:
        return {"available": False}
    a = {s.task_id: s for s in ref.trajs}
    b = {s.task_id: s for s in rep.trajs}
    tasks = sorted(set(a) & set(b))
    identical = sum(1 for t in tasks if a[t].usage_key == b[t].usage_key)
    na = [a[t].delivered for t in tasks]
    da = [a[t].ideal_lo for t in tasks]
    nb = [b[t].delivered for t in tasks]
    db = [b[t].ideal_lo for t in tasks]
    ra, rb = ratio(sum(na), sum(da)), ratio(sum(nb), sum(db))
    return {
        "available": True,
        "exploratory": True,
        "reference_entry": ref.entry,
        "retest_entry": rep.entry,
        "tasks": len(tasks),
        "tasks_with_identical_usage_sequence": identical,
        "delivery_reference": ra,
        "delivery_retest": rb,
        "difference": (rb - ra) if ra is not None and rb is not None else None,
        "difference_ci95": list(ratio_difference_ci(nb, db, na, da)) if tasks else None,
    }


DATASETS = ("mini_v2", "mini_v2_retest")


def run(split: str, profiles: dict[str, Profile], iter_dataset) -> dict:
    """Accumulate every D1 (and D1b) entry of a split; return the result document body."""
    accs: dict[str, EntryAcc] = {}
    ds_of: dict[str, str] = {}
    missing_profile = set()
    for ds in DATASETS:
        for traj in iter_dataset(ds, split):
            e = traj.flags["entry"]
            prof = profiles.get(e)
            if prof is None:
                missing_profile.add(e)
                continue
            if e not in accs:
                accs[e] = EntryAcc(e)
                ds_of[e] = ds
            accumulate(accs[e], traj, prof)
    if missing_profile:
        raise KeyError(f"entries without a provider profile: {sorted(missing_profile)}")
    main_entries = {e: a for e, a in accs.items() if ds_of[e] == "mini_v2"}
    summaries = {
        e: summarize(a, profiles[e], prefix_check_share(ds_of[e], e)) for e, a in accs.items()
    }
    retest_entry = next((e for e in accs if ds_of[e] == "mini_v2_retest"), None)
    return {
        "entries": {e: summaries[e] for e in sorted(main_entries)},
        "group_contrast": group_contrast(main_entries, summaries),
        "retest": {
            **retest(
                accs.get(REFERENCE_ENTRY_FOR_RETEST),
                accs.get(retest_entry) if retest_entry else None,
            ),
            "retest_summary": summaries.get(retest_entry) if retest_entry else None,
        },
        "flags": {
            "usage_unreliable": sorted(e for e in main_entries if summaries[e]["usage_unreliable"]),
            "prefix_check_under_95": sorted(
                e for e in main_entries if summaries[e]["prefix_check"]["flag_under_95"]
            ),
        },
        "transitions_used_total": sum(a.used for a in accs.values()),
    }
