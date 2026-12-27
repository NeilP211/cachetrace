"""Follow-up study of H1 with a paired instrument, on files the registered study never fetched.

    uv run python tools/followup_h1.py plan       # listing only: which files, how many bytes
    uv run python tools/followup_h1.py rehearse   # the code path on the registered dev split
    uv run python tools/followup_h1.py fetch      # download, parse, keep the normalized form
    uv run python tools/followup_h1.py run        # controls first, then the H1(a) cell
    uv run python tools/followup_h1.py report     # the table rows of docs/experiments.md

The design, the pass lines and the wording of every outcome are in ``docs/followup_h1.md``, which
was committed before ``fetch`` was first run. This is a follow-up after the registered study: it
reads no registered result file as input and writes only ``results/main/followup_h1.json``.

Instrument. Both arms are computed as in E2 (same renderer, tokenizer, reference and matching
rule; every call of an arm can serve as the cached prefix of a later call of that arm). The
registered instrument then sums every call of each arm (``all_calls`` here). The paired instrument
sums only the calls that have a partner in the other arm, and reports the calls without one:
exact calls whose response the transcript does not hold, and reconstructed calls for assistant
turns no model call produced (closing notes that SWE-agent writes itself, ``Exit due to ...``).

Data. Within each of the three D3 entries the registered study took the first files in sha1
order of the instance id. The follow-up takes the next ones in the same order. Their content is
downloaded into memory, checked against the listing, parsed and stored in normalized form under
``followup_h1/`` in the data cache; the raw files are not kept (they do not fit under the cache
limit next to the registered data, and the plan records URL, size and ETag of each).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from cachetrace import cli, fetch, reconstruct, reuse
from cachetrace.config import cache_root, dataset_config, probe_exclusions
from cachetrace.experiments import e2_gap as e2
from cachetrace.loaders import split_of_task, sweagent_traj
from cachetrace.render import renderer_for
from cachetrace.stats import MIN_N_FOR_CI, N_BOOT, SEED, cluster_bootstrap, percentile_ci
from cachetrace.store import PartWriter, iter_dataset, iter_part
from cachetrace.tokens import TokenStore

DATASET = "sweagent_followup"
REGISTERED = "sweagent"
# Controls first. ``registered``: files the registered study selected (never taken again);
# ``followup``: files taken after them in the same order.
ENTRIES: dict[str, dict] = {
    "20250804_codesweep_sweagent_kimi_k2_instruct": {
        "role": "control",
        "registered": 100,
        "followup": 100,
    },
    "20250522_sweagent_claude-4-sonnet-20250514": {
        "role": "control",
        "registered": 100,
        "followup": 40,
    },
    "20250511_sweagent_lm_32b": {"role": "h1a", "registered": 200, "followup": 120},
}
CAP_BYTES = 1_300_000_000
SPLIT = "main"
TOKENIZER = "qwen3"
SUMS = ("prompt_exact", "cached_exact", "prompt_recon", "cached_recon")
R = "0.1"
TOLERANCE = 0.01  # H1(b): both control ratios within 1% of 1
COVERAGE_MIN = 0.95  # paired calls hold at least this share of each arm's prompt tokens
U_MIN = 2.0  # H1(a): U ratio at least 2
U_NULL = 1.10  # H1(a) kill: upper CI bound of the U ratio below 1.10
OUTCOMES = {
    "control_failed": "no H1 follow-up claim: a control failed",
    "not_scorable": "not scorable: fewer than 30 trajectories in the H1(a) cell",
    "null": "null: the U ratio is below 1.10 in the H1(a) cell",
    "met": "H1(a) criterion met on the follow-up data",
    "u_only": "H1(a) not met as stated: U clause met, cost clause not met",
    "cost_only": "H1(a) not met as stated: cost clause met, U clause not met",
    "neither": "H1(a) not met: neither clause met",
}
RESULT = cli.RESULTS_DIR / "main" / "followup_h1.json"


def home() -> Path:
    return cache_root() / "followup_h1"


def part(entry: str) -> Path:
    return home() / f"{entry}.jsonl.zst"


# ---------------------------------------------------------------- selection


def followup_ids(sizes: dict[str, int], registered: int, count: int, cap: int) -> list[str]:
    """The ``count`` ids after the first ``registered`` ones, in sha1 order of the id, among the
    files within the per-file cap (the registered rule, continued)."""
    eligible = fetch.select_ids({"entry": sizes}, registered + count, cap).selected
    if len(eligible) != registered + count:
        raise RuntimeError(f"only {len(eligible)} eligible files, need {registered + count}")
    return eligible[registered:]


def make_plan(lister: Callable, registered: dict[str, list[str]] | None) -> dict:
    """Files of the follow-up from the bucket listing. ``registered`` is the registered
    selection per entry; the listing must reproduce it, and no follow-up file may be in it."""
    cfg = dataset_config(REGISTERED)
    cap = cfg["per_file_cap_bytes"]
    selected, items, sizes = {}, [], {}
    for entry, want in ENTRIES.items():
        prefix = cfg["prefix_template"].format(entry=entry)
        objects = {
            o.key.rsplit("/", 1)[-1].removesuffix(".traj"): o
            for o in lister(cfg["bucket_url"], prefix)
            if o.key.endswith(".traj")
        }
        by_size = {i: o.size for i, o in objects.items()}
        first = fetch.select_ids({entry: by_size}, want["registered"], cap).selected
        if registered is not None and first != registered[entry]:
            raise RuntimeError(f"{entry}: the listing does not give the registered selection")
        ids = followup_ids(by_size, want["registered"], want["followup"], cap)
        if set(ids) & set(first):
            raise RuntimeError(f"{entry}: a follow-up file is in the registered selection")
        selected[entry] = ids
        sizes[entry] = sum(by_size[i] for i in ids)
        items += [
            {
                "entry": entry,
                "iid": i,
                "url": cfg["bucket_url"] + objects[i].key,
                "size": objects[i].size,
                "etag": objects[i].etag,
            }
            for i in ids
        ]
    planned = sum(sizes.values())
    if planned > CAP_BYTES:
        raise fetch.CapExceeded(f"planned {planned} bytes over the follow-up cap {CAP_BYTES}")
    return {
        "dataset": DATASET,
        "planned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "per_file_cap_bytes": cap,
        "registered_selection_checked": registered is not None,
        "selected_by_entry": selected,
        "bytes_by_entry": sizes,
        "planned_bytes": planned,
        "items": items,
    }


def registered_selection() -> dict[str, list[str]] | None:
    """The registered D3 selection from the saved plan, or None on a machine without it."""
    if not fetch.plan_path(REGISTERED).exists():
        return None
    return fetch.load_plan(REGISTERED)["selected_by_entry"]


# ---------------------------------------------------------------- fetch


def fetch_entry(plan: dict, entry: str, get: Callable = fetch.http_get, workers: int = 4) -> dict:
    """Download the entry's files into memory, check them against the listing, parse them and
    write the normalized trajectories. No raw file is written."""
    cfg = dataset_config(REGISTERED)
    forced = probe_exclusions()
    items = {it["iid"]: it for it in plan["items"] if it["entry"] == entry}
    ids = plan["selected_by_entry"][entry]

    def one(iid: str) -> bytes:
        it = items[iid]
        data = get(it["url"], max_bytes=cfg["per_file_cap_bytes"])
        plain = len(it["etag"]) == 32 and "-" not in it["etag"]
        if len(data) != it["size"] or (plain and hashlib.md5(data).hexdigest() != it["etag"]):
            raise RuntimeError(f"{it['url']}: content differs from the listing")
        return data

    files = []
    dropped: Counter = Counter()
    splits: Counter = Counter()
    calls = 0
    with ThreadPoolExecutor(max_workers=workers) as ex, PartWriter(part(entry)) as w:
        for iid, data in zip(ids, ex.map(one, ids), strict=True):
            traj_id = f"{entry}/{iid}"
            row = {"iid": iid, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            files.append(row)
            try:
                parsed = sweagent_traj.parse(json.loads(data), entry, iid, DATASET)
            except (ValueError, KeyError, TypeError) as exc:
                row["dropped"] = "parse_error"
                dropped["parse_error"] += 1
                print(f"  parse_error {traj_id}: {exc}")
                continue
            reason = sweagent_traj.drop_reason(parsed)
            if reason:
                row["dropped"] = reason
                dropped[reason] += 1
                continue
            row["split"] = split_of_task(iid, cfg["benchmark"], DATASET, traj_id, forced)
            splits[row["split"]] += 1
            calls += len(parsed.traj.calls)
            w.write(parsed.traj, row["split"])
    return {
        "entry": entry,
        "listed": len(ids),
        "kept": sum(splits.values()),
        "dropped": dict(dropped),
        "main": splits["main"],
        "dev": splits["dev"],
        "calls": calls,
        "bytes": sum(f["bytes"] for f in files),
        "files": files,
    }


# ---------------------------------------------------------------- instrument


def prompts() -> e2.Prompts:
    """Token vectors of whole rendered calls: the definition the chunk-wise path of the
    registered run is verified against, so no verification record is read or written."""
    store = TokenStore(TOKENIZER, max_entries=10_000, whole_call=True)
    return e2.Prompts(store, renderer_for("chatml_generic", dataset_config(REGISTERED)))


def call_sums(n_exact, k_exact, n_recon, k_recon, matches, notes) -> dict:
    """Prompt and cached tokens of both arms over all calls and over paired calls, and what the
    unpaired calls hold. ``matches[i]`` is the reconstructed call paired with exact call i or
    None; ``notes[k]`` says whether reconstructed call k answers with a closing note."""
    pairs = [(i, k) for i, k in enumerate(matches) if k is not None]
    used = {k for _, k in pairs}
    lone_e = [i for i, k in enumerate(matches) if k is None]
    lone_r = [k for k in range(len(n_recon)) if k not in used]
    return {
        "calls_exact": len(n_exact),
        "calls_recon": len(n_recon),
        "pairs": len(pairs),
        "all": dict(zip(SUMS, map(sum, (n_exact, k_exact, n_recon, k_recon)), strict=True)),
        "paired": {
            "prompt_exact": sum(n_exact[i] for i, _ in pairs),
            "cached_exact": sum(k_exact[i] for i, _ in pairs),
            "prompt_recon": sum(n_recon[k] for _, k in pairs),
            "cached_recon": sum(k_recon[k] for _, k in pairs),
        },
        "unpaired": {
            "exact_calls": len(lone_e),
            "exact_prompt": sum(n_exact[i] for i in lone_e),
            "exact_uncached": sum(n_exact[i] - k_exact[i] for i in lone_e),
            "recon_calls": len(lone_r),
            "recon_prompt": sum(n_recon[k] for k in lone_r),
            "recon_uncached": sum(n_recon[k] - k_recon[k] for k in lone_r),
            "recon_closing_notes": sum(1 for k in lone_r if notes[k]),
        },
    }


def measure(t, p: e2.Prompts) -> dict:
    """One trajectory: exact calls against the append-only reconstruction of its transcript."""
    tok = p.store.tokenizer_id
    ids = p.calls(t)
    exact = reuse.records_from_ids(t, ids, [None] * len(ids), tokenizer_id=tok)
    final = reconstruct.final_of(t, [r.thread for r in exact])
    recon_t = reconstruct.append_only_trajectory(t, final)
    rids = p.calls(recon_t)
    recon = reuse.records_from_ids(recon_t, rids, [None] * len(rids), tokenizer_id=tok)
    notes = [
        c.output is not None
        and recon_t.msgs[c.output].content.startswith(sweagent_traj.EXIT_PREFIX)
        for c in recon_t.calls
    ]
    row = call_sums(
        [r.n_tokens for r in exact],
        [reuse.cached_tokens(r.lcp_best, r.n_tokens, e2.BLOCK) for r in exact],
        [r.n_tokens for r in recon],
        [reuse.cached_tokens(r.lcp_best, r.n_tokens, e2.BLOCK) for r in recon],
        reconstruct.match_calls(t, recon_t, final.source_calls),
        notes,
    )
    row["traj_id"] = t.traj_id
    row["history_processors"] = list(t.flags.get("history_processors") or [])
    return row


def ratios(rows: list[dict], arm: str) -> dict:
    """The E2 statistics of one arm (``paired`` or ``all``): ratios of sums with the same
    trajectory bootstrap, seed and number of resamples as the registered summary."""
    cols = [np.array([r[arm][k] for r in rows], dtype=np.float64) for k in SUMS]
    point = e2._stats(*(c.sum() for c in cols))
    n_r = len(e2.R_GRID)
    out = {k: int(c.sum()) for k, c in zip(SUMS, cols, strict=True)}
    out |= {
        "U_ratio": e2._num(point[0]),
        "cost_ratio": {str(r): e2._num(point[1 + i]) for i, r in enumerate(e2.R_GRID)},
        "R_diff_pp": e2._num(point[1 + n_r]),
        "total_ratio": e2._num(point[2 + n_r]),
        "ci95": None,
    }
    if len(rows) >= MIN_N_FOR_CI:
        ci = [list(percentile_ci(d)) for d in cluster_bootstrap(cols, e2._stats)]
        out["ci95"] = {
            "U_ratio": ci[0],
            "cost_ratio": {str(r): ci[1 + i] for i, r in enumerate(e2.R_GRID)},
            "R_diff_pp": ci[1 + n_r],
            "total_ratio": ci[2 + n_r],
        }
    return out


def summarize(rows: list[dict]) -> dict:
    paired, every = ratios(rows, "paired"), ratios(rows, "all")
    return {
        "trajectories": len(rows),
        "history_processors": sorted({",".join(r["history_processors"]) for r in rows}),
        "calls_exact": sum(r["calls_exact"] for r in rows),
        "calls_recon": sum(r["calls_recon"] for r in rows),
        "pairs": sum(r["pairs"] for r in rows),
        "paired": paired,
        "all_calls": every,
        "unpaired": {k: sum(r["unpaired"][k] for r in rows) for k in rows[0]["unpaired"]},
        "coverage": {
            "exact": paired["prompt_exact"] / every["prompt_exact"],
            "recon": paired["prompt_recon"] / every["prompt_recon"],
        },
    }


def _within(x: float | None) -> bool:
    return x is not None and abs(x - 1) <= TOLERANCE


def verdict(cells: dict[str, dict]) -> dict:
    """Controls first, then the H1(a) clauses; the outcome is one line of ``OUTCOMES``."""
    controls = {}
    for entry, c in cells.items():
        checks = {"coverage_ok": min(c["coverage"].values()) >= COVERAGE_MIN}
        if c["role"] == "control":
            checks["U_within_1pct"] = _within(c["paired"]["U_ratio"])
            checks["cost_within_1pct"] = _within(c["paired"]["cost_ratio"][R])
        controls[entry] = checks | {"pass": all(checks.values())}
    ok = all(c["pass"] for c in controls.values())
    h = next(c for c in cells.values() if c["role"] == "h1a")["paired"]
    ci = h["ci95"]
    u, cost = h["U_ratio"], h["cost_ratio"][R]
    h1a = {
        "U_clause": u is not None and u >= U_MIN,
        "cost_clause": None,
        "cost_ci_below_1": None,
        "null": None,
    }
    if ci is not None:
        h1a["cost_clause"] = cost is not None and cost > 1 and ci["cost_ratio"][R][0] > 1
        h1a["cost_ci_below_1"] = ci["cost_ratio"][R][1] < 1
        h1a["null"] = ci["U_ratio"][1] < U_NULL
    if not ok:
        key = "control_failed"
    elif ci is None:
        key = "not_scorable"
    elif h1a["null"]:
        key = "null"
    else:
        key = {
            (True, True): "met",
            (True, False): "u_only",
            (False, True): "cost_only",
            (False, False): "neither",
        }[(h1a["U_clause"], h1a["cost_clause"])]
    return {"controls": controls, "controls_pass": ok, "h1a": h1a, "outcome": OUTCOMES[key]}


# ---------------------------------------------------------------- commands


def _line(entry: str, c: dict) -> str:
    p, a, u = c["paired"], c["all_calls"], c["unpaired"]
    ci = p["ci95"]
    tail = ""
    if ci:
        tail = (
            f" [U {ci['U_ratio'][0]:.4f} to {ci['U_ratio'][1]:.4f},"
            f" cost {ci['cost_ratio'][R][0]:.4f} to {ci['cost_ratio'][R][1]:.4f}]"
        )
    return (
        f"  {c['role']} {entry}: n {c['trajectories']} paired U ratio {p['U_ratio']:.4f} cost "
        f"ratio r=0.1 {p['cost_ratio'][R]:.4f}{tail} | all calls U {a['U_ratio']:.4f} cost "
        f"{a['cost_ratio'][R]:.4f} | pairs {c['pairs']} unpaired exact {u['exact_calls']} "
        f"recon {u['recon_calls']} (closing notes {u['recon_closing_notes']}) | coverage exact "
        f"{c['coverage']['exact']:.4f} recon {c['coverage']['recon']:.4f}"
    )


def measure_cells(trajectories_of: Callable[[str], list]) -> dict[str, dict]:
    p = prompts()
    cells = {}
    for entry, want in ENTRIES.items():
        rows = [measure(t, p) for t in trajectories_of(entry)]
        cells[entry] = {"role": want["role"], **summarize(rows)}
        print(_line(entry, cells[entry]), flush=True)
    return cells


def cmd_plan(_args) -> int:
    plan = make_plan(fetch.s3_list, registered_selection())
    home().mkdir(parents=True, exist_ok=True)
    (home() / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    for entry, ids in plan["selected_by_entry"].items():
        print(f"{entry}: {len(ids)} files, {plan['bytes_by_entry'][entry]} bytes")
    print(f"registered selection reproduced: {plan['registered_selection_checked']}")
    print(f"planned bytes: {plan['planned_bytes']} (follow-up cap {CAP_BYTES})")
    return 0


def cmd_fetch(_args) -> int:
    plan = json.loads((home() / "plan.json").read_text())
    path = home() / "fetch_record.json"
    record = json.loads(path.read_text()) if path.exists() else {}
    for entry in ENTRIES:
        if entry not in record or not part(entry).exists():
            record[entry] = fetch_entry(plan, entry)
            path.write_text(json.dumps(record) + "\n")
        r = record[entry]
        print(
            f"{entry}: listed {r['listed']} kept {r['kept']} dropped {r['dropped']} main "
            f"{r['main']} dev {r['dev']} calls {r['calls']} bytes {r['bytes']}"
        )
    print(f"cache: {fetch.cache_bytes()} bytes; raw files kept: 0")
    return 0


def cmd_rehearse(_args) -> int:
    """The same code on the registered dev split: the all-calls arm must give the committed
    dev numbers of E2. Dev numbers are not results."""
    published = json.loads((cli.RESULTS_DIR / "dev" / "e2_gap.json").read_text())
    by_entry: dict[str, list] = {e: [] for e in ENTRIES}
    for t in iter_dataset(REGISTERED, "dev"):
        by_entry[t.flags["entry"]].append(t)
    cells = measure_cells(by_entry.__getitem__)
    bad = 0
    for entry, c in cells.items():
        want = next(x for x in published["cells"] if x["entry"] == entry)["summary"]
        same = all(c["all_calls"][k] == want[k] for k in (*SUMS, "U_ratio", "cost_ratio"))
        print(f"  {entry}: all-calls arm equals results/dev/e2_gap.json: {same}")
        bad += not same
    print(f"rehearsal outcome line (dev, not a result): {verdict(cells)['outcome']}")
    return 1 if bad else 0


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cli.RESULTS_DIR.parent, capture_output=True, text=True, check=True
    ).stdout.strip()


def cmd_run(_args) -> int:
    plan = json.loads((home() / "plan.json").read_text())
    record = json.loads((home() / "fetch_record.json").read_text())
    cells = measure_cells(lambda e: [t for s, t in iter_part(part(e)) if s == SPLIT])
    v = verdict(cells)
    for entry, checks in v["controls"].items():
        print(f"  checks {entry}: {checks}")
    print(f"controls pass: {'yes' if v['controls_pass'] else 'no'}")
    print(f"H1(a) clauses: {v['h1a']}")
    print(f"follow-up outcome: {v['outcome']}")
    doc = {
        "experiment": "followup_h1",
        "followup": True,
        "label": "follow-up after the registered study; design in docs/followup_h1.md",
        "split": SPLIT,
        "freeze": cli.freeze_hash(),
        "commit": _git("rev-parse", "HEAD"),
        "design_commit": _git("log", "-n1", "--format=%H", "--", "docs/followup_h1.md"),
        "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "tokenizer": TOKENIZER,
        "encoding": "whole_call",
        "seed": SEED,
        "n_boot": N_BOOT,
        "min_trajectories_for_ci": MIN_N_FOR_CI,
        "block_size": e2.BLOCK,
        "lines": {
            "control_tolerance": TOLERANCE,
            "coverage_min": COVERAGE_MIN,
            "U_min": U_MIN,
            "U_null_upper": U_NULL,
            "r": float(R),
        },
        "data": {
            "planned_at": plan["planned_at"],
            "planned_bytes": plan["planned_bytes"],
            "registered_selection_checked": plan["registered_selection_checked"],
            "entries": {
                e: {
                    **{k: record[e][k] for k in ("listed", "kept", "dropped", "main", "dev")},
                    "calls_all_splits": record[e]["calls"],
                    "bytes": record[e]["bytes"],
                    "files_sha256": hashlib.sha256(
                        "".join(f["iid"] + f["sha256"] for f in record[e]["files"]).encode()
                    ).hexdigest(),
                }
                for e in ENTRIES
            },
        },
        "cells": [{"entry": e, **c} for e, c in cells.items()],
        **v,
    }
    cli.write_compact_json(RESULT, doc)
    print(f"written: {RESULT.relative_to(cli.RESULTS_DIR.parent)}")
    return 0


NAMES = dict(zip(ENTRIES, ("kimi control", "sonnet control", "lm_32b, elision"), strict=True))


def report_rows(doc: dict, registered: dict) -> list[str]:
    """The table rows of the follow-up section of docs/experiments.md, from the result files."""

    def ci(x: dict, key: str) -> str:
        v = x["cost_ratio"][R] if key == "cost" else x["U_ratio"]
        c = x["ci95"] and (x["ci95"]["cost_ratio"][R] if key == "cost" else x["ci95"]["U_ratio"])
        return f"{v:.4f}" + (f" ({c[0]:.4f} to {c[1]:.4f})" if c else "")

    rows = []
    for c in doc["cells"]:
        old = next(x for x in registered["cells"] if x.get("entry") == c["entry"])["summary"]
        rows.append(
            f"| {NAMES[c['entry']]} | {c['trajectories']} | {ci(c['paired'], 'U')} | "
            f"{ci(c['paired'], 'cost')} | {ci(c['all_calls'], 'U')} | "
            f"{ci(c['all_calls'], 'cost')} | {old['U_ratio']:.4f} | {old['cost_ratio'][R]:.4f} |"
        )
    for c in doc["cells"]:
        u = c["unpaired"]
        rows.append(
            f"| {NAMES[c['entry']]} | {c['pairs']:,} | {u['exact_calls']} ({u['exact_prompt']:,}) "
            f"| {u['recon_calls']} ({u['recon_prompt']:,}) | {u['recon_closing_notes']} | "
            f"{c['coverage']['exact']:.4f} | {c['coverage']['recon']:.4f} |"
        )
    for e, d in doc["data"]["entries"].items():
        rows.append(
            f"| {NAMES[e]} | {d['listed']} | {d['bytes']:,} | {d['kept']} | {d['main']} | "
            f"{d['dev']} |"
        )
    return rows


def cmd_report(_args) -> int:
    doc = json.loads(RESULT.read_text())
    registered = json.loads((cli.RESULTS_DIR / "main" / "e2_gap.json").read_text())
    print("\n".join(report_rows(doc, registered)))
    print(f"controls pass: {'yes' if doc['controls_pass'] else 'no'}")
    print(f"follow-up outcome: {doc['outcome']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (
        ("plan", cmd_plan),
        ("rehearse", cmd_rehearse),
        ("fetch", cmd_fetch),
        ("run", cmd_run),
        ("report", cmd_report),
    ):
        sub.add_parser(name).set_defaults(fn=fn)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
