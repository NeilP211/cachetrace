"""Replay traces in slipstream's ``slipstream.replay/v1`` input schema, plus a meta sidecar.

One line per model call, the calls of a session in issue order, no header line. The keys written
are the ones section 9 of the design lists: ``session_id``, ``prompt_token_ids``,
``max_new_tokens`` (8), ``tokenizer`` (``Qwen/Qwen3-0.6B``), ``call_id``
(``<session_id>:<call index>``) and ``output_token_ids`` (the first 8 tokens of the real assistant
turn as rendered, for teacher forcing). ``arrival_s`` is absent for closed-loop sets (RS1).
cachetrace's own metadata (set, split, seed, cut, budget, renderer, tokenizer hash, calls per
cell, trajectory id per session) goes to ``<trace>.meta.json``.

RS1 selection (closed loop, concurrency 1), all rules in one place:

- Datasets D1 to D4 (``mini_v2``, ``exgentic_v2``, ``sweagent``, ``open_swe_traces``) of one
  split; a cell is (dataset, scaffold, entry) as in E1.
- Draw order: trajectory ids of each cell are sorted and shuffled with a seed derived from the
  set seed and the cell; a dataset's order takes one id from each of its cells in turn (cells
  sorted); the overall order takes one id from each dataset in turn (D1, D2, D3, D4).
- Each trajectory is rendered with ``chatml_generic`` (the dataset's tool option) and tokenized
  with ``qwen3``. Its session keeps calls in issue order up to, not including, the first call
  whose prompt is longer than the cut or whose output is unknown. A session with no call left
  contributes nothing and is counted for its cell.
- New prompt tokens of a call: prompt length minus the longest common prefix with any earlier
  call of the same session taken as prompt plus forced output. Sessions are taken in draw order
  until the sum of new prompt tokens reaches the budget (the session that crosses it is kept).
- The D3 elision cell (``20250511_sweagent_lm_32b``) must contribute at least 200 calls with
  at least 50 prefix breaks (a call whose prompt does not start with the whole previous prompt
  of its session). Otherwise the set is redrawn with that cell's sessions taken first until it
  meets the rule or runs out, then the usual order for the rest of the budget. The meta file
  says whether the rule is met and whether the set was redrawn.
- Resend rule (power of the ``min_prefill`` negative control): the set must hold at least 10
  calls whose whole prompt is a prefix of an earlier call's prompt plus forced output in the same
  session (a resend). Otherwise sessions that contain a resend are added, in draw order after
  the ones already taken, until it does; they go past the budget, and the meta file counts them.

- Aligned resend rule (the same control on slipstream, added 2026-12-25 before any main draw): with
  16-token blocks reusing a whole prompt differs only when the prompt length is a multiple of 16,
  about one resend in 16. The set must hold at least 3 such calls; sessions are added the same way.

Sets derived from a written RS1 trace (``shuffled_sessions``: its sessions in an order drawn from
the set seed, so the elision cell taken first in a redraw does not lead):

- Timing subset: whole sessions in shuffled order until their prompt tokens reach the budget (the
  session that crosses it is kept), written in RS1 order.
- RS2 (fleet, slipstream only): the first 64 sessions in shuffled order that keep at least 2 calls
  when cut again at the RS2 cut. Offsets within a session follow the fleet simulator's synthetic
  timing (``sim.fleet.synthetic_times``: service from new prompt tokens and 8 output tokens, gaps
  drawn from the recorded mini-swe-agent gaps of the dev split, capped at 60 s); sessions start as
  a Poisson process with rate 8 / mean session duration. W is ``sim.fleet.working_set`` of that
  schedule. All times are then stretched by one factor so that the new prompt tokens at 600 per
  second fill half of the schedule's span (never compressed); a common factor changes neither the
  concurrency nor W. Lines are written in arrival order with ``arrival_s``.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import random
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..reuse import lcp

SCHEMA = "slipstream.replay/v1"
TOKENIZER_ID = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS = 8
RS1_DATASETS = ("mini_v2", "exgentic_v2", "sweagent", "open_swe_traces")
ELISION_CELL = ("sweagent", "20250511_sweagent_lm_32b")
ELISION_MIN_CALLS = 200
ELISION_MIN_BREAKS = 50
RESEND_MIN_CALLS = 10
ALIGNED_MIN_CALLS = 3
ALIGNED_BLOCK = 16
RS2_CUT = 4000
RS2_SESSIONS = 64
RS2_CONCURRENCY = 8
RS2_MIN_CALLS = 2
RS2_GAP_CAP_S = 60.0
RS2_PREFILL_TOKENS_PER_S = 600.0
RS2_BUSY_SHARE = 0.5

# Section 9 key table: required keys and their types, then optional keys.
REQUIRED_KEYS = {
    "session_id": str,
    "prompt_token_ids": list,
    "max_new_tokens": int,
    "tokenizer": str,
}
OPTIONAL_KEYS = {"arrival_s", "call_id", "output_token_ids"}


# ---------------------------------------------------------------- lines


def make_line(session_id: str, call_idx: int, prompt: Iterable[int], output: Iterable[int]) -> dict:
    out = [int(x) for x in output][:MAX_NEW_TOKENS]
    return {
        "session_id": session_id,
        "call_id": f"{session_id}:{call_idx}",
        "prompt_token_ids": [int(x) for x in prompt],
        "max_new_tokens": MAX_NEW_TOKENS,
        "tokenizer": TOKENIZER_ID,
        "output_token_ids": out,
    }


def validate_line(obj: object, *, closed: bool = True) -> list[str]:
    """Problems of one input line against the section 9 key table (empty list: valid).

    Beyond the schema, a cachetrace line must use the replay tokenizer id, 8 new tokens, a
    ``call_id`` of the form ``<session_id>:<index>``, at least one and at most 8 forced output
    tokens, and no ``arrival_s`` in a closed-loop set.
    """
    if not isinstance(obj, dict):
        return ["line is not a JSON object"]
    bad = []
    for k, typ in REQUIRED_KEYS.items():
        v = obj.get(k)
        if v is None:
            bad.append(f"missing {k}")
        elif not isinstance(v, typ) or (typ is int and isinstance(v, bool)):
            bad.append(f"{k} is not {typ.__name__}")
    extra = set(obj) - set(REQUIRED_KEYS) - OPTIONAL_KEYS
    if extra:
        bad.append(f"keys outside the schema: {sorted(extra)}")
    ids = obj.get("prompt_token_ids")
    if isinstance(ids, list):
        if not ids:
            bad.append("prompt_token_ids is empty")
        elif not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in ids):
            bad.append("prompt_token_ids holds a value that is not a nonnegative int")
    if obj.get("max_new_tokens") != MAX_NEW_TOKENS:
        bad.append(f"max_new_tokens is not {MAX_NEW_TOKENS}")
    if obj.get("tokenizer") != TOKENIZER_ID:
        bad.append(f"tokenizer is not {TOKENIZER_ID}")
    out = obj.get("output_token_ids")
    if not isinstance(out, list) or not out:
        bad.append("output_token_ids missing or empty")
    elif len(out) > MAX_NEW_TOKENS or not all(
        isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in out
    ):
        bad.append("output_token_ids is not 1 to 8 nonnegative ints")
    cid, sid = obj.get("call_id"), obj.get("session_id")
    if not isinstance(cid, str) or not isinstance(sid, str):
        bad.append("call_id is not a string")
    else:
        head, _, tail = cid.rpartition(":")
        if head != sid or not tail.isdigit():
            bad.append("call_id is not <session_id>:<call index>")
    if closed and "arrival_s" in obj:
        bad.append("arrival_s present in a closed-loop set")
    return bad


def _open(path: Path, mode: str, *, gz: bool | None = None):
    if str(path).endswith(".gz") if gz is None else gz:
        if mode == "w":
            # mtime 0 keeps a rewritten trace byte-identical.
            raw = gzip.GzipFile(path, "wb", mtime=0)
            return io.TextIOWrapper(raw, encoding="utf-8")
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def write_trace(path: Path, lines: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    n = 0
    with _open(tmp, "w", gz=str(path).endswith(".gz")) as f:
        for ln in lines:
            f.write(json.dumps(ln, separators=(",", ":")) + "\n")
            n += 1
    tmp.replace(path)
    return n


def read_jsonl(path: Path) -> Iterator[dict]:
    with _open(path, "r") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def meta_path(trace: Path) -> Path:
    return Path(str(trace) + ".meta.json")


# ---------------------------------------------------------------- common result record


@dataclass(frozen=True)
class ReplayRecord:
    """One call of an engine report, mapped to cachetrace's names."""

    session: str
    call_id: str
    prompt: int
    cached: int
    prefill: int
    ttft_s: float | None
    total_s: float | None
    preemptions: int


def records_from_report(rows: Iterable[dict]) -> list[ReplayRecord]:
    """Map report lines (slipstream's report schema) to records; ``computed_tokens`` is prefill."""
    out = []
    for r in rows:
        out.append(
            ReplayRecord(
                session=r["session_id"],
                call_id=r["call_id"],
                prompt=int(r["prompt_tokens"]),
                cached=int(r["cached_tokens"]),
                prefill=int(r["computed_tokens"]),
                ttft_s=r.get("ttft_s"),
                total_s=r.get("total_s"),
                preemptions=int(r.get("preemptions") or 0),
            )
        )
    return out


# ---------------------------------------------------------------- RS1 selection


def session_id_of(dataset: str, traj_id: str) -> str:
    h = hashlib.blake2b(f"{dataset}:{traj_id}".encode(), digest_size=8).hexdigest()
    return f"{dataset}-{h}"


@dataclass
class SessionCalls:
    session_id: str
    traj_id: str
    dataset: str
    cell: str
    idx: list[int] = field(default_factory=list)
    prompts: list[np.ndarray] = field(default_factory=list)
    outputs: list[np.ndarray] = field(default_factory=list)
    stop: str = "end"  # end | cut | unknown_output

    def lines(self) -> list[dict]:
        return [
            make_line(self.session_id, i, p, o)
            for i, p, o in zip(self.idx, self.prompts, self.outputs, strict=True)
        ]

    def new_per_call(self) -> list[int]:
        refs: list[np.ndarray] = []
        out = []
        for p, o in zip(self.prompts, self.outputs, strict=True):
            best = max((lcp(p, r) for r in refs), default=0)
            out.append(int(p.size - best))
            refs.append(np.concatenate([p, o[:MAX_NEW_TOKENS]]))
        return out

    def new_tokens(self) -> int:
        return sum(self.new_per_call())

    def breaks(self) -> int:
        ps = self.prompts
        return sum(1 for a, b in zip(ps, ps[1:], strict=False) if lcp(b, a) < a.size)

    def resends(self, multiple_of: int = 1) -> int:
        """Calls whose whole prompt is a prefix of an earlier call's prompt plus forced output
        in this session: the only calls where reusing the whole prompt (min_prefill 0) differs
        from keeping one token to run. ``multiple_of`` counts only prompts of such a length."""
        refs: list[np.ndarray] = []
        n = 0
        for p, o in zip(self.prompts, self.outputs, strict=True):
            if p.size % multiple_of == 0 and any(
                r.size >= p.size and lcp(p, r) == p.size for r in refs
            ):
                n += 1
            refs.append(np.concatenate([p, o[:MAX_NEW_TOKENS]]))
        return n


def cut_session(
    session_id: str,
    traj_id: str,
    dataset: str,
    cell: str,
    calls: Iterable[tuple[int, Callable[[], np.ndarray], Callable[[], np.ndarray | None]]],
    cut: int,
) -> SessionCalls:
    """Keep calls (index, prompt thunk, output thunk) in order up to the first call over the cut
    or with an unknown output. Thunks keep tokenization lazy past the cut."""
    s = SessionCalls(session_id, traj_id, dataset, cell)
    for idx, prompt_of, output_of in calls:
        p = prompt_of()
        if p.size > cut:
            s.stop = "cut"
            break
        o = output_of()
        if o is None or o.size == 0:
            s.stop = "unknown_output"
            break
        s.idx.append(idx)
        s.prompts.append(p)
        s.outputs.append(o[:MAX_NEW_TOKENS])
    return s


def draw_order(index: dict[str, dict[str, list[str]]], seed: int) -> list[tuple[str, str, str]]:
    """(dataset, cell, traj_id) in RS1 draw order; ``index`` maps dataset -> cell -> ids."""
    per_dataset: list[list[tuple[str, str, str]]] = []
    for ds in [d for d in RS1_DATASETS if d in index] + sorted(set(index) - set(RS1_DATASETS)):
        cells = []
        for cell in sorted(index[ds]):
            ids = sorted(index[ds][cell])
            random.Random(f"{seed}:{ds}:{cell}").shuffle(ids)
            cells.append([(ds, cell, t) for t in ids])
        per_dataset.append(_round_robin(cells))
    return _round_robin(per_dataset)


def _round_robin(lists: list[list]) -> list:
    out = []
    k = 0
    while any(k < len(x) for x in lists):
        out.extend(x[k] for x in lists if k < len(x))
        k += 1
    return out


@dataclass
class Selection:
    sessions: list[SessionCalls]
    empty: dict[str, int]  # cell -> sessions with no call left after the cut
    new_tokens: int
    redrawn: bool
    elision: dict
    resend: dict = field(default_factory=dict)
    aligned: dict = field(default_factory=dict)


def select(
    order: list[tuple[str, str, str]],
    load: Callable[[list[tuple[str, str, str]]], dict[tuple[str, str], SessionCalls]],
    budget: int,
    elision_cell: str | None,
) -> Selection:
    """Take sessions in ``order`` until the new-token budget is reached (module docstring).

    ``load(keys)`` returns the cut sessions of the requested (dataset, cell, traj_id) keys by
    (dataset, traj_id); it is called with growing batches so only what is drawn gets tokenized.
    """
    cache: dict[tuple[str, str], SessionCalls] = {}

    def get(keys: list[tuple[str, str, str]]) -> None:
        need = [k for k in keys if (k[0], k[2]) not in cache]
        if need:
            cache.update(load(need))

    def take(
        seq: list[tuple[str, str, str]], used: set, total: int, stop, keep=None
    ) -> tuple[list, int]:
        picked = []
        pos, batch = 0, 64
        while pos < len(seq) and not stop(picked, total):
            chunk = seq[pos : pos + batch]
            get(chunk)
            for k in chunk:
                if stop(picked, total):
                    break
                pos += 1
                if (k[0], k[2]) in used:
                    continue
                s = cache[(k[0], k[2])]
                if keep is not None and not keep(s):
                    continue
                used.add((k[0], k[2]))
                picked.append(s)
                total += s.new_tokens() if s.idx else 0
            batch *= 2
        return picked, total

    def over_budget(_picked, total):
        return total >= budget

    used: set = set()
    picked, total = take(order, used, 0, over_budget)
    redrawn = False
    el = _elision_stats(picked, elision_cell)
    if elision_cell is not None and not el["met"]:
        redrawn = True
        first = [k for k in order if k[1] == elision_cell]

        def elision_met(p, _total):
            return _elision_stats(p, elision_cell)["met"]

        used = set()
        head, total = take(first, used, 0, elision_met)
        rest, total = take(order, used, total, over_budget)
        picked = head + rest
        el = _elision_stats(picked, elision_cell)
    rules = []
    for block, least in ((1, RESEND_MIN_CALLS), (ALIGNED_BLOCK, ALIGNED_MIN_CALLS)):

        def count(sessions, block=block):
            return sum(s.resends(block) for s in sessions)

        found = count(picked)
        added: list[SessionCalls] = []
        if found < least:
            added, total = take(
                order,
                used,
                total,
                lambda p, _total, found=found, least=least, count=count: found + count(p) >= least,
                keep=lambda s, block=block: s.resends(block) > 0,
            )
            picked = picked + added
        n = count(picked)
        rules.append(
            {"calls": n, "min_calls": least, "met": n >= least, "sessions_added": len(added)}
        )
    empty: dict[str, int] = {}
    for s in picked:
        if not s.idx:
            empty[s.cell] = empty.get(s.cell, 0) + 1
    kept = [s for s in picked if s.idx]
    return Selection(kept, empty, sum(s.new_tokens() for s in kept), redrawn, el, *rules)


def _elision_stats(sessions: list[SessionCalls], cell: str | None) -> dict:
    if cell is None:
        return {"cell": None, "calls": 0, "breaks": 0, "met": True}
    ss = [s for s in sessions if s.cell == cell and s.idx]
    calls = sum(len(s.idx) for s in ss)
    brk = sum(s.breaks() for s in ss)
    return {
        "cell": cell,
        "calls": calls,
        "breaks": brk,
        "min_calls": ELISION_MIN_CALLS,
        "min_breaks": ELISION_MIN_BREAKS,
        "met": calls >= ELISION_MIN_CALLS and brk >= ELISION_MIN_BREAKS,
    }


def cell_summary(sel: Selection) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for s in sel.sessions:
        c = out.setdefault(
            s.cell,
            {
                "sessions": 0,
                "calls": 0,
                "prompt_tokens": 0,
                "new_prompt_tokens": 0,
                "prefix_breaks": 0,
                "stop": {},
            },
        )
        c["sessions"] += 1
        c["calls"] += len(s.idx)
        c["prompt_tokens"] += int(sum(p.size for p in s.prompts))
        c["new_prompt_tokens"] += s.new_tokens()
        c["prefix_breaks"] += s.breaks()
        c["resends"] = c.get("resends", 0) + s.resends()
        c["stop"][s.stop] = c["stop"].get(s.stop, 0) + 1
    for cell, n in sel.empty.items():
        out.setdefault(
            cell,
            {
                "sessions": 0,
                "calls": 0,
                "prompt_tokens": 0,
                "new_prompt_tokens": 0,
                "prefix_breaks": 0,
                "stop": {},
            },
        )["sessions_empty_after_cut"] = n
    return dict(sorted(out.items()))


# ---------------------------------------------------------------- export


def cell_label(t) -> str:
    entry = t.flags.get("entry") or t.model or "unknown"
    return f"{t.dataset}/{t.scaffold}/{entry}"


def output_ids(traj, call, renderer, store) -> np.ndarray | None:
    """The assistant turn a call produced, as rendered: body then ``<|im_end|>`` (the prompt
    already ends with the assistant role), the same tokens E1 uses for the output."""
    from ..render import IM_END, Chunk, special

    if call.output is None:
        return None
    rb = renderer.role_and_body(traj.msgs[call.output])
    if rb is None:
        return None
    return store.call_ids([Chunk(text=rb[1]), special(IM_END)])


def export_rs1(
    split: str,
    *,
    cut: int,
    budget: int,
    seed: int,
    out: Path,
    echo: Callable[[str], None] = print,
    datasets: Iterable[str] = RS1_DATASETS,
    iter_dataset=None,
) -> dict:
    """Draw RS1 from ``split``, write the trace and its meta file, return the meta document."""
    from ..config import dataset_config
    from ..render import renderer_for
    from ..store import iter_dataset as _iter
    from ..tokens import TokenStore

    iter_dataset = iter_dataset or _iter
    datasets = list(datasets)
    store = TokenStore("qwen3")
    renderers = {ds: renderer_for("chatml_generic", dataset_config(ds)) for ds in datasets}
    index: dict[str, dict[str, list[str]]] = {}
    for ds in datasets:
        cells: dict[str, list[str]] = {}
        for t in iter_dataset(ds, split):
            cells.setdefault(cell_label(t), []).append(t.traj_id)
        index[ds] = cells
        echo(f"{ds}: cells {len(cells)} trajectories {sum(len(v) for v in cells.values())}")
    order = draw_order(index, seed)
    elision = next(
        (c for c in index.get(ELISION_CELL[0], {}) if c.endswith("/" + ELISION_CELL[1])), None
    )

    def load(keys: list[tuple[str, str, str]]) -> dict[tuple[str, str], SessionCalls]:
        want: dict[str, set[str]] = {}
        for ds, _cell, tid in keys:
            want.setdefault(ds, set()).add(tid)
        got: dict[tuple[str, str], SessionCalls] = {}
        for ds, ids in want.items():
            r = renderers[ds]
            for t in iter_dataset(ds, split):
                if t.traj_id not in ids:
                    continue
                calls = sorted(t.calls, key=lambda c: c.idx)
                thunks = [
                    (
                        c.idx,
                        (lambda c=c, t=t, r=r: store.call_ids(r.chunks(t, c))),
                        (lambda c=c, t=t, r=r: output_ids(t, c, r, store)),
                    )
                    for c in calls
                ]
                got[(ds, t.traj_id)] = cut_session(
                    session_id_of(ds, t.traj_id), t.traj_id, ds, cell_label(t), thunks, cut
                )
                if len([k for k in got if k[0] == ds]) == len(ids):
                    break
        return got

    sel = select(order, load, budget, elision)
    lines = [ln for s in sel.sessions for ln in s.lines()]
    bad = [(ln["call_id"], p) for ln in lines for p in validate_line(ln)]
    if bad:
        raise ValueError(f"{len(bad)} invalid lines, first: {bad[0]}")
    n = write_trace(out, lines)
    meta = {
        "schema": SCHEMA,
        "set": "rs1",
        "split": split,
        "seed": seed,
        "cut": cut,
        "token_budget": budget,
        "renderer": "chatml_generic",
        "renderer_options": {ds: renderers[ds].describe() for ds in datasets},
        "tokenizer": "qwen3",
        "tokenizer_sha256": store.sha256,
        "replay_tokenizer_id": TOKENIZER_ID,
        "max_new_tokens": MAX_NEW_TOKENS,
        "timing": "closed",
        "datasets": datasets,
        "calls": n,
        "sessions": len(sel.sessions),
        "prompt_tokens": int(sum(len(ln["prompt_token_ids"]) for ln in lines)),
        "new_prompt_tokens": sel.new_tokens,
        "calls_per_cell": {c: v["calls"] for c, v in cell_summary(sel).items()},
        "cells": cell_summary(sel),
        "elision_rule": sel.elision,
        "redrawn": sel.redrawn,
        "resend_rule": sel.resend,
        "aligned_resend_rule": sel.aligned,
        "session_trajectories": {
            s.session_id: {"dataset": s.dataset, "traj_id": s.traj_id, "cell": s.cell}
            for s in sel.sessions
        },
        "invalid_lines": 0,
    }
    meta_path(out).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


# ---------------------------------------------------------------- sets derived from RS1


def shuffled_sessions(lines: list[dict], seed: int, label: str) -> list[str]:
    ids = list(dict.fromkeys(ln["session_id"] for ln in lines))
    random.Random(f"{seed}:{label}").shuffle(ids)
    return ids


def _by_session(lines: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for ln in lines:
        out.setdefault(ln["session_id"], []).append(ln)
    return out


def recut(lines: list[dict], cut: int) -> list[dict]:
    """Drop every session's calls from its first prompt longer than ``cut``."""
    closed: set[str] = set()
    out = []
    for ln in lines:
        if len(ln["prompt_token_ids"]) > cut:
            closed.add(ln["session_id"])
        if ln["session_id"] not in closed:
            out.append(ln)
    return out


def timing_subset(lines: list[dict], budget: int, seed: int) -> list[dict]:
    """Whole sessions in shuffled order until ``budget`` prompt tokens, in RS1 order."""
    groups = _by_session(lines)
    keep: set[str] = set()
    total = 0
    for sid in shuffled_sessions(lines, seed, "timing"):
        if total >= budget:
            break
        keep.add(sid)
        total += sum(len(ln["prompt_token_ids"]) for ln in groups[sid])
    return [ln for ln in lines if ln["session_id"] in keep]


def rs2_from_rs1(
    lines: list[dict],
    *,
    cut: int,
    gaps: np.ndarray,
    seed: int,
    sessions: int = RS2_SESSIONS,
    concurrency: int = RS2_CONCURRENCY,
) -> tuple[list[dict], dict]:
    """(RS2 lines in arrival order, facts for the meta file); rules in the module docstring."""
    from ..sim.fleet import synthetic_times, working_set

    groups = _by_session(lines)
    rng = np.random.default_rng(seed)
    gaps = np.minimum(np.asarray(gaps, dtype=np.float64), RS2_GAP_CAP_S)
    members: list[tuple[list[dict], np.ndarray, np.ndarray, np.ndarray, int]] = []
    for sid in shuffled_sessions(lines, seed, "rs2"):
        if len(members) == sessions:
            break
        kept = recut(groups[sid], cut)
        if len(kept) < RS2_MIN_CALLS:
            continue
        s = SessionCalls(sid, "", "", "")
        s.prompts = [np.asarray(ln["prompt_token_ids"]) for ln in kept]
        s.outputs = [np.asarray(ln["output_token_ids"]) for ln in kept]
        new = s.new_per_call()
        n_out = [len(o) for o in s.outputs]
        arrive, done = synthetic_times(new, n_out, gaps=gaps, gap_scale=1.0, rng=rng)
        members.append((kept, arrive, done, np.array([p.size for p in s.prompts]), sum(new)))
    if not members:
        raise ValueError("no RS1 session keeps 2 calls at the RS2 cut")
    mean_duration = float(np.mean([d.max() for _, _, d, _, _ in members]))
    starts = np.cumsum(rng.exponential(mean_duration / concurrency, size=len(members)))
    starts -= starts[0]
    rows = [(a + t, d + t, n) for (_, a, d, n, _), t in zip(members, starts, strict=True)]
    w_tokens = working_set(rows)
    span = max(float(d.max()) for _, d, _ in rows)
    new_tokens = sum(m[4] for m in members)
    stretch = max(1.0, new_tokens / RS2_PREFILL_TOKENS_PER_S / (RS2_BUSY_SHARE * span))
    out = [
        {**ln, "arrival_s": round(float(t) * stretch, 6)}
        for (kept, *_), (arrive, _, _) in zip(members, rows, strict=True)
        for ln, t in zip(kept, arrive, strict=True)
    ]
    out.sort(key=lambda ln: ln["arrival_s"])  # stable: equal times keep session and call order
    facts = {
        "cut": cut,
        "seed": seed,
        "sessions": len(members),
        "sessions_wanted": sessions,
        "concurrency": concurrency,
        "calls": len(out),
        "prompt_tokens": int(sum(len(ln["prompt_token_ids"]) for ln in out)),
        "new_prompt_tokens": int(new_tokens),
        "max_prompt_tokens": max(len(ln["prompt_token_ids"]) for ln in out),
        "w_tokens": w_tokens,
        "stretch": stretch,
        "span_s": span * stretch,
        "gap_cap_s": RS2_GAP_CAP_S,
        "prefill_tokens_per_s_assumed": RS2_PREFILL_TOKENS_PER_S,
        "busy_share": RS2_BUSY_SHARE,
    }
    return out, facts


def rs2_cache_limits(w_tokens: float, block_size: int) -> dict[str, int | None]:
    """The three registered cache limits in blocks (cap on unreferenced cached blocks)."""
    w = w_tokens / block_size
    return {"none": None, "0.5W": round(0.5 * w), "0.25W": round(0.25 * w)}


def dev_gaps(iter_dataset=None) -> np.ndarray:
    """Recorded idle gaps between the calls of the dev-split mini-swe-agent sessions."""
    from ..config import dataset_config
    from ..render import renderer_for
    from ..sim.fleet import prepare_session, recorded_gaps
    from ..store import iter_dataset as _iter
    from ..tokens import TokenStore

    store = TokenStore("qwen3")
    r = renderer_for("chatml_generic", dataset_config("mini_v2"))
    it = (iter_dataset or _iter)("mini_v2", "dev")
    return recorded_gaps([prepare_session(t, r, store, [64]) for t in it])


def export_rs2(
    rs1: Path,
    split: str,
    *,
    cut: int,
    seed: int,
    out: Path,
    gaps=None,
    block_size: int = 16,
    sessions: int = RS2_SESSIONS,
) -> dict:
    """Draw RS2 from a written RS1 trace, write it and its meta file, return the meta document."""
    base = json.loads(meta_path(rs1).read_text(encoding="utf-8"))
    if base["split"] != split or base["set"] != "rs1":
        raise ValueError(f"{rs1.name} is not the RS1 trace of the {split} split")
    lines, facts = rs2_from_rs1(
        list(read_jsonl(rs1)),
        cut=cut,
        gaps=dev_gaps() if gaps is None else gaps,
        seed=seed,
        sessions=sessions,
    )
    bad = [(ln["call_id"], p) for ln in lines for p in validate_line(ln, closed=False)]
    if bad:
        raise ValueError(f"{len(bad)} invalid lines, first: {bad[0]}")
    facts["cache_limits_blocks"] = rs2_cache_limits(facts["w_tokens"], block_size)
    facts["block_size"] = block_size
    cells = {s: v["cell"] for s, v in base["session_trajectories"].items()}
    meta = {
        **{k: base[k] for k in ("schema", "split", "renderer", "tokenizer", "tokenizer_sha256")},
        "set": "rs2",
        "seed": seed,
        "cut": cut,
        "timing": "arrival",
        "source_trace": rs1.name,
        "source_sha256": hashlib.sha256(rs1.read_bytes()).hexdigest(),
        "calls": write_trace(out, lines),
        "calls_per_cell": dict(sorted(Counter(cells[ln["session_id"]] for ln in lines).items())),
        "fleet": facts,
        "invalid_lines": 0,
    }
    meta_path(out).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def write_subset(source: Path, name: str, lines: list[dict], out: Path, **facts) -> None:
    """Write ``lines`` of the RS1 trace ``source`` as a set of its own with a short meta file."""
    base = json.loads(meta_path(source).read_text(encoding="utf-8"))
    cells = {s: v["cell"] for s, v in base["session_trajectories"].items()}
    ids = {ln["session_id"] for ln in lines}
    meta = {k: v for k, v in base.items() if k not in ("cells", "session_trajectories")}
    meta |= {
        "set": name,
        "source_trace": source.name,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "calls": write_trace(out, lines),
        "sessions": len(ids),
        "prompt_tokens": int(sum(len(ln["prompt_token_ids"]) for ln in lines)),
        "calls_per_cell": dict(sorted(Counter(cells[ln["session_id"]] for ln in lines).items())),
        "session_trajectories": {s: base["session_trajectories"][s] for s in sorted(ids)},
        **facts,
    }
    meta.pop("new_prompt_tokens", None)
    meta_path(out).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
