"""The demo page and the first line of the README, from the committed results.

Writes ``demo/index.html`` (``demo/template.html`` with every ``{{name}}`` filled in) and the
``hook`` block of ``README.md``. The page is one file that loads nothing. Numbers come from
``results/main/`` and ``paper/claims.yaml`` only; a digit typed into the template is an error.

The call-by-call runs are the timed replays of ``e7_replay.json``. That file lists prompt and
computed tokens per call but not where a session ends, so sessions are split where a prompt is
shorter than the one before it (every timed session only grows), and each takes the dataset cell
with the same number of calls. The counts must fit in exactly one way or the build stops.

``--check`` writes nothing and exits 1 if the page or the README differs from the results.
``--serve`` checks and then serves the page on this machine only.

Usage: uv run python tools/make_demo.py [--check | --serve] [--port N] [--repo PATH]
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import re
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_claims  # noqa: E402
import make_tables  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ELISION = "20250511_sweagent_lm_32b"
HOOK = (
    "AI agents resend their whole history at every call. Hosted caches served {explicit_share} of "
    "the repeated tokens for models where the agent marks what to cache, and {other_share} for the "
    "rest."
)


def _load(repo: Path, name: str) -> dict:
    return json.loads((repo / "results" / "main" / f"{name}.json").read_text())


def _model(entry: str) -> str:
    """The entry name without its upload date and harness version."""
    return re.sub(r"^\d{8}_(mini-v[\d.]+_)?", "", entry)


def sessions(e7: dict) -> list[dict]:
    """The timed sessions in replay order: harness, model, warmup, and
    ``[prompt, computed, ttft on, ttft off]`` per call."""
    p = e7["engines"]["mlx"]["timing"]["per_call"]
    keys = ("prompt", "prefill", "ttft_on_s", "ttft_off_s", "warmup")
    runs: list[dict] = []
    for prompt, *rest, warm in zip(*(p[k] for k in keys), strict=True):
        if not runs or prompt < runs[-1]["calls"][-1][0]:
            runs.append({"warmup": warm, "calls": []})
        runs[-1]["calls"].append([prompt, *rest])
    timing = e7["sets"]["timing"]
    if len(runs) != timing["sessions"]:
        raise ValueError(f"{len(runs)} sessions found, {timing['sessions']} recorded")

    # With one session more than there are cells, the two sessions whose counts no cell has must
    # share the one cell left over, so the match is unique. Anything less clear is an error.
    cells = {n: name for name, n in timing["calls_per_cell"].items()}
    counts = [len(r["calls"]) for r in runs]
    alone = [n for n in counts if n in cells]
    shared = [n for n in counts if n not in cells]
    rest = set(cells) - set(alone)
    if (
        len(cells) != len(timing["calls_per_cell"])
        or len(alone) != len(set(alone))
        or len(rest) > 1
        or len(shared) > 2
        or sum(rest) != sum(shared)
    ):
        raise ValueError(f"sessions of {counts} calls do not fit the cells {sorted(cells)}")
    for r, n in zip(runs, counts, strict=True):
        r["cell"] = cells[n] if n in cells else cells[min(rest)]
    for r in runs:
        parts = r.pop("cell").split("/")
        r["harness"], r["model"] = parts[1], _model(parts[-1])
    return runs


def page_data(repo: Path = ROOT) -> dict:
    """What the script on the page draws: every timed run but the engine warm-up, longest first."""
    e7 = _load(repo, "e7_replay")
    cut = e7["settings"]["cut"]
    runs = [r for r in sessions(e7) if not r.pop("warmup")]
    runs.sort(key=lambda r: -len(r["calls"]))
    return {"cut": cut, "ticks": [cut * k // 4 for k in range(5)], "runs": runs}


def _bar(served: float, computed: float) -> str:
    return (
        f'<div class="bar"><i style="width:{100 * served:.3f}%"></i>'
        f'<i style="width:{100 * computed:.3f}%"></i></div>'
    )


def _entry_rows(e5: dict, explicit: bool) -> str:
    rows = []
    for name, e in sorted(e5["entries"].items(), key=lambda kv: -kv[1]["delivery_all"]["value"]):
        if e["explicit_breakpoints"] != explicit:
            continue
        d = e["delivery_all"]
        star = " *" if name in e5["group_contrast"]["excluded_unreliable"] else ""
        lo, hi = (100 * x for x in d["ci95"])
        rows.append(
            f"<li><span>{html.escape(_model(name))}{star}</span>"
            f"{_bar(d['value'], 1 - d['value'])}"
            f"<em><strong>{d['value']:.2%}</strong>[{lo:.2f}, {hi:.2f}]</em></li>"
        )
    return "\n".join(rows)


def facts(repo: Path = ROOT) -> dict[str, str]:
    """Every value on the page, formatted, by its name in the template."""
    e2, e5, e7 = (_load(repo, n) for n in ("e2_gap", "e5_provider", "e7_replay"))
    doc = make_claims.load_claims(repo)
    claims = make_claims.values_of(make_claims.resolve_claims(repo, doc["claims"])[1])
    group = e5["group_contrast"]
    gap = next(c["summary"] for c in e2["cells"] if c["entry"] == ELISION)
    engine = e7["engines"]["mlx"]
    logo = (repo / "demo" / "logo.svg").read_text().strip()
    mark = re.sub(r"<g fill=\"none\".*</g>", "", logo, flags=re.S)
    mark = mark.replace(re.search(r'viewBox="[^"]*"', logo)[0], 'viewBox="-2 0 92 92"')

    out = {
        "explicit_share": f"{group['delivery_explicit']:.1%}",
        "other_share": f"{group['delivery_other']:.1%}",
        "tasks": f"{group['tasks']:,}",
        "ci": next(k for k in group if "_ci" in k).split("_ci")[1] + "%",
        "explicit_rows": _entry_rows(e5, True),
        "other_rows": _entry_rows(e5, False),
        "engine": f"{engine['summary']['engine']} {engine['summary']['mlx_lm_version']}",
        "model": engine["summary"]["model_dir_name"],
        "chip": e7["engines"]["slipstream"]["summary"]["hardware"]["chip"],
        "power": engine["timing"]["power"],
        "reps": str(engine["timing"]["repetitions"]),
        "cut": f"{e7['settings']['cut']:,}",
        "elision_runs": f"{gap['trajectories']:,}",
        "elision_calls": f"{gap['counts']['matched']:,}",
        "break_calls": f"{gap['counts']['break_calls']:,}",
        "gap_status": next(v["status"] for v in doc["verdicts"] if v["hypothesis"] == "H1"),
        "tolerance": f"{e2['control']['tolerance']:.0%}",
        "control": f"{claims['H1b.kimi.cost_ratio_r0.1']:.4f}",
        "verdict_rows": "\n".join(
            f"<li><span>{v['hypothesis']}</span><span>{html.escape(v['question'])}</span>"
            f"<strong>{html.escape(v['status'])}</strong></li>"
            for v in doc["verdicts"]
        ),
        "followup_rows": "\n".join(
            f"<li><span>{f['hypothesis']}</span><span>{html.escape(f['question'])}"
            f"<small>{html.escape(make_claims.fill(f['result'], claims))}</small></span>"
            f"<strong>{html.escape(f['outcome'])}</strong></li>"
            for f in doc["followups"]
        ),
        "logo": logo,
        "icon": "data:image/svg+xml;base64," + base64.b64encode(mark.encode()).decode(),
        "data": json.dumps(page_data(repo), separators=(",", ":")),
    }
    for kind in ("exact", "recon"):
        sent, new = gap[f"prompt_{kind}"], gap[f"U_{kind}"]
        out[f"{kind}_sent"] = f"{sent / 1e6:.1f}"
        out[f"{kind}_new"] = f"{new / 1e6:.1f}"
        out[f"{kind}_bar"] = _bar((sent - new) / gap["prompt_recon"], new / gap["prompt_recon"])
    out["hook"] = HOOK.format(**out)
    return out


def typed_numbers(template: str) -> list[str]:
    """Numbers written by hand into the visible text or a script string of the template."""
    text = re.sub(r"\{\{\w+\}\}", " ", template)
    scripts = " ".join(re.findall(r"<script>(.*?)</script>", text, flags=re.S))
    text = re.sub(r"<(script|style)>.*?</\1>", " ", text, flags=re.S)
    visible = re.sub(r"<[^>]*>", " ", text) + " ".join(re.findall(r'"[^"\n]*"', scripts))
    return re.findall(r"\d[\d.,]*\d|\d", visible)


def render(template: str, values: dict[str, str]) -> str:
    names = set(re.findall(r"\{\{(\w+)\}\}", template))
    if names != set(values):
        raise ValueError(f"template and facts differ: {sorted(names ^ set(values))}")
    return re.sub(r"\{\{(\w+)\}\}", lambda m: values[m[1]], template)


def build(repo: Path = ROOT) -> dict[Path, str]:
    """The text of each file this tool writes."""
    template = (repo / "demo" / "template.html").read_text()
    if typed := typed_numbers(template):
        raise ValueError(f"numbers typed into demo/template.html: {typed}")
    values = facts(repo)
    readme = repo / "README.md"
    hook = {"hook": f"**{values['hook']}**"}
    return {
        repo / "demo" / "index.html": render(template, values),
        readme: make_tables.fill_readme(readme.read_text(), hook),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build, check or serve the demo page.")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--repo", type=Path, default=ROOT)
    args = ap.parse_args(argv)
    files = build(args.repo)
    if not (args.check or args.serve):
        for path, text in files.items():
            path.write_text(text)
            print(f"written: {path.relative_to(args.repo)}")
        return 0
    stale = [p for p, text in files.items() if not p.exists() or p.read_text() != text]
    for p in stale:
        print(f"{p.relative_to(args.repo)} differs from the results")
    print(f"demo check: {'FAILED' if stale else 'ok'} ({len(files)} files)")
    if stale or args.check:
        return 1 if stale else 0
    handler = partial(SimpleHTTPRequestHandler, directory=str(args.repo / "demo"))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"demo: http://127.0.0.1:{args.port}/ (ctrl-c stops it)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
