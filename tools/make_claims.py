"""Claims of the results pack and the freeze check.

``--check`` exits 0 only if every entry of ``paper/claims.yaml`` resolves: its evidence file is
a JSON file under ``results/main/``, its pointer names a number in it, its optional ``ci``
pointer names a pair of numbers, and its text template formats with them (``{value}``, ``{lo}``,
``{hi}``). Evidence flagged provisional, simulated or invalid is refused. Hypotheses H1 to H5 each
need at least one claim. The optional ``verdicts`` list states the outcome of each hypothesis; its
``checks`` (``<claim id> <op> <number>``, with ``.lo`` or ``.hi`` for an interval end) must hold
for the resolved numbers, so a verdict cannot drift from its evidence. The optional ``followups``
list states the outcome of each follow-up run after the registered results were known, with checks
of its own. Follow-up numbers stay apart: evidence that marks itself as a follow-up needs
``.followup.`` in the claim id and a text that starts with "Follow-up, ", and no verdict or headline
slot may use such a number. Pointers are JSON pointers (RFC 6901) with one extension: a segment
``[key=value,...]`` selects the single list element whose fields have those values.

``--check-freeze`` exits 0 only if
- ``results/FREEZE`` names the commit of the tag ``prereg-freeze``,
- that tag holds no file under ``results/main/``,
- every file under ``src/cachetrace`` and ``config`` is unchanged since the tag (committed or
  not, new files included) or is named in a complete entry of ``docs/deviations.md`` (files,
  reason, before, after); ``src/cachetrace/engines/`` and ``experiments/e7_replay.py`` are exempt
  because the engine check may adapt to an engine (section 7.1 of the plan),
- every ``results/main/*.json`` has ``"split": "main"`` and the freeze hash.

``--write`` runs ``--check`` and then writes ``paper/claims.md``.

Usage: uv run python tools/make_claims.py [--check] [--check-freeze] [--write] [--repo PATH]
"""

from __future__ import annotations

import argparse
import json
import operator
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TAG = "prereg-freeze"
FROZEN = ("src/cachetrace", "config")
EXEMPT = ("src/cachetrace/engines/", "src/cachetrace/experiments/e7_replay.py")
FIELDS = ("files", "reason", "before", "after")
CLAIM_FIELDS = ("id", "hypothesis", "text", "evidence", "pointer")
REQUIRED_HYPOTHESES = ("H1", "H2", "H3", "H4", "H5")
FOLLOWUP = ".followup."


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout


def changed_since_tag(repo: Path) -> list[str]:
    """Frozen paths that differ from the tag in the working tree, new untracked files included."""
    tracked = _git(repo, "diff", "--name-only", TAG, "--", *FROZEN).split()
    new = _git(repo, "ls-files", "--others", "--exclude-standard", "--", *FROZEN).split()
    return sorted(p for p in set(tracked) | set(new) if not p.startswith(EXEMPT))


def deviation_entries(text: str) -> list[dict]:
    """Entries are '## ' sections with '- Files:', '- Reason:', '- Before:', '- After:' lines."""
    entries = []
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        title, _, body = block.partition("\n")
        entry = {"title": title.strip()}
        for line in body.splitlines():
            m = re.match(r"^- (Files|Reason|Before|After):\s*(.*)$", line.strip())
            if m:
                entry[m.group(1).lower()] = m.group(2).strip()
        entry["paths"] = re.findall(r"`([^`]+)`", entry.get("files", ""))
        entries.append(entry)
    return entries


def check_freeze(repo: Path) -> list[str]:
    problems = []
    freeze_file = repo / "results" / "FREEZE"
    try:
        tagged = _git(repo, "rev-list", "-n1", TAG).strip()
    except subprocess.CalledProcessError:
        return [f"tag {TAG} does not exist"]
    if not freeze_file.exists():
        problems.append("results/FREEZE does not exist")
    elif freeze_file.read_text().strip() != tagged:
        problems.append(f"results/FREEZE does not name the commit of {TAG} ({tagged})")
    in_tag = [p for p in _git(repo, "ls-tree", "-r", TAG, "--name-only").split()]
    leaked = [p for p in in_tag if p.startswith("results/main/")]
    if leaked:
        problems.append(f"{TAG} holds main-split results: {leaked[:5]}")
    dev_path = repo / "docs" / "deviations.md"
    entries = deviation_entries(dev_path.read_text()) if dev_path.exists() else []
    covered = {}
    for e in entries:
        missing = [f for f in FIELDS if not e.get(f)]
        if missing:
            problems.append(f"deviation '{e['title']}' lacks {', '.join(missing)}")
            continue
        for p in e["paths"]:
            covered[p] = e["title"]
    for p in changed_since_tag(repo):
        if p not in covered:
            problems.append(f"{p} changed since {TAG} and is not named in docs/deviations.md")
    main = repo / "results" / "main"
    for path in sorted(main.glob("*.json")) if main.exists() else []:
        doc = json.loads(path.read_text())
        if doc.get("split") != "main":
            problems.append(f"{path.relative_to(repo)}: split is not main")
        if doc.get("freeze") != tagged:
            problems.append(f"{path.relative_to(repo)}: freeze hash is not {tagged}")
    return problems


def resolve(doc, pointer: str):
    """The value at a JSON pointer, with ``[key=value,...]`` segments selecting list elements."""
    if not pointer.startswith("/"):
        raise KeyError(f"pointer must start with /: {pointer}")
    node = doc
    for raw in pointer[1:].split("/"):
        seg = raw.replace("~1", "/").replace("~0", "~")
        m = re.fullmatch(r"\[(.+)\]", seg)
        if m:
            if not isinstance(node, list):
                raise KeyError(f"selector {seg} on a non-list")
            want = dict(part.split("=", 1) for part in m.group(1).split(","))
            hits = [x for x in node if all(str(x.get(k)) == v for k, v in want.items())]
            if len(hits) != 1:
                raise KeyError(f"selector {seg} matches {len(hits)} elements")
            node = hits[0]
        elif isinstance(node, list):
            node = node[int(seg)]
        elif isinstance(node, dict) and seg in node:
            node = node[seg]
        else:
            raise KeyError(f"no {seg!r} in {pointer}")
    return node


def _number(x) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool)


def load_claims(repo: Path) -> dict | None:
    import yaml

    path = repo / "paper" / "claims.yaml"
    return (yaml.safe_load(path.read_text()) or {}) if path.exists() else None


def resolve_claims(repo: Path, claims: list[dict]) -> tuple[list[str], list[dict]]:
    """(problems, resolved claims); a resolved claim has its ``value``, ``ci`` and final text."""
    problems, rows, seen, docs = [], [], set(), {}
    for i, c in enumerate(claims):
        name = c.get("id", f"#{i}")
        missing = [f for f in CLAIM_FIELDS if not c.get(f)]
        if missing:
            problems.append(f"claim {name}: lacks {', '.join(missing)}")
            continue
        if name in seen:
            problems.append(f"claim {name}: duplicate id")
        seen.add(name)
        ev = c["evidence"]
        if not (ev.startswith("results/main/") and ev.endswith(".json")):
            problems.append(f"claim {name}: evidence {ev} is not a JSON file under results/main/")
            continue
        if ev not in docs:
            try:
                docs[ev] = json.loads((repo / ev).read_text())
            except (OSError, ValueError) as e:
                problems.append(f"claim {name}: cannot read {ev}: {e}")
                continue
        flags = [k for k in ("provisional", "simulated") if docs[ev].get(k)]
        flags += ["invalid"] if docs[ev].get("valid") is False else []
        if flags:
            problems.append(f"claim {name}: {ev} is {', '.join(flags)}")
            continue
        if docs[ev].get("follow_up") or docs[ev].get("followup"):
            if FOLLOWUP not in name:
                problems.append(f"claim {name}: a follow-up number needs {FOLLOWUP} in its id")
            if not c["text"].startswith("Follow-up, "):
                problems.append(f"claim {name}: its text must start with 'Follow-up, '")
        elif FOLLOWUP in name:
            problems.append(f"claim {name}: {ev} is not a follow-up result")
        try:
            value = resolve(docs[ev], c["pointer"])
            ci = resolve(docs[ev], c["ci"]) if c.get("ci") else None
        except (KeyError, IndexError, ValueError) as e:
            problems.append(f"claim {name}: {e}")
            continue
        if not _number(value):
            problems.append(f"claim {name}: {c['pointer']} is not a number ({value!r})")
            continue
        fields = {"value": value}
        if c.get("ci"):
            if not (isinstance(ci, list) and len(ci) == 2 and all(_number(x) for x in ci)):
                problems.append(f"claim {name}: {c['ci']} is not a pair of numbers ({ci!r})")
                continue
            fields.update(lo=ci[0], hi=ci[1])
        try:
            text = c["text"].format(**fields)
        except (KeyError, ValueError, IndexError) as e:
            problems.append(f"claim {name}: text does not format: {e}")
            continue
        rows.append({**c, "text": text, "value": value, "ci_pointer": c.get("ci"), "ci": ci})
    have = {c.get("hypothesis") for c in claims}
    for h in REQUIRED_HYPOTHESES:
        if h not in have:
            problems.append(f"no claim for {h}")
    return problems, rows


def values_of(rows: list[dict]) -> dict[str, float]:
    out = {}
    for r in rows:
        out[r["id"]] = r["value"]
        if r["ci"]:
            out[f"{r['id']}.lo"], out[f"{r['id']}.hi"] = r["ci"]
    return out


def fill(text: str, values: dict) -> str:
    """Replace ``{name}`` and ``{name:format}`` by numbers; names may hold dots."""

    def one(m: re.Match) -> str:
        if m.group(1) not in values:
            raise KeyError(f"no number named {m.group(1)}")
        return format(values[m.group(1)], m.group(2) or "")

    return re.sub(r"\{([^{}:]+)(?::([^{}]*))?\}", one, text)


OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq}


def check_verdicts(
    verdicts: list[dict], values: dict[str, float], what: str = "verdict"
) -> list[str]:
    problems = []
    for v in verdicts:
        for check in v["checks"]:
            name, op, bound = check.rsplit(" ", 2)
            if name not in values:
                problems.append(f"{what} {v['hypothesis']}: no claim {name}")
            elif not OPS[op](values[name], float(bound)):
                problems.append(f"{what} {v['hypothesis']}: {check} does not hold ({values[name]})")
    return problems


def check_separation(doc: dict) -> list[str]:
    """Verdicts and headline slots of the registered study that use a follow-up number."""
    parts = [
        (f"verdict {v['hypothesis']}", " ".join([v["result"], v["reason"], *v["checks"]]))
        for v in doc.get("verdicts") or []
    ]
    parts += [(f"slot {h['slot']}", h["number"]) for h in doc.get("headline") or []]
    return [
        f"{where} uses the follow-up number {name}"
        for where, text in parts
        for name in re.findall(r"[\w.-]+", text)
        if FOLLOWUP in name
    ]


def check_claims(repo: Path) -> tuple[list[str], list[str]]:
    """(problems, rendered lines) for every claim and verdict of paper/claims.yaml."""
    doc = load_claims(repo)
    if doc is None:
        return ["paper/claims.yaml does not exist"], []
    problems, rows = resolve_claims(repo, doc.get("claims") or [])
    problems += check_verdicts(doc.get("verdicts") or [], values_of(rows))
    problems += check_verdicts(doc.get("followups") or [], values_of(rows), "follow-up to")
    problems += check_separation(doc)
    return problems, [f"{r['id']} [{r['hypothesis']}] {r['text']} ({r['evidence']})" for r in rows]


def render_claims(repo: Path) -> str:
    """``paper/claims.md``: verdicts, headline slots and one bullet per claim of the registered
    study, then the follow-ups the same way."""
    doc = load_claims(repo)
    _, rows = resolve_claims(repo, doc["claims"])
    values = values_of(rows)
    out = [
        "# Claim outline",
        "",
        "Generated by `tools/make_claims.py --write` from `paper/claims.yaml` and the files under "
        "`results/main/`. Do not edit by hand.",
        "",
        "Notes for writing, not prose. Every number is from the main split. A bullet gives the "
        "claim id, the number, the evidence file with the JSON pointer inside it, the registered "
        "criterion it is scored against and what the main split says about it. Definitions are "
        "in `docs/preregistration.md`. Follow-ups, run after the registered results were known, "
        "are in the last sections. They change no verdict, and no verdict or headline slot uses "
        "one of their numbers.",
        "",
        "## Verdicts",
        "",
        "| Hypothesis | Role | Verdict | Why |",
        "|---|---|---|---|",
    ]
    for v in doc["verdicts"]:
        cells = (v["hypothesis"], v["role"], f"**{v['status']}**", fill(v["reason"], values))
        out.append("| " + " | ".join(" ".join(c.split()) for c in cells) + " |")
    out += ["", "## Headline slots", "", "| Slot | Number | Use |", "|---|---|---|"]
    for h in doc["headline"]:
        cells = (h["slot"], fill(h["number"], values), h["use"])
        out.append("| " + " | ".join(" ".join(c.split()) for c in cells) + " |")
    sections = [(v["hypothesis"], v["hypothesis"], v["status"], False) for v in doc["verdicts"]]
    sections += [
        (f"Follow-up to {f['hypothesis']}", f["hypothesis"], f["outcome"], True)
        for f in doc["followups"]
    ]
    for k, (title, hypothesis, status, apart) in enumerate(sections):
        if k == len(doc["verdicts"]):
            out += [
                "",
                "## Follow-ups",
                "",
                "Each design was committed before its first number. The registered verdicts above "
                "stand.",
                "",
                "| Follow-up to | Design | Outcome | Why |",
                "|---|---|---|---|",
            ]
            for f in doc["followups"]:
                why = " ".join(fill(f["reason"], values).split())
                out.append(f"| {f['hypothesis']} | `{f['design']}` | **{f['outcome']}** | {why} |")
        out += ["", f"## {title}: {status}", ""]
        for r in rows:
            if r["hypothesis"] != hypothesis or (FOLLOWUP in r["id"]) != apart:
                continue
            line = f"- **{r['id']}** {r['text']}. Evidence: `{r['evidence']}#{r['pointer']}`."
            if r.get("preregistered"):
                line += f" Registered: {r['preregistered'].rstrip('.')}."
            if r.get("note"):
                line += f" Note: {r['note'].rstrip('.')}."
            out.append(line)
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="resolve every claim")
    ap.add_argument("--check-freeze", action="store_true")
    ap.add_argument("--write", action="store_true", help="check, then write paper/claims.md")
    ap.add_argument("--repo", type=Path, default=REPO)
    args = ap.parse_args(argv)
    if not (args.check or args.check_freeze or args.write):
        ap.error("nothing to do: pass --check, --check-freeze or --write")
    failed = False
    if args.check or args.write:
        problems, lines = check_claims(args.repo)
        for line in lines if args.check else []:
            print(f"claim: {line}")
        for p in problems:
            print(f"claims check: {p}")
        verdict = "ok" if not problems else "FAILED"
        print(f"claims check: {verdict} ({len(lines)} claims resolved, {len(problems)} problems)")
        failed |= bool(problems)
        if args.write and not problems:
            (args.repo / "paper" / "claims.md").write_text(render_claims(args.repo))
            print("written: paper/claims.md")
    if args.check_freeze:
        problems = check_freeze(args.repo)
        for p in problems:
            print(f"freeze check: {p}")
        changed = changed_since_tag(args.repo) if not problems else []
        print(f"freeze check: {'ok' if not problems else 'FAILED'} ({len(changed)} changed files)")
        failed |= bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
