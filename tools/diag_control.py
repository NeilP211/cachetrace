"""Diagnostic, not pre-registered: why a control cell of E2 is off by more than 1%.

    uv run python tools/diag_control.py

E2 sums every exact call and every call of the append-only reconstruction, and the two can differ
in number. When a run stops on a cost limit, a context limit or an API error, SWE-agent ends its
transcript with an assistant turn that no model call produced ("Exit due to ..."), and the
reconstruction gives that turn a call. This script recomputes the two ratios of each
``cache_control`` cell over the paired calls only, and counts the unpaired calls, their prompt
tokens and how many of them are such closing notes. It was written after the main result was known, it changes no
verdict and no claim reads it. Output: ``results/main/diag_h1b_control.json``.
"""

from __future__ import annotations

import json
import sys

from cachetrace import cli, reconstruct, reuse
from cachetrace.config import dataset_config
from cachetrace.experiments import e2_gap as e2
from cachetrace.render import renderer_for
from cachetrace.store import iter_dataset
from cachetrace.tokens import TokenStore

R = 0.1
EXIT_NOTE = "Exit due to "


def paired_sums(n_exact, best_exact, n_recon, best_recon, matches) -> dict[str, int]:
    """Prompt and cached tokens of both arms over paired calls, and of the unpaired calls.
    ``matches[i]`` is the reconstructed call paired with exact call i, or None."""
    pairs = [(i, k) for i, k in enumerate(matches) if k is not None]
    left = set(range(len(n_recon))) - {k for _, k in pairs}
    return {
        "prompt_exact": sum(n_exact[i] for i, _ in pairs),
        "cached_exact": sum(best_exact[i] for i, _ in pairs),
        "prompt_recon": sum(n_recon[k] for _, k in pairs),
        "cached_recon": sum(best_recon[k] for _, k in pairs),
        "pairs": len(pairs),
        "unpaired_exact_calls": len(n_exact) - len(pairs),
        "unpaired_exact_prompt": sum(n for i, n in enumerate(n_exact) if matches[i] is None),
        "unpaired_recon_calls": len(left),
        "unpaired_recon_prompt": sum(n_recon[k] for k in left),
    }


def ratios(s: dict) -> dict[str, float]:
    ue, ua = s["prompt_exact"] - s["cached_exact"], s["prompt_recon"] - s["cached_recon"]
    return {
        "U_ratio": ue / ua,
        "cost_ratio_r0.1": (ue + R * s["cached_exact"]) / (ua + R * s["cached_recon"]),
        "total_ratio": s["prompt_exact"] / s["prompt_recon"],
    }


def _ends_with_exit_note(recon_t) -> bool:
    out = recon_t.calls[-1].output if recon_t.calls else None
    return out is not None and recon_t.msgs[out].content.startswith(EXIT_NOTE)


def cell_rows(entry_dataset: str, split: str) -> dict[str, list[dict]]:
    store = TokenStore("qwen3", max_entries=10_000)
    prompts = e2.Prompts(store, renderer_for("chatml_generic", dataset_config(entry_dataset)))
    rows: dict[str, list[dict]] = {}
    for t in iter_dataset(entry_dataset, split):
        if list(t.flags.get("history_processors") or []) != e2.CONTROL_PROCESSORS:
            continue
        ids = prompts.calls(t)
        exact = reuse.records_from_ids(t, ids, [None] * len(ids), tokenizer_id=store.tokenizer_id)
        final = reconstruct.final_of(t, [r.thread for r in exact])
        recon_t = reconstruct.append_only_trajectory(t, final)
        rids = prompts.calls(recon_t)
        none = [None] * len(rids)
        recon = reuse.records_from_ids(recon_t, rids, none, tokenizer_id=store.tokenizer_id)
        best = [
            [reuse.cached_tokens(r.lcp_best, r.n_tokens, e2.BLOCK) for r in recs]
            for recs in (exact, recon)
        ]
        row = paired_sums(
            [r.n_tokens for r in exact],
            best[0],
            [r.n_tokens for r in recon],
            best[1],
            reconstruct.match_calls(t, recon_t, final.source_calls),
        )
        row["exit_notes"] = int(_ends_with_exit_note(recon_t))
        rows.setdefault(t.flags["entry"], []).append(row)
    return rows


def main() -> int:
    published = json.loads((cli.RESULTS_DIR / "main" / "e2_gap.json").read_text())
    cells = {}
    for entry, rows in sorted(cell_rows("sweagent", "main").items()):
        s = {k: sum(r[k] for r in rows) for k in rows[0]}
        cell = next(c for c in published["cells"] if c["entry"] == entry)["summary"]
        # The paired and unpaired calls must add up to the published totals.
        for arm in ("exact", "recon"):
            if s[f"prompt_{arm}"] + s[f"unpaired_{arm}_prompt"] != cell[f"prompt_{arm}"]:
                raise ValueError(f"{entry}: {arm} prompt tokens differ from e2_gap.json")
        cells[entry] = {
            "trajectories": len(rows),
            "all_calls": {
                "U_ratio": cell["U_ratio"],
                "cost_ratio_r0.1": cell["cost_ratio"]["0.1"],
                "total_ratio": cell["total_ratio"],
            },
            "paired_calls": ratios(s),
            "sums": s,
        }
        print(entry, json.dumps(cells[entry], indent=1))
    doc = {
        "experiment": "diag_h1b_control",
        "preregistered": False,
        "purpose": "explains the size of the E2 control miss; changes no verdict",
        "split": "main",
        "freeze": cli.freeze_hash(),
        "cells": cells,
    }
    out = cli.RESULTS_DIR / "main" / "diag_h1b_control.json"
    cli.write_compact_json(out, doc)
    print(f"written: {out.relative_to(cli.RESULTS_DIR.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
