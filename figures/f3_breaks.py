"""F3. Lost tokens of prefix breaks by cause per scaffold cell (stacked shares of the lost
tokens), with lost tokens as a share of all prompt tokens in each label.

D3 and D5 are drawn per entry; D2 per harness (its entries pooled) where a harness has more
than one entry. Causes merged into ``unknown`` by configuration are drawn as ``unknown``.
"""

from __future__ import annotations

import argparse
import json

import matplotlib

from cachetrace import cli
from cachetrace.experiments import e2_gap as e2

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito colors; unknown in grey.
COLORS = {
    "metadata_only": "#000000",
    "tools_changed": "#E69F00",
    "system_dynamic": "#56B4E9",
    "history_elided": "#009E73",
    "history_truncated": "#F0E442",
    "compaction": "#0072B2",
    "reasoning_dropped": "#D55E00",
    "retry_or_fork": "#CC79A7",
    "unknown": "#999999",
}


def shown_cells(doc: dict) -> list[dict]:
    pooled = {(c["dataset"], c["scaffold"]) for c in doc["cells"] if c["level"] == "scaffold"}
    out = [
        c
        for c in doc["cells"]
        if c["level"] == "scaffold"
        or (c["level"] == "entry" and (c["dataset"], c["scaffold"]) not in pooled)
    ]
    return sorted(out, key=lambda c: (c["dataset"], c["level"], c["entry"]))


def label(c: dict) -> str:
    s = c["summary"]
    name = e2.cell_name(c)
    if len(name) > 38:
        name = name[:35] + "..."
    share = s["lost_share_of_prompt"]
    lost = "n/a" if share is None else f"{100 * share:.2f}%"
    return f"{c['dataset']} / {name} n={s['trajectories']} lost {lost}"


def plot(doc: dict):
    cells = shown_cells(doc)
    causes = [c for c in doc["causes"] if c not in set(doc["merged_into_unknown"])]
    n = len(cells)
    height = 1.5 + 0.32 * n
    fig, ax = plt.subplots(figsize=(9.5, height))
    fig.subplots_adjust(left=0.42, right=0.98, top=1 - 0.9 / height, bottom=0.75 / height)
    ys = list(range(n))
    left = [0.0] * n
    for cause in causes:
        vals = [c["summary"]["lost_share_by_cause"].get(cause) or 0.0 for c in cells]
        ax.barh(ys, vals, left=left, height=0.7, color=COLORS[cause], label=cause)
        left = [a + b for a, b in zip(left, vals, strict=True)]
    ax.set_yticks(ys, [label(c) for c in cells], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of lost tokens", fontsize=9)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", color="#DEE3E7", lw=0.6)
    ax.set_axisbelow(True)
    fig.legend(
        fontsize=7,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        handlelength=1.2,
    )
    merged = ", ".join(doc["merged_into_unknown"]) or "none"
    fig.text(
        0.01,
        0.2 / height,
        f"{doc['split']} split   |   chatml_generic, input only, breaks within a conversation"
        f"   |   lost = previous prompt tokens - common prefix   |   merged into unknown: "
        f"{merged}",
        fontsize=7,
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "main"), default="dev")
    split = parser.parse_args().split
    try:
        cli.freeze_guard(split)
    except cli.FreezeError as e:
        parser.error(str(e))
    source = cli.RESULTS_DIR / split / "e3_breaks.json"
    doc = json.loads(source.read_text())
    if doc["split"] != split:
        parser.error("E3 split differs from requested split")
    fig = plot(doc)
    out = source.parent / "fig"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        path = out / f"f3_breaks.{ext}"
        meta = {"CreationDate": None} if ext == "pdf" else {"Software": None}
        fig.savefig(path, dpi=180, metadata=meta)
        print(f"written: {path.relative_to(cli.RESULTS_DIR.parent)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
