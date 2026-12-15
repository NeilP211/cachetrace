"""F5: delivered share of the reusable prefix per model entry, and lost tokens by cause.

Reads results/<split>/e5_provider.json; writes results/<split>/fig/f5_provider.{pdf,png}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# Okabe-Ito
COLORS = {
    "below_min": "#E69F00",
    "ttl": "#56B4E9",
    "route_change": "#009E73",
    "rounding": "#F0E442",
    "stale_prefix": "#0072B2",
    "full_miss": "#D55E00",
    "partial_other": "#CC79A7",
}
PREFIX = "20260217_mini-v2.0.0_"


def short(entry: str) -> str:
    return entry.removeprefix(PREFIX)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()
    src = ROOT / "results" / args.split / "e5_provider.json"
    doc = json.loads(src.read_text())
    entries = doc["entries"]
    names = sorted(entries, key=lambda e: (not entries[e]["explicit_breakpoints"], short(e)))
    y = list(range(len(names)))[::-1]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10, 0.42 * len(names) + 1.6), sharey=True, constrained_layout=True
    )
    for yi, e in zip(y, names, strict=True):
        s = entries[e]
        d = s["delivery_all"]
        v, ci = d["value"], d["ci95"]
        filled = s["profile"]["label"] == "documented"
        color = "#999999" if s["usage_unreliable"] else "#000000"
        if ci:
            ax1.plot(ci, [yi, yi], color=color, lw=1.5)
        ax1.plot(
            [v],
            [yi],
            marker="o",
            ms=6,
            color=color,
            markerfacecolor=color if filled else "white",
            linestyle="none",
        )
        left = 0.0
        for c, col in COLORS.items():
            share = s["lost_share"][c] or 0.0
            ax2.barh(yi, share, left=left, color=col, edgecolor="none", height=0.7)
            left += share
    ax1.set_yticks(y)
    ax1.set_yticklabels(
        [short(e) + (" (unreliable)" if entries[e]["usage_unreliable"] else "") for e in names]
    )
    ax1.set_xlabel("delivered / reusable prefix (provider tokens), 95% CI")
    ax1.set_xlim(0, 1.05)
    ax1.grid(axis="x", alpha=0.3)
    ax2.set_xlabel("share of lost tokens by cause")
    ax2.set_xlim(0, 1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()]
    ax2.legend(
        handles,
        list(COLORS),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=4,
        fontsize=8,
        frameon=False,
    )
    fig.text(
        0.01,
        0.005,
        f"split={doc['split']}; filled marker: profile fully documented; grey: usage_unreliable",
        fontsize=7,
    )
    out = ROOT / "results" / args.split / "fig"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out / f"f5_provider.{ext}"
        meta = {"CreationDate": None} if ext == "pdf" else {"Software": None}
        fig.savefig(p, dpi=200 if ext == "png" else None, metadata=meta)
        print(f"written: {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
