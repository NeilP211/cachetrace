"""F7: hit ratio relative to the unbounded cache vs idle TTL, and gap-scale sensitivity.

Reads results/<split>/e6_fleet.json (main: rows from results/main/e6/*.csv); writes
results/<split>/fig/f7_ttl.{pdf,png}. Left: one
line per cell with recorded timing (lru, unbounded capacity, the TTL rows, at the concurrency and
block size where the TTL rows were run). Right: cells with synthetic timing, one line per gap
scale; empty when no such cell was run.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cachetrace import cli  # noqa: E402
from cachetrace.experiments import e6_fleet as e6  # noqa: E402

# Okabe-Ito, cycled
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
PREFIX = "20260217_mini-v2.0.0_"
NO_TTL = 2.0e4  # where the "no TTL" point is drawn on the log axis


def cell_label(cell: dict) -> str:
    """Dataset, scaffold and entry; the scaffold is left out when the entry already names it."""
    entry = cell["entry"].removeprefix(PREFIX)
    if entry.startswith(f"{cell['scaffold']}/"):
        return f"{cell['dataset']} {entry}"
    return f"{cell['dataset']} {cell['scaffold']} {entry}"


def ttl_points(cell: dict, publish: str, gap_scale):
    """Sorted [(ttl, lo, hi)] for one cell; the unbounded row stands for no TTL."""
    pts = []
    rows = [r for r in cell["rows"] if r["gap_scale"] == gap_scale and r["publish"] == publish]
    with_ttl = sorted({(r["concurrency"], r["block_size"]) for r in rows if r["ttl_s"] != "none"})
    if not with_ttl:
        return pts
    for r in rows:
        if r["scope"] != "global" or r["capacity_x"] != "inf" or r["R_rel_ideal_range"] is None:
            continue
        if (r["concurrency"], r["block_size"]) != with_ttl[0]:
            continue
        ttl = NO_TTL if r["ttl_s"] == "none" else float(r["ttl_s"])
        pts.append((ttl, *r["R_rel_ideal_range"]))
    return sorted(pts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--publish", default="done")
    args = ap.parse_args()
    doc = e6.load_result(cli.RESULTS_DIR, args.split)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 7.5), constrained_layout=True)
    recorded = [c for c in doc["cells"] if c["timing"] == "recorded"]
    for i, cell in enumerate(recorded):
        pts = ttl_points(cell, args.publish, None)
        if len(pts) < 2:
            continue
        color = PALETTE[i % len(PALETTE)]
        xs = [p[0] for p in pts]
        ax1.fill_between(xs, [p[1] for p in pts], [p[2] for p in pts], color=color, alpha=0.15)
        ax1.plot(
            xs,
            [(p[1] + p[2]) / 2 for p in pts],
            color=color,
            lw=1,
            marker="o",
            ms=3,
            label=cell_label(cell),
        )
    synthetic = [c for c in doc["cells"] if c["timing"] == "synthetic"]
    for i, cell in enumerate(synthetic):
        scales = sorted({r["gap_scale"] for r in cell["rows"] if r["gap_scale"] is not None})
        for j, g in enumerate(scales):
            pts = ttl_points(cell, args.publish, g)
            if len(pts) < 2:
                continue
            ax2.plot(
                [p[0] for p in pts],
                [(p[1] + p[2]) / 2 for p in pts],
                color=PALETTE[i % len(PALETTE)],
                lw=1,
                marker="os^"[j % 3],
                ms=3,
                label=f"{cell['entry']} gap x{g:g}",
            )
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.set_xlabel("idle TTL (s); rightmost point: no TTL")
        ax.set_ylabel("hit ratio / unbounded")
    ax1.set_title("recorded timing", fontsize=9)
    ax2.set_title("synthetic timing (gap scale)", fontsize=9)
    if not synthetic:
        ax2.text(
            0.5,
            0.5,
            "no synthetic-timing cell in this run",
            ha="center",
            transform=ax2.transAxes,
            fontsize=8,
        )
    for ax in (ax1, ax2):
        if ax.get_legend_handles_labels()[0]:
            ax.legend(
                fontsize=6, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.15)
            )
    fig.suptitle(
        f"split={doc['split']}; publish={args.publish}; lru, unbounded "
        "capacity at the concurrency and B of the TTL rows; band: range over seeds",
        fontsize=7,
        x=0.01,
        ha="left",
    )
    out = cli.RESULTS_DIR / args.split / "fig"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out / f"f7_ttl.{ext}"
        meta = {"CreationDate": None} if ext == "pdf" else {"Software": None}
        fig.savefig(p, dpi=200 if ext == "png" else None, metadata=meta)
        print(f"written: {p.relative_to(cli.RESULTS_DIR.parent)}")


if __name__ == "__main__":
    main()
