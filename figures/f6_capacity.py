"""F6: hit ratio relative to the unbounded cache vs capacity / W, lru and clairvoyant.

Reads results/<split>/e6_fleet.json (main: rows from results/main/e6/*.csv); writes
results/<split>/fig/f6_capacity.{pdf,png}. One
panel per cell (scaffold and model entry) at one concurrency and block size (default: the P4
setting, concurrency 16 and B=64, when the run has it); one line per policy and publish setting;
the band is the range over seeds.
"""

from __future__ import annotations

import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cachetrace import cli  # noqa: E402
from cachetrace.experiments import e6_fleet as e6  # noqa: E402

# Okabe-Ito
POLICY = {"lru": "#0072B2", "clairvoyant": "#D55E00"}
DASH = {"done": "-", "arrive": "--"}
PREFIX = "20260217_mini-v2.0.0_"


def cell_label(cell: dict) -> str:
    """Dataset, scaffold and entry; the scaffold is left out when the entry already names it."""
    entry = cell["entry"].removeprefix(PREFIX)
    if entry.startswith(f"{cell['scaffold']}/"):
        return f"{cell['dataset']} {entry}"
    return f"{cell['dataset']} {cell['scaffold']} {entry}"


def pick(doc: dict, key: str, wanted, preferred):
    """The requested value of a row field, else the preferred one if present, else the smallest."""
    have = sorted({r[key] for c in doc["cells"] for r in c["rows"]})
    if wanted is not None:
        return wanted
    return preferred if preferred in have else (have[0] if have else preferred)


def capacity_rows(cell: dict, conc, block) -> dict:
    """(policy, publish, concurrency, B) -> sorted [(capacity_x, lo, hi)] over finite capacities."""
    lines: dict = {}
    for r in cell["rows"]:
        if r["scope"] != "global" or r["ttl_s"] != "none" or r["capacity_x"] == "inf":
            continue
        if r["gap_scale"] not in (None, 1.0) or r["R_rel_ideal_range"] is None:
            continue
        if r["concurrency"] != conc or r["block_size"] != block:
            continue
        key = (r["policy"], r["publish"], r["concurrency"], r["block_size"])
        lo, hi = r["R_rel_ideal_range"]
        lines.setdefault(key, []).append((float(r["capacity_x"]), lo, hi))
    return {k: sorted(v) for k, v in lines.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--concurrency", type=float, default=None)
    ap.add_argument("--block", type=int, default=None)
    args = ap.parse_args()
    doc = e6.load_result(cli.RESULTS_DIR, args.split)
    conc = pick(doc, "concurrency", args.concurrency, 16)
    block = pick(doc, "block_size", args.block, 64)
    cells = doc["cells"]
    ncol = min(4, len(cells))
    nrow = math.ceil(len(cells) / ncol)
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(3.0 * ncol, 2.4 * nrow), squeeze=False, constrained_layout=True
    )
    configs = set()
    for ax, cell in zip(axes.flat, cells, strict=False):
        for (policy, publish, c, b), pts in capacity_rows(cell, conc, block).items():
            configs.add((c, b))
            xs = [p[0] for p in pts]
            ax.fill_between(
                xs, [p[1] for p in pts], [p[2] for p in pts], color=POLICY[policy], alpha=0.15, lw=0
            )
            ax.plot(
                xs,
                [(p[1] + p[2]) / 2 for p in pts],
                DASH[publish],
                color=POLICY[policy],
                lw=1.2,
                marker="o",
                ms=3,
            )
        ax.set_xscale("log", base=2)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.set_title(cell_label(cell), fontsize=7)
        ax.set_xlabel("capacity / W")
        ax.set_ylabel("hit ratio / unbounded")
    for ax in list(axes.flat)[len(cells) :]:
        ax.axis("off")
    handles = [plt.Line2D([], [], color=c, lw=1.5) for c in POLICY.values()]
    handles += [plt.Line2D([], [], color="black", ls=d, lw=1.2) for d in DASH.values()]
    labels = list(POLICY) + [f"publish={p}" for p in DASH]
    configs_text = ", ".join(f"concurrency {c:g} B={b}" for c, b in sorted(configs))
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=4,
        fontsize=8,
        frameon=False,
        title=f"split={doc['split']}; {configs_text}; band: range over seeds",
        title_fontsize=7,
    )
    out = cli.RESULTS_DIR / args.split / "fig"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out / f"f6_capacity.{ext}"
        meta = {"CreationDate": None} if ext == "pdf" else {"Software": None}
        fig.savefig(p, dpi=150 if ext == "png" else None, metadata=meta)
        print(f"written: {p.relative_to(cli.RESULTS_DIR.parent)}")


if __name__ == "__main__":
    main()
