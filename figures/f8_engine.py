"""F8. Engine replay: prefill tokens the engine ran against the prediction, call by call, and
TTFT against prefill tokens with the line fitted on one half of the sessions, drawn on the held-out
half (the warmup session is left out).

Reads ``results/<split>/e7_replay.json`` (the quiet run, both engines) or, with ``--engine``, one
replay in ``e7_replay_<engine>.json``. The footer carries the result's flags: SIMULATED, INVALID or
PROVISIONAL (timing on a shared machine).
"""

from __future__ import annotations

import argparse
import json

import matplotlib

from cachetrace import cli
from cachetrace.experiments.e7_replay import result_flags

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"


def draw_counts(ax, engine: str, pc: dict, tc: dict) -> None:
    x, y = pc["prefill_predicted"], pc["prefill_engine"]
    hi = max(max(x, default=1), max(y, default=1))
    ax.plot([0, hi], [0, hi], color="#999999", lw=0.8, zorder=1)
    ax.scatter(x, y, s=6, color=BLUE, alpha=0.6, lw=0, zorder=2)
    ax.set_xlabel("predicted prefill tokens per call", fontsize=9)
    ax.set_ylabel(f"prefill tokens run by {engine}", fontsize=9)
    ax.text(
        0.03,
        0.95,
        f"calls {tc['calls']}, exact {tc['exact_matches']}, mismatches {tc['mismatches']}",
        transform=ax.transAxes,
        fontsize=8,
        va="top",
    )


def draw_ttft(ax, prefill, ttft, heldout, warmup, fit: dict | None, ylabel: str) -> None:
    points = {0: [], 1: []}
    for p, t, h, w in zip(prefill, ttft, heldout, warmup, strict=True):
        if not w and t is not None:
            points[h].append((p, t))
    for half, size, color, label in (
        (0, 5, "#BBBBBB", "fit half"),
        (1, 6, ORANGE, "held-out half"),
    ):
        if points[half]:
            ax.scatter(*zip(*points[half], strict=True), s=size, color=color, lw=0, label=label)
    if fit is not None:
        f = fit["prefill"]
        xs = [0, max(prefill)]
        ax.plot(
            xs,
            [f["a_s"] + f["b_s_per_token"] * v for v in xs],
            color=GREEN,
            lw=1.2,
            label="ttft = a + b * prefill",
        )
        ax.text(
            0.03,
            0.95,
            f"held-out R^2 {f['r2_heldout']:.3f}, MAPE {f['mape_heldout']:.3f}; prompt-length "
            f"baseline R^2 {fit['baseline_prompt']['r2_heldout']:.3f}",
            transform=ax.transAxes,
            fontsize=7,
            va="top",
        )
    ax.set_xlabel("prefill tokens run", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.legend(fontsize=7, loc="lower right", frameon=False)


def finish(fig, axes, note: str):
    for ax in axes:
        ax.tick_params(labelsize=8)
        ax.grid(color="#DEE3E7", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(top=1.12 * ax.get_ylim()[1])  # room for the text line
    fig.text(0.01, 0.015, note, fontsize=7)
    return fig


def plot(doc: dict):
    """One engine run (``e7_replay_<engine>.json``)."""
    pc, fit = doc["per_call"], doc["timing_fit"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.2, wspace=0.28)
    draw_counts(ax1, doc["engine"], pc, doc["token_check"])
    draw_ttft(
        ax2,
        pc["prefill_engine"],
        pc["ttft_s"],
        pc["heldout"],
        pc["warmup"],
        fit if fit.get("available") else None,
        "TTFT (s)",
    )
    m = doc["trace_meta"]
    return finish(
        fig,
        (ax1, ax2),
        f"{doc['split']} split   |   {m['set']} cut {m['cut']} budget {m['token_budget']}   |   "
        f"closed loop, concurrency 1   |   {' '.join(result_flags(doc))}",
    )


def plot_quiet(doc: dict):
    """Both engines of the quiet run (``e7_replay.json``): token counts on RS1, and TTFT of the
    cache-on runs of the timing subset (median of the repetitions)."""
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.8))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.97, bottom=0.1, wspace=0.28, hspace=0.28)
    for (ax1, ax2), (engine, e) in zip(axes, doc["engines"].items(), strict=True):
        draw_counts(ax1, engine, e["per_call"], e["token_check"])
        t = e["timing"]
        pc = t["per_call"]
        draw_ttft(
            ax2,
            pc["prefill"],
            pc["ttft_on_s"],
            pc["heldout"],
            pc["warmup"],
            t["fits"]["cache_on"],
            f"TTFT, {engine} (s), median of {t['repetitions']}",
        )
    m = doc["sets"]["rs1"]
    power = ", ".join(
        f"{engine} {e['timing'].get('power') or 'not recorded'}"
        for engine, e in doc["engines"].items()
    )
    return finish(
        fig,
        axes.flat,
        "   |   ".join(
            [
                f"{doc['split']} split",
                f"rs1 cut {m['cut']}",
                "closed loop, concurrency 1",
                f"power during the timed runs: {power}",
                *result_flags(doc),
            ]
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "main"), default="dev")
    parser.add_argument(
        "--engine", default="", help="one engine's replay; default: the quiet run of both"
    )
    args = parser.parse_args()
    try:
        cli.freeze_guard(args.split)
    except cli.FreezeError as e:
        parser.error(str(e))
    name = f"e7_replay_{args.engine}" if args.engine else "e7_replay"
    source = cli.RESULTS_DIR / args.split / f"{name}.json"
    doc = json.loads(source.read_text())
    if doc["split"] != args.split:
        parser.error("E7 split differs from requested split")
    fig = plot(doc) if args.engine else plot_quiet(doc)
    out = source.parent / "fig"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        path = out / f"f8_engine.{ext}"
        meta = {"CreationDate": None} if ext == "pdf" else {"Software": None}
        fig.savefig(path, dpi=180, metadata=meta)
        print(f"written: {path.relative_to(cli.RESULTS_DIR.parent)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
