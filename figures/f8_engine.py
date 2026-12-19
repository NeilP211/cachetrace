"""F8. Engine replay: prefill tokens the engine ran against the prediction, call by call, and
TTFT against prefill tokens with the line fitted on one half of the sessions, drawn on the held-out
half (the warmup session is left out).

Reads ``results/<split>/e7_replay_<engine>.json``. Timing on a shared machine is PROVISIONAL.
"""

from __future__ import annotations

import argparse
import json

import matplotlib

from cachetrace import cli

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"


def plot(doc: dict):
    pc = doc["per_call"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.2, wspace=0.28)
    x, y = pc["prefill_predicted"], pc["prefill_engine"]
    hi = max(max(x, default=1), max(y, default=1))
    ax1.plot([0, hi], [0, hi], color="#999999", lw=0.8, zorder=1)
    ax1.scatter(x, y, s=6, color=BLUE, alpha=0.6, lw=0, zorder=2)
    ax1.set_xlabel("predicted prefill tokens per call", fontsize=9)
    ax1.set_ylabel(f"prefill tokens run by {doc['engine']}", fontsize=9)
    tc = doc["token_check"]
    ax1.text(
        0.03,
        0.95,
        f"calls {tc['calls']}, exact {tc['exact_matches']}, mismatches {tc['mismatches']}",
        transform=ax1.transAxes,
        fontsize=8,
        va="top",
    )
    fit = doc["timing_fit"]
    held = [
        (p, t)
        for p, t, h, w in zip(
            pc["prefill_engine"], pc["ttft_s"], pc["heldout"], pc["warmup"], strict=True
        )
        if h == 1 and not w and t is not None
    ]
    fitted = [
        (p, t)
        for p, t, h, w in zip(
            pc["prefill_engine"], pc["ttft_s"], pc["heldout"], pc["warmup"], strict=True
        )
        if h == 0 and not w and t is not None
    ]
    if fitted:
        ax2.scatter(*zip(*fitted, strict=True), s=5, color="#BBBBBB", lw=0, label="fit half")
    if held:
        ax2.scatter(*zip(*held, strict=True), s=6, color=ORANGE, lw=0, label="held-out half")
    if fit.get("available"):
        f = fit["prefill"]
        xs = [0, max(pc["prefill_engine"])]
        ax2.plot(
            xs,
            [f["a_s"] + f["b_s_per_token"] * v for v in xs],
            color=GREEN,
            lw=1.2,
            label="ttft = a + b * prefill",
        )
        ax2.text(
            0.03,
            0.95,
            f"held-out R^2 {f['r2_heldout']:.3f}, MAPE {f['mape_heldout']:.3f}; prompt-length "
            f"baseline R^2 {fit['baseline_prompt']['r2_heldout']:.3f}",
            transform=ax2.transAxes,
            fontsize=7.5,
            va="top",
        )
    ax2.set_xlabel("prefill tokens run", fontsize=9)
    ax2.set_ylabel("TTFT (s)", fontsize=9)
    ax2.legend(fontsize=7, loc="lower right", frameon=False)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=8)
        ax.grid(color="#DEE3E7", lw=0.6)
        ax.set_axisbelow(True)
    prov = "PROVISIONAL timing (shared machine)" if fit.get("provisional") else ""
    m = doc["trace_meta"]
    fig.text(
        0.01,
        0.03,
        f"{doc['split']} split   |   {m['set']} cut {m['cut']} budget {m['token_budget']}   |   "
        f"closed loop, concurrency 1   |   {prov}",
        fontsize=7,
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "main"), default="dev")
    parser.add_argument("--engine", default="mlx")
    args = parser.parse_args()
    try:
        cli.freeze_guard(args.split)
    except cli.FreezeError as e:
        parser.error(str(e))
    source = cli.RESULTS_DIR / args.split / f"e7_replay_{args.engine}.json"
    doc = json.loads(source.read_text())
    if doc["split"] != args.split:
        parser.error("E7 split differs from requested split")
    fig = plot(doc)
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
