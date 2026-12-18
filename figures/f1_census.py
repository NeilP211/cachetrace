"""F1. Best-prior-call input reuse at three block sizes, with trajectory CIs."""

from __future__ import annotations

import argparse
import json
from itertools import groupby

import matplotlib

from cachetrace import cli

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito, with distinct shapes for grayscale printing.
STYLES = {1: ("#0072B2", "o", -0.23), 64: ("#D55E00", "s", 0), 128: ("#009E73", "^", 0.23)}


def variant(cell: dict) -> tuple[str, str]:
    return cell["tokenizer"], cell.get("renderer", "chatml_generic")


def plot(doc: dict):
    cells = doc["cells"]
    # One panel per tokenizer and renderer (the native template is a separate panel).
    tokenizers = sorted({variant(c) for c in cells}, key=lambda v: (v[0] != "qwen3", v))
    index = {(c["dataset"], c["scaffold"], c["entry"]): c["trajectories"] for c in cells}
    positions = {}
    headings = {}
    y = 0
    for (dataset, scaffold), group in groupby(sorted(index), key=lambda k: k[:2]):
        headings[y] = f"{dataset}  /  {scaffold}"
        y += 1
        for key in group:
            positions[key] = y
            y += 1
        y += 0.35

    width = 3.9 + 3.65 * len(tokenizers)
    height = 1.9 + 0.28 * y
    fig, axes = plt.subplots(1, len(tokenizers), figsize=(width, height), squeeze=False)
    fig.subplots_adjust(
        left=3.92 / width, right=0.97, top=1 - 0.89 / height, bottom=0.91 / height, wspace=0.13
    )
    labels = [
        f"{key[2].removeprefix('20260217_mini-v2.0.0_')}   ({index[key]})" for key in positions
    ]
    # Use the same scale in both panels, including all interval endpoints.
    lowest = min(
        min(metric["R"], *(metric["R_ci95"] or [metric["R"]]))
        for cell in cells
        for metric in cell["grid"]["best"]["0"]
        if metric["B"] in STYLES
    )
    start = min(80, int(lowest * 10) * 10)
    for j, tok in enumerate(tokenizers):
        ax = axes[0, j]
        ax.set_ylim(y - 0.65, -0.55)
        ax.set_xlim(start - 1, 101)
        ax.set_xticks(range(start, 101, 10 if start >= 40 else 20))
        ax.set_yticks(list(positions.values()), labels)
        ax.tick_params(axis="y", length=0, labelleft=j == 0, labelsize=8.5, pad=10)
        ax.tick_params(axis="x", length=0, labelsize=8.5, labeltop=True)
        ax.spines[:].set_visible(False)
        title = tok[0] if tok[1] == "chatml_generic" else f"{tok[0]} ({tok[1]})"
        ax.set_title(title, fontsize=11, weight="bold", pad=8)
        ax.set_xlabel("Reused prompt tokens (%)", fontsize=9)
        ax.grid(axis="x", color="#DEE3E7", lw=0.6)
        for line, title in headings.items():
            ax.axhspan(line - 0.41, line + 0.41, color="#EFF3F6", zorder=2)
            if j == 0:
                ax.text(
                    -0.04,
                    line,
                    title,
                    ha="right",
                    va="center",
                    fontsize=9,
                    weight="bold",
                    transform=ax.get_yaxis_transform(),
                )
        for c in cells:
            if variant(c) != tok:
                continue
            row = positions[c["dataset"], c["scaffold"], c["entry"]]
            for metric in c["grid"]["best"]["0"]:
                if metric["B"] not in STYLES:
                    continue
                color, marker, offset = STYLES[metric["B"]]
                level = row + offset
                ci = metric["R_ci95"]
                if ci:
                    ax.hlines(level, 100 * ci[0], 100 * ci[1], color=color, lw=1.1)
                ax.plot(
                    100 * metric["R"],
                    level,
                    marker=marker,
                    ms=3.5,
                    color=color,
                    linestyle="none",
                    zorder=3,
                )

    handles = [
        plt.Line2D([], [], marker=marker, linestyle="none", color=color, label=f"B = {b}")
        for b, (color, marker, _) in STYLES.items()
    ]
    fig.legend(handles=handles, ncol=3, loc="upper center", frameon=False, fontsize=9)
    fig.text(
        0.02,
        0.15 / height,
        f"{doc['split']} split   |   Input only, best earlier call, m = 0   |   "
        f"Trajectory count in parentheses   |   95% bootstrap CI for n >= "
        f"{doc['min_trajectories_for_ci']}",
        fontsize=8,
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
    source = cli.RESULTS_DIR / split / "e1_census.json"
    doc = json.loads(source.read_text())
    if doc["split"] != split:
        parser.error("census split differs from requested split")
    fig = plot(doc)
    out = source.parent / "fig"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        path = out / f"f1_census.{ext}"
        meta = {"CreationDate": None} if ext == "pdf" else {"Software": None}
        fig.savefig(path, dpi=180, metadata=meta)
        print(f"written: {path.relative_to(cli.RESULTS_DIR.parent)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
