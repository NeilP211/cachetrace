"""F2. The append-only gap per cell: U_exact / U_appendonly and the cost ratio at r = 0.1 (left),
and the decomposition of U_exact - U_appendonly as a share of U_appendonly (right).

D3 and D5 are drawn per entry; D2 per harness (its entries pooled) where a harness has more
than one entry. The final-transcript kind (published or derived) is part of every label.
"""

from __future__ import annotations

import argparse
import json

import matplotlib

from cachetrace import cli

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito colors.
RATIOS = (("U_ratio", "U ratio", "#0072B2", "o"), ("0.1", "cost ratio, r = 0.1", "#D55E00", "s"))
PARTS = (
    ("side_thread", "calls absent from the transcript", "#009E73"),
    ("prefix_break", "prefix breaks", "#CC79A7"),
    ("content_delta", "content difference", "#E69F00"),
)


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
    name = c["scaffold"] + " (all)" if c["level"] == "scaffold" else c["entry"]
    if len(name) > 38:
        name = name[:35] + "..."
    return f"{c['dataset']} / {name} [{','.join(s['final_kind'])}] n={s['trajectories']}"


def plot(doc: dict):
    cells = shown_cells(doc)
    n = len(cells)
    height = 1.2 + 0.34 * n
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, height), sharey=True)
    fig.subplots_adjust(left=0.36, right=0.98, top=1 - 0.55 / height, bottom=0.75 / height)
    fig.subplots_adjust(wspace=0.08)
    ys = list(range(n))
    for off, (key, name, color, marker) in zip((-0.14, 0.14), RATIOS, strict=True):
        for y, c in zip(ys, cells, strict=True):
            s = c["summary"]
            v = s["U_ratio"] if key == "U_ratio" else s["cost_ratio"][key]
            ci = s["ci95"]
            ci = (
                None
                if ci is None
                else (ci["U_ratio"] if key == "U_ratio" else ci["cost_ratio"][key])
            )
            if v is None:
                continue
            if ci:
                ax.hlines(y + off, ci[0], ci[1], color=color, lw=1.1)
            ax.plot(v, y + off, marker=marker, color=color, ms=4.5, linestyle="none")
        ax.plot([], [], marker=marker, color=color, linestyle="none", label=name)
    ax.axvline(1, color="#999999", lw=0.7)
    ax.set_xscale("log")
    ax.set_yticks(ys, [label(c) for c in cells], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("exact / append-only (log scale)", fontsize=9)
    ax.grid(axis="x", color="#DEE3E7", lw=0.6, which="both")
    ax.legend(fontsize=7.5, loc="lower right", frameon=False)
    ax.tick_params(axis="x", labelsize=8)

    width = 0.26
    for j, (key, name, color) in enumerate(PARTS):
        vals = []
        for c in cells:
            s = c["summary"]
            u = s["U_recon"]
            vals.append(s["decomposition"]["tokens"][key] / u if u else 0.0)
        bx.barh([y + (j - 1) * width for y in ys], vals, height=width, color=color, label=name)
    bx.axvline(0, color="#999999", lw=0.7)
    bx.set_xlabel("component / U_appendonly", fontsize=9)
    bx.grid(axis="x", color="#DEE3E7", lw=0.6)
    bx.legend(fontsize=7.5, loc="lower right", frameon=False)
    bx.tick_params(axis="x", labelsize=8)
    fig.text(
        0.01,
        0.2 / height,
        f"{doc['split']} split   |   chatml_generic, input only, best earlier call, B = 1, m = 0"
        f"   |   95% paired bootstrap CI over trajectories for n >= "
        f"{doc['min_trajectories_for_ci']}   |   components sum to U ratio - 1",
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
    source = cli.RESULTS_DIR / split / "e2_gap.json"
    doc = json.loads(source.read_text())
    if doc["split"] != split:
        parser.error("E2 split differs from requested split")
    fig = plot(doc)
    out = source.parent / "fig"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        path = out / f"f2_gap.{ext}"
        meta = {"CreationDate": None} if ext == "pdf" else {"Software": None}
        fig.savefig(path, dpi=180, metadata=meta)
        print(f"written: {path.relative_to(cli.RESULTS_DIR.parent)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
