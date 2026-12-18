"""F4. Change in total prompt tokens against change in uncached prefill per transform setting,
and the break-even cached-price ratio r* of each elision setting, per harness (B = 1)."""

from __future__ import annotations

import argparse
import json

import matplotlib

from cachetrace import cli

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito colors with distinct markers per transform kind.
KINDS = {
    "elide": ("#0072B2", "o", "elide observations"),
    "window": ("#D55E00", "s", "truncate window"),
    "compact": ("#009E73", "^", "compaction"),
    "dynamic": ("#CC79A7", "D", "dynamic system line"),
    "reorder": ("#E69F00", "v", "reorder tools"),
}


def plot(doc: dict):
    kinds = {s["name"]: s["kind"] for s in doc["settings"]}
    harnesses = [c for c in doc["cells"] if c["level"] == "scaffold"]
    shown = set()
    n = len(harnesses)
    fig, axes = plt.subplots(n, 2, figsize=(10.5, 3.9 * n), squeeze=False)
    fig.subplots_adjust(left=0.09, right=0.98, top=1 - 0.75 / (3.9 * n), bottom=0.9 / (3.9 * n))
    fig.subplots_adjust(wspace=0.28, hspace=0.45)
    for row, cell in enumerate(harnesses):
        ax, bx = axes[row]
        settings = cell["settings"]
        for name, s in settings.items():
            v = s.get("vs_identity")
            if v is None or v["rel_change_U"] is None:
                continue
            color, marker, _ = KINDS[kinds[name]]
            shown.add(kinds[name])
            ax.plot(
                100 * v["rel_change_total"],
                100 * v["rel_change_U"],
                marker=marker,
                color=color,
                ms=5,
                linestyle="none",
            )
        ax.axhline(0, color="#999999", lw=0.6)
        ax.axvline(0, color="#999999", lw=0.6)
        ax.set_xlabel("Change in total prompt tokens vs identity (%)", fontsize=9)
        ax.set_ylabel("Change in uncached prefill vs identity (%)", fontsize=9)
        ax.set_title(
            f"{cell['dataset']} / {cell['scaffold']}  (n = {cell['trajectories']})", fontsize=10
        )
        ax.grid(color="#DEE3E7", lw=0.6)
        ax.tick_params(labelsize=8.5)

        elide = [k for k in settings if kinds.get(k) == "elide" and "vs_identity" in settings[k]]
        labels, ys = [], []
        for y, name in enumerate(elide):
            v = settings[name]["vs_identity"]
            labels.append(name.removeprefix("elide_"))
            ys.append(y)
            if v["r_star"] is None:
                continue
            ci = (v["ci95"] or {}).get("r_star")
            if ci:
                bx.hlines(y, ci[0], ci[1], color=KINDS["elide"][0], lw=1.1)
            bx.plot(v["r_star"], y, "o", color=KINDS["elide"][0], ms=4)
        bx.set_yticks(ys, labels)
        bx.invert_yaxis()
        bx.axvline(1, color="#999999", lw=0.6)
        bx.set_xlabel("Break-even cached-price ratio r*", fontsize=9)
        bx.set_ylabel("keep_last k, batch b", fontsize=9)
        bx.grid(axis="x", color="#DEE3E7", lw=0.6)
        bx.tick_params(labelsize=8.5)
    handles = [
        plt.Line2D([], [], marker=m, linestyle="none", color=c, label=label)
        for kind, (c, m, label) in KINDS.items()
        if kind in shown
    ]
    fig.legend(handles=handles, ncol=len(handles), loc="upper center", frameon=False, fontsize=8.5)
    fig.text(
        0.01,
        0.2 / (3.9 * n),
        f"{doc['split']} split   |   Input only, best earlier call, B = 1, m = 0   |   "
        f"95% bootstrap CI over trajectories for n >= {doc['min_trajectories_for_ci']}   |   "
        "behavior held fixed",
        fontsize=7.5,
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
    source = cli.RESULTS_DIR / split / "e4_counterfactual.json"
    doc = json.loads(source.read_text())
    if doc["split"] != split:
        parser.error("E4 split differs from requested split")
    fig = plot(doc)
    out = source.parent / "fig"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        path = out / f"f4_counterfactual.{ext}"
        meta = {"CreationDate": None} if ext == "pdf" else {"Software": None}
        fig.savefig(path, dpi=180, metadata=meta)
        print(f"written: {path.relative_to(cli.RESULTS_DIR.parent)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
