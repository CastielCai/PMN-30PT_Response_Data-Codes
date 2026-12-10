"""Step 4 - Figure C: distribution of 2-D positional deviations.

The histogram pools the successful column pairs of both projections.  Bin
width is 5 pm; the dashed lines mark the RMS deviations reported in the
figure legend.

Run:  python code/step4_figure.py
"""
from __future__ import annotations

import numpy as np

import common

BIN_WIDTH_PM = 5.0
BIN_MAX_PM = 130.0

STYLE = {
    "A": dict(label="A-site", color="#4a90d9", fill_alpha=0.45),
    "B": dict(label="B-site", color="#e8a33d", fill_alpha=0.45),
}
TITLE = "Experimental HAADF - model deviations"
XLABEL = "2D positional deviation (pm)"
YLABEL = "Atom-column count"


def load_distances() -> dict[str, np.ndarray]:
    rows = common.read_rows(common.OUTPUT_DIR / "paired_deviations.csv")
    return {
        name: np.array([float(r["distance_pm"]) for r in rows if r["species"] == name])
        for name in common.SPECIES
    }


def make_figure() -> dict[str, float]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    distances = load_distances()
    edges = np.arange(0.0, BIN_MAX_PM + BIN_WIDTH_PM, BIN_WIDTH_PM)
    rmsd = {name: float(np.sqrt(np.mean(values ** 2))) for name, values in distances.items()}

    fig, axes = plt.subplots(figsize=(4.6, 4.0))
    ax = axes
    for name in common.SPECIES:
        style = STYLE[name]
        counts, _ = np.histogram(distances[name], bins=edges)
        ax.bar(edges[:-1], counts, width=BIN_WIDTH_PM, align="edge",
               facecolor=style["color"], edgecolor=style["color"], alpha=style["fill_alpha"],
               linewidth=0.9, label=f"{style['label']}, rmsd = {rmsd[name]:.2f} pm")
        ax.axvline(rmsd[name], color=style["color"], linestyle="--", linewidth=1.2)

    ax.set_xlim(0, BIN_MAX_PM)
    ax.set_xlabel(XLABEL, fontsize=10)
    ax.set_ylabel(YLABEL, fontsize=10)
    ax.set_title(TITLE, fontsize=10.5)
    ax.tick_params(labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", handlelength=1.2)
    fig.tight_layout()

    for suffix in ("pdf", "png", "svg"):
        path = common.OUTPUT_DIR / f"figure_C_positional_deviations.{suffix}"
        fig.savefig(path, dpi=300)
    plt.close(fig)

    caption = (
        "2D positional deviations between the experimentally fitted atomic-column positions "
        "and the corresponding column-averaged projections of the reconstructed 3D atomic model. "
        "The distributions pool the successful pairs of both projections (01: [100], 05: [001]); "
        f"bin width {BIN_WIDTH_PM:.0f} pm. Dashed lines mark the RMS deviations of "
        f"{rmsd['A']:.2f} pm for A-site (Pb) columns (n = {distances['A'].size}) and "
        f"{rmsd['B']:.2f} pm for B-site columns (n = {distances['B'].size})."
    )
    (common.OUTPUT_DIR / "figure_C_caption.txt").write_text(caption + "\n", encoding="utf-8", newline="\n")
    return rmsd


def main() -> None:
    rmsd = make_figure()
    print(f"figure C written: A rmsd {rmsd['A']:.2f} pm, B rmsd {rmsd['B']:.2f} pm", flush=True)


if __name__ == "__main__":
    main()
