"""Figure style of the paper.

A fixed categorical order (reference blue, the method orange, PINN aqua),
single-hue sequential ramps for non-negative fields, a blue-red diverging
map with a neutral midpoint for signed fields and errors. One y-axis per
panel, thin lines, recessive grid.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SERIES = {"ref": "#2a78d6", "model": "#eb6834", "third": "#1baf7a",
          "fourth": "#e87ba4", "fifth": "#4a3aa7"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdad5"
C_REF, C_SL, C_PINN, C_GREY = SERIES["ref"], SERIES["model"], SERIES["third"], INK2

_BLUE = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf",
         "#184f95", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", _BLUE)
DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#104281", "#3987e5", "#9ec5f4", "#f0efec", "#f3a5a4",
                     "#e34948", "#8c1f1f"])

WIDTH = 6.5          # inches: text width of the manuscript

# name of the method in the labels of every figure
METHOD = "Flow-PINN"


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9,
        "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.4, "legend.frameon": False,
        "image.interpolation": "nearest",
    })


def case_style() -> None:
    """Smaller type for the full-width figures of the test cases."""
    style()
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "lines.linewidth": 1.1, "savefig.dpi": 300,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "legend.handlelength": 1.6, "legend.borderaxespad": 0.3,
    })


def save(fig, path_stem) -> None:
    """Write <path_stem>.pdf and .png (the figure stays open for display)."""
    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_stem.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(path_stem.with_suffix(".pdf"), bbox_inches="tight")
