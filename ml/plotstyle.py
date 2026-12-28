"""Shared figure style for report figures (static PNG, light surface).

Palette: the first three slots of the validated reference palette (blue, orange, aqua),
which pass the colour-blind all-pairs checks as a set of three. Sequential = one blue ramp.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SERIES = ["#257de0", "#f47230", "#00b894"]
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE_RAMP = LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

MODEL_LABELS = {"efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet50", "densenet121": "DenseNet121"}
MODEL_COLORS = {"efficientnet_b0": SERIES[0], "resnet50": SERIES[1], "densenet121": SERIES[2]}


def apply() -> None:
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 9,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False, "legend.fontsize": 8,
    })


def direct_label(ax, x, y, text, color=INK_2, **kw):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=color, **kw)
