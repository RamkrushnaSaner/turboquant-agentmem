"""Shared figure style for verification reports (validated categorical palette, light mode)."""
import matplotlib

matplotlib.use("Agg")  # reports only write PNG files; notebooks display them
import matplotlib.pyplot as plt  # noqa: E402

# Fixed categorical order (validated: CVD-separated; contrast relief = direct labels + printed tables)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]
INK, INK2, GRID, FILL = "#191919", "#666666", "#e6e6e6", "#ececec"


def style(ax, title=None, xlabel=None, ylabel=None):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2)


__all__ = ["plt", "SERIES", "MARKERS", "INK", "INK2", "GRID", "FILL", "style"]
