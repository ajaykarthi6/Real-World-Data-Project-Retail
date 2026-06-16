"""
style.py
--------
Shared dark-theme visual configuration used across every chart the
pipeline produces, so the whole repo has one consistent visual identity.
"""

import matplotlib.pyplot as plt
import seaborn as sns

# Brand-ish dark palette
BG = "#0d1117"
PANEL = "#161b22"
GRID = "#2a3038"
TEXT = "#e6edf3"
MUTED = "#8b949e"

ACCENT = "#58a6ff"     # blue
ACCENT2 = "#3fb950"    # green
ACCENT3 = "#f78166"    # orange
ACCENT4 = "#d2a8ff"    # purple
ACCENT5 = "#f0c419"    # gold

PALETTE = [ACCENT, ACCENT3, ACCENT2, ACCENT4, ACCENT5, "#ff7b9c", "#56d4dd"]

CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]  # worst -> best
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]  # worst -> best


def apply_theme():
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": GRID,
        "grid.alpha": 0.5,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "savefig.facecolor": BG,
        "savefig.edgecolor": BG,
        "legend.facecolor": PANEL,
        "legend.edgecolor": GRID,
        "legend.labelcolor": TEXT,
    })
    sns.set_palette(PALETTE)


def style_ax(ax, title=None, xlabel=None, ylabel=None):
    if title:
        ax.set_title(title, color=TEXT, pad=14)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    return ax


def savefig(fig, path, tight=True):
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
