"""Shared journal styling and data access for the people/place figure set."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import lines as ml
import pandas as pd

INK = "#273c47"
GREY = "#78909a"
PALE = "#dae2e4"
TEAL = "#337BAC"
TEAL2 = "#90B4CF"
ORANGE = "#C89F4F"
PURPLE = "#8F7BB8"
LAV = "#B9A7D6"
MEM = "#4C6C9A"
FORCE = "#D5697F"
PINK = "#E9B6BE"
NEUT = "#8e9a9b"
LAND = "#e7eceb"
MODELS = [
    ("observed", "Observed", INK, "o", "-"),
    ("pred_odds", "Odds shift", TEAL, "s", "--"),
    ("pred_level", "Level shift", ORANGE, "^", "-."),
    ("pred_proportion", "Proportional", PURPLE, "D", ":"),
]
COUNTIES = {
    "22019": "Calcasieu",
    "22051": "Jefferson (LA)",
    "22057": "Lafourche",
    "22071": "Orleans",
    "22089": "St. Charles",
    "22103": "St. Tammany",
    "22109": "Terrebonne",
    "48245": "Jefferson (TX)",
    "48361": "Orange",
}


class Assets:
    def __init__(self, repo_root=None, out_dir=None):
        repo = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
        self.repo = repo
        self.data = repo / "data"
        self.source_tables = self.data / "source_tables"
        self.results = self.data / "results"
        self.root = self.data  # compatibility root for source_tables lookups
        self.input = self.source_tables / "people_place_figures_20261203"
        self.current = self.source_tables / "continuous_118_figures_20261203"
        self.within_tract = self.results / "within_tract_acs_20261205"
        self.continuous_strength = self.results / "continuous_event_strength_20261205"
        self.gradient_bridge = self.results / "gradient_bridge_20261212"
        figures = Path(out_dir) if out_dir is not None else (repo / "outputs/figures")
        figures.mkdir(parents=True, exist_ok=True)
        self.main = figures
        self.ext = figures

    def table(self, name):
        return pd.read_csv(
            self.input / (name + ".csv"), dtype={"county": str}, float_precision="round_trip"
        )

    def current_table(self, name):
        return pd.read_csv(self.current / (name + ".csv"), dtype={"county": str}, float_precision="round_trip")


def style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8.4,
            "axes.titlesize": 9.1,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "legend.fontsize": 7.2,
            "legend.handlelength": 1.75,
            "legend.handletextpad": 0.55,
            "legend.columnspacing": 1.1,
            "legend.borderaxespad": 0.35,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#7a8b91",
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": "#162328",
            "text.color": INK,
            "savefig.facecolor": "white",
            "axes.axisbelow": True,
            "lines.linewidth": 1.45,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def fig(w, h):
    f = plt.figure(figsize=(w, h), layout="constrained")
    f.get_layout_engine().set(w_pad=0.065, h_pad=0.085, wspace=0.05, hspace=0.08)
    return f


def title(ax, letter, text):
    ax.set_title(r"$\mathbf{" + letter + r"}$  " + text, loc="left", pad=7)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=PALE, linewidth=0.45)


def handle(col, marker="o", line="none", open_=False, label=None):
    return ml.Line2D(
        [], [], color=col, marker=marker, ms=4, ls=line, mfc="white" if open_ else col, label=label
    )


def zero(ax, vertical=False):
    (ax.axvline if vertical else ax.axhline)(0, color=NEUT, lw=0.8, ls=(0, (2, 2)), zorder=1)


def err(ax, point, lo, hi, y, color=INK, marker="o", open_=False, ms=4):
    ax.plot([lo, hi], [y, y], color=color, lw=1.35, solid_capstyle="butt", zorder=2)
    ax.plot([lo, hi], [y, y], marker="|", linestyle="none", color=color, ms=5.4, mew=0.8, zorder=2)
    ax.plot(
        point,
        y,
        marker=marker,
        color=color,
        mfc="white" if open_ else color,
        ms=ms,
        mew=0.8,
        ls="none",
        zorder=3,
    )


def save(f, where):
    f.savefig(
        where, dpi=320, facecolor="white", metadata={"Software": "Matplotlib"}
    )
    plt.close(f)
