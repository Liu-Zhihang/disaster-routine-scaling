"""Extended Data Fig. 2. Disaster catalogue overview and representative daily timelines."""

from pathlib import Path
import shutil

import matplotlib.colors as mcolors
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from framework import HAZARDS
from plot_style import Assets, save, style

DARK = "#273C47"
TITLE_INK = "#16232B"
MUTED = "#5C6C76"
SPINE = "#7C8C94"
OUTSIDE_COL = "#8F7BB8"
LOCAL_COL = "#337BAC"
MISS_BG = "#EDF1F4"


def hazard_class(hazard):
    h = str(hazard)
    if h == "tropical_cyclone":
        return "tropical"
    if "winter" in h:
        return "winter"
    if h == "flood":
        return "urban_flood"
    return "wind_fire"


def record_area(n):
    n_arr = np.maximum(np.asarray(n, dtype=float), 10.0)
    return 18.0 + 18.0 * np.maximum(0.0, np.log10(n_arr) - 1.0)


def style_clean(ax, hide_left=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(not hide_left)
    for sp in ("bottom", "left"):
        if ax.spines[sp].get_visible():
            ax.spines[sp].set_color(SPINE)
            ax.spines[sp].set_linewidth(0.75)
    ax.grid(False, which="both")
    ax.set_axisbelow(True)


def render(assets):
    style()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "axes.edgecolor": SPINE,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "axes.labelcolor": DARK,
            "text.color": DARK,
        }
    )

    overview = assets.table("ed1_event_overview")
    pts = overview[overview.point_defined].copy()
    assert len(overview) == 59 and len(pts) == 54
    pts["hclass"] = pts["hazard"].map(hazard_class)
    pts = pts.sort_values("fixed_devices", ascending=False, kind="stable")

    daily_path = assets.input / "ed1_event_daily.csv"
    daily = pd.read_csv(daily_path, float_precision="round_trip")

    fig = plt.figure(figsize=(8.85, 5.65), facecolor="white")

    # Top broken-axis scatter (Panel a): left [-2.2, 22.0], right [48.5, 82.0]
    gs_top = fig.add_gridspec(1, 2, left=0.088, right=0.972, top=0.835, bottom=0.495, wspace=0.035, width_ratios=[2.55, 1.0])
    ax_al = fig.add_subplot(gs_top[0, 0])
    ax_ar = fig.add_subplot(gs_top[0, 1], sharey=ax_al)

    style_clean(ax_al, hide_left=False)
    style_clean(ax_ar, hide_left=True)
    ax_ar.tick_params(axis="y", left=False, labelleft=False)

    for ax, xlo, xhi in [(ax_al, -2.2, 22.0), (ax_ar, 48.5, 82.0)]:
        ax.axhline(0.0, color="#C8D2D7", lw=0.75, zorder=1)
        if xlo < 0 < xhi:
            ax.axvline(0.0, color="#C8D2D7", lw=0.75, zorder=1)
        sub = pts[(pts.peak_outside_pp >= xlo) & (pts.peak_outside_pp <= xhi)]
        if len(sub):
            ax.scatter(
                sub.peak_outside_pp,
                sub.local_decrease_pp,
                s=record_area(sub.fixed_devices),
                c=sub.hclass.map(lambda c: HAZARDS[c][1]),
                alpha=0.86,
                edgecolor="white",
                linewidth=0.65,
                zorder=3,
            )
        ax.set_xlim(xlo, xhi)

    ax_al.set_ylim(-3.5, 74.0)
    ax_al.set_yticks([0, 20, 40, 60])
    ax_al.set_xticks([0, 5, 10, 15, 20])
    ax_ar.set_xticks([50, 60, 70, 80])
    ax_al.set_ylabel("Largest local activity decline (pp)", fontsize=8.4, labelpad=6)
    fig.text(0.530, 0.432, "Peak outside travel excess (pp)", ha="center", va="center", fontsize=8.4, color=DARK)

    # Broken axis diagonal slash marks
    d = 0.014
    kw = dict(color=SPINE, clip_on=False, lw=0.85)
    ax_al.plot((1 - d * 0.45, 1 + d * 0.45), (-d, +d), transform=ax_al.transAxes, **kw)
    ax_ar.plot((-d * 1.15, +d * 1.15), (-d, +d), transform=ax_ar.transAxes, **kw)

    # Panel a title & subtitle
    fig.text(
        0.088,
        0.950,
        r"$\mathbf{a}$  Outside travel increases and local activity declines",
        ha="left",
        va="center",
        fontsize=9.5,
        color=TITLE_INK,
    )
    fig.text(
        0.088,
        0.908,
        "54 of 59 catalogued disasters with paired daily observations",
        ha="left",
        va="center",
        fontsize=7.6,
        color=MUTED,
    )

    # Clean non-overlapping callouts in Panel a (zero crossing leader lines)
    ann_left = [
        ("dorian_2019", "Dorian", (-20, 8), "right"),
        ("oklahoma_ice_storm_20201026", "Oklahoma ice", (-4, 68), "left"),
        ("february_winter_storm_sequence_20210210", "Feb. 2021 winter storm", (6, 38), "left"),
        ("sally_2020", "Sally", (22, 3), "left"),
        ("barry_2019", "Barry", (15, 4), "left"),
        ("hanna_2020", "Hanna", (24, -14), "left"),
    ]
    for ev_key, label, (dx, dy), ha in ann_left:
        r = pts[pts.event.eq(ev_key)].iloc[0]
        ax_al.annotate(
            label,
            xy=(r.peak_outside_pp, r.local_decrease_pp),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.1,
            color=DARK,
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="-", color="#7F8F98", lw=0.65, shrinkA=0, shrinkB=4.0),
        )

    for ev_key, label, (dx, dy), ha in [
        ("Ida_2021", "Ida", (10, 10), "left"),
        ("Laura_2020", "Laura", (-16, -2), "right"),
    ]:
        r = pts[pts.event.eq(ev_key)].iloc[0]
        ax_ar.annotate(
            label,
            xy=(r.peak_outside_pp, r.local_decrease_pp),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.2,
            color=DARK,
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="-", color="#7F8F98", lw=0.65, shrinkA=0, shrinkB=4.0),
        )

    # Unified 4-hazard legend + bubble area scale (matching Figs. 1d, 3c, 4b)
    haz_handles = [
        Line2D([], [], ls="none", marker="o", ms=5.0, mfc=col, mec="white", mew=0.45, label=lbl)
        for lbl, col in HAZARDS.values()
    ]
    fig.legend(
        handles=haz_handles,
        loc="upper right",
        bbox_to_anchor=(0.974, 0.968),
        ncol=2,
        frameon=False,
        fontsize=6.9,
        handletextpad=0.30,
        columnspacing=0.95,
        labelspacing=0.30,
    )
    fig.text(0.556, 0.908, "Records:", ha="right", va="center", fontsize=6.9, color=DARK)
    size_handles = [
        Line2D([], [], ls="none", marker="o", ms=np.sqrt(record_area(n)), mfc="#A0B0B8", mec="white", mew=0.45, label=lbl)
        for n, lbl in [(1e2, r"$10^2$"), (1e4, r"$10^4$"), (3e5, r"$3{\times}10^5$")]
    ]
    fig.legend(
        handles=size_handles,
        loc="center left",
        bbox_to_anchor=(0.562, 0.908),
        ncol=3,
        frameon=False,
        fontsize=6.8,
        handlelength=1.0,
        handletextpad=0.30,
        columnspacing=0.65,
        borderaxespad=0.0,
    )

    # Middle legend for Panels b-e
    curve_handles = [
        Line2D([], [], color=OUTSIDE_COL, lw=1.8, label="Outside travel"),
        Line2D([], [], color=LOCAL_COL, lw=1.8, label="Local activity"),
        Patch(facecolor=MISS_BG, edgecolor="#C8D3D8", lw=0.6, label="Missing observation day"),
    ]
    fig.legend(
        handles=curve_handles,
        loc="center",
        bbox_to_anchor=(0.530, 0.376),
        ncol=3,
        frameon=False,
        fontsize=7.3,
        handlelength=1.6,
        handletextpad=0.45,
        columnspacing=1.5,
    )

    # Bottom 4 representative timelines (Panels b-e) with crisp translucent area fill to 0
    gs_bot = fig.add_gridspec(1, 4, left=0.088, right=0.972, top=0.316, bottom=0.095, wspace=0.14)
    cases = [
        ("b", "Laura_2020", "Laura (2020)"),
        ("c", "Ida_2021", "Ida (2021)"),
        ("d", "dorian_2019", "Dorian (2019)"),
        ("e", "february_winter_storm_sequence_20210210", "Feb. 2021 storm"),
    ]

    for idx, (letter, ev_key, panel_title) in enumerate(cases):
        ax = fig.add_subplot(gs_bot[0, idx])
        style_clean(ax)
        sub = daily[(daily.event == ev_key) & (daily.day_from_physical.between(-7, 14))].sort_values("day_from_physical")
        days = np.arange(-7, 15)
        sub = sub.set_index("day_from_physical").reindex(days)

        miss = ~sub["both_halves_observed"].fillna(False).to_numpy(bool)
        if miss.any():
            m_idx = np.flatnonzero(miss)
            for chunk in np.split(m_idx, np.where(np.diff(m_idx) > 1)[0] + 1):
                ax.axvspan(days[chunk[0]] - 0.45, days[chunk[-1]] + 0.45, facecolor=MISS_BG, edgecolor="none", zorder=0)

        ax.axhline(0.0, color="#C8D2D7", lw=0.75, zorder=1)
        ax.axvline(0.0, color="#7F8F98", lw=0.85, ls=":", zorder=2)

        # Peak search window bracket [-3, 14]
        yb = -74.0
        ax.plot([-3, 14], [yb, yb], color="#7C8D96", lw=0.90, zorder=2)
        ax.plot([-3, -3], [yb, yb + 6.0], color="#7C8D96", lw=0.90, zorder=2)
        ax.plot([14, 14], [yb, yb + 6.0], color="#7C8D96", lw=0.90, zorder=2)

        # Soft area fill to zero + half-range ribbon + bold mean curves
        away_v = sub["away_net_pp"].where(~miss).to_numpy()
        loc_v = sub["inside_out_net_pp"].where(~miss).to_numpy()
        ax.fill_between(days, 0.0, away_v, color=OUTSIDE_COL, alpha=0.14, lw=0, zorder=1.5)
        ax.fill_between(days, 0.0, loc_v, color=LOCAL_COL, alpha=0.14, lw=0, zorder=1.5)

        out_lo = np.minimum(sub["away_half0_pp"], sub["away_half1_pp"]).where(~miss)
        out_hi = np.maximum(sub["away_half0_pp"], sub["away_half1_pp"]).where(~miss)
        ax.fill_between(days, out_lo, out_hi, color=OUTSIDE_COL, alpha=0.28, lw=0, zorder=2)
        ax.plot(days, away_v, color=OUTSIDE_COL, lw=1.65, zorder=3)

        loc_lo = np.minimum(sub["inside_out_half0_pp"], sub["inside_out_half1_pp"]).where(~miss)
        loc_hi = np.maximum(sub["inside_out_half0_pp"], sub["inside_out_half1_pp"]).where(~miss)
        ax.fill_between(days, loc_lo, loc_hi, color=LOCAL_COL, alpha=0.28, lw=0, zorder=2)
        ax.plot(days, loc_v, color=LOCAL_COL, lw=1.65, zorder=3)

        ax.set_xlim(-7.3, 14.5)
        ax.set_ylim(-85, 86)
        ax.set_xticks([-7, 0, 7, 14])
        ax.set_xticklabels(["\u22127", "0", "7", "14"], fontsize=7.4)
        ax.set_yticks([-80, 0, 80])
        if idx == 0:
            ax.set_yticklabels(["\u221280", "0", "80"], fontsize=7.4)
            ax.set_ylabel("Net activity change (pp)", fontsize=8.2, labelpad=4)
        else:
            ax.set_yticklabels([])

        ax.set_title(r"$\mathbf{" + letter + r"}$  " + panel_title, loc="left", pad=6, fontsize=8.8, color=TITLE_INK)

    fig.text(0.530, 0.024, "Days from disaster onset", ha="center", va="center", fontsize=8.4, color=DARK)

    out_pdf = assets.ext / "ed_1.pdf"
    out_png = assets.ext / "ed_1.png"
    fig.savefig(out_pdf, facecolor="white", metadata={"Creator": "Matplotlib"})
    save(fig, out_png)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    render(Assets(root))
