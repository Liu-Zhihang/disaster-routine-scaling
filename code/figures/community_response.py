"""Figure 4. Macro socioeconomic divides as disruptions intensify, progressive routine alignment and severe-disruption sign reversal."""

from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib import pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
from matplotlib.ticker import MultipleLocator

from extended_rule_alignment import TRAITS as ALIGN_TRAITS
from framework import HAZARDS
from plot_style import Assets, save, style

DARK = "#273C47"
TITLE_INK = "#16232B"
MUTED = "#5C6C76"
SPINE = "#7C8C94"
ZERO_LINE = "#7E8E96"
SLATE_NAVY = "#4C6C9A"

# Unified Nature-family palette matching Figs. 1, 3, and 4
ROSE_MAIN = "#D5697F"
ROSE_DOT = "#E0899B"
ROSE_FAN = "#D5697F"
ROSE_SOFT = "#F6DCE2"

AMBER_MAIN = "#B08232"
AMBER_SOFT = "#F6E9CC"

BLUE_MAIN = "#337BAC"
BLUE_DOT = "#6BA7B7"
BLUE_FAN = "#337BAC"
BLUE_SOFT = "#D5E8F1"

# Aliases for backward compatibility with legacy helper functions
TEAL_MAIN = BLUE_MAIN
TEAL_DOT = BLUE_DOT
TEAL_FAN = BLUE_FAN
TEAL_SOFT = BLUE_SOFT
ROSE_MID = AMBER_MAIN
CHARCOAL = SLATE_NAVY

NULL_LINE = "#B2BFC7"
NULL_DOT = "#8B9AA3"
NULL_SOFT = "#E4EAEE"

# Exact feature order inside continuous_event_strength_20261205/source/estimate.py (exact RNG replay)
ESTIMATE_FEATURES = [
    "household_income",
    "home_work",
    "service_trades_production",
    "no_vehicle",
    "age_65",
    "density",
]

# Staircase ordering for Panel a (strictly descending by outage correlation r)
PANEL_A_TRAITS = [
    ("household_income", "Median\nincome"),
    ("home_work", "Work from\nhome"),
    ("age_65", "Aged\n65+"),
    ("density", "Pop.\ndensity"),
    ("no_vehicle", "No\nvehicle"),
    ("service_trades_production", "Service,\ntrades"),
]

COUNTY_TIERS = ("weak", "middle", "strong")

# Background non-significant characteristics (all CIs span 0 across all 3 tertiles)
FAN_NULL_TRAITS = ("home_work", "age_65", "density")

# Foreground focal socioeconomic trajectories: (key, label, colour, linestyle, dx, label_y)
FAN_FOCAL_TRAITS = [
    ("household_income", "Median household\nincome", BLUE_MAIN, "-", 0.000, 0.165),
    ("service_trades_production", "Service, trades &\nproduction", AMBER_MAIN, (0, (4.2, 1.8)), -0.075, -0.105),
    ("no_vehicle", "No household\nvehicle", ROSE_MAIN, "-", 0.075, -0.228),
]

RAINCLOUD_TRAITS = [
    ("no_vehicle", "No household\nvehicle", ROSE_MAIN, ROSE_SOFT),
    ("service_trades_production", "Service, trades\n& production", AMBER_MAIN, AMBER_SOFT),
    ("household_income", "Median household\nincome", BLUE_MAIN, BLUE_SOFT),
]

N_DRAWS = 1999
SEED = 20261205


class TriPatch:
    def __init__(self, col1, col2, col3, alpha=0.92):
        self.cols = (col1, col2, col3)
        self.alpha = alpha


class TriPatchHandler(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        third = width / 3.0
        return [
            Rectangle(
                (xdescent + i * third, ydescent + 0.1 * height),
                third,
                0.8 * height,
                facecolor=col,
                edgecolor="none",
                alpha=orig_handle.alpha,
                transform=trans,
            )
            for i, col in enumerate(orig_handle.cols)
        ]


class TriDot:
    def __init__(self, *cols):
        self.cols = cols


class TriDotHandler(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        ymid = ydescent + 0.5 * height
        xs = np.linspace(0.16, 0.84, len(orig_handle.cols))
        return [
            Line2D(
                [xdescent + fx * width],
                [ymid],
                ls="none",
                marker="o",
                ms=3.7,
                mfc=col,
                mec="white",
                mew=0.45,
                transform=trans,
            )
            for fx, col in zip(xs, orig_handle.cols)
        ]


def panel_heading(fig, x, y, letter, text):
    fig.text(x, y, letter, fontsize=11.4, fontweight="bold", va="top", color=TITLE_INK)
    fig.text(
        x + 0.024,
        y - 0.002,
        text,
        fontsize=9.25,
        fontweight="bold",
        va="top",
        color=TITLE_INK,
    )


def bubble_area(tracts):
    """Perceptual marker area in square points, scaled by scored census tracts."""
    return 9.0 + 2.35 * np.sqrt(np.asarray(tracts, dtype=float))


def fit_directions(x, y, w, multiplicity):
    """Exact cross-fitted directional linear trends matching source/estimate.py."""

    def total(v):
        size = (len(multiplicity),) + v.shape[1:]
        return (multiplicity @ v.reshape(len(x), -1)).reshape(size)

    mass = total(w)
    mean_x = total(w * x) / mass
    mean_y = total(w * y) / mass
    cross = total(w * x * y) / mass - mean_x * mean_y
    spread = total(w * x * x) / mass - mean_x**2
    if not np.all(spread > 1e-12):
        raise ValueError("Insufficient event strength variation in a resample")
    slope = cross / spread
    return slope, mean_y - slope * mean_x


def replay_bootstrap_draws(directions, trends_ref):
    """Replay the sealed 1,999 whole-disaster bootstrap for ribbons and density clouds."""
    events = sorted(directions.physical_event.unique())
    assert len(events) == 18
    rng = np.random.default_rng(SEED)
    ids = rng.integers(len(events), size=(N_DRAWS, len(events)))
    mult = np.vstack(
        [np.ones(len(events)), np.array([np.bincount(row, minlength=len(events)) for row in ids])]
    )
    key = pd.MultiIndex.from_product(
        [events, [0, 1], ESTIMATE_FEATURES],
        names=["physical_event", "training_half", "feature"],
    )
    ribbons = {}
    for panel in ("all", "both80"):
        sub = directions[directions.panel.eq(panel)].set_index(key.names).loc[key]
        x = sub["contraction_pp"].to_numpy(float).reshape(len(events), 2, len(ESTIMATE_FEATURES)) / 10.0
        y = sub["heldout_slope"].to_numpy(float).reshape(len(events), 2, len(ESTIMATE_FEATURES))
        w = np.ones_like(x)
        gamma, alpha = fit_directions(x, y, w, mult)
        mean_gamma = gamma.mean(axis=1)
        mean_alpha = alpha.mean(axis=1)

        ref = trends_ref.query("weighting=='event_equal'").set_index(["panel", "feature"]).loc[
            [(panel, feat) for feat in ESTIMATE_FEATURES]
        ]
        np.testing.assert_allclose(mean_gamma[0], ref.trend.to_numpy(), atol=1e-12, rtol=0)
        np.testing.assert_allclose(mean_alpha[0], ref.intercept.to_numpy(), atol=1e-12, rtol=0)
        ribbons[panel] = (mean_alpha, mean_gamma)
    return ribbons


def gaussian_kde_1d(samples, grid, bw_scale=1.12):
    """Silverman-rule Gaussian KDE without external scipy dependency."""
    samples = np.asarray(samples, dtype=float)
    std = np.std(samples, ddof=1)
    iqr = np.subtract(*np.percentile(samples, [75, 25]))
    sigma = min(std, iqr / 1.34) if iqr > 0 else std
    bw = bw_scale * 0.9 * sigma * (len(samples) ** (-0.2))
    diffs = (grid[:, None] - samples[None, :]) / bw
    dens = np.exp(-0.5 * diffs**2).mean(axis=1) / (bw * np.sqrt(2.0 * np.pi))
    return dens


def deterministic_swarm_offsets(values, max_jitter=0.046, nbins=14):
    """Deterministic symmetric horizontal beeswarm offsets within local density bins."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    sorted_vals = values[order]
    edges = np.linspace(sorted_vals.min() - 1e-9, sorted_vals.max() + 1e-9, nbins + 1)
    bins = np.digitize(sorted_vals, edges)
    offsets_sorted = np.zeros_like(sorted_vals)
    for b in np.unique(bins):
        idx = np.where(bins == b)[0]
        k = len(idx)
        if k == 1:
            offsets_sorted[idx] = 0.0
        else:
            span = min(max_jitter, 0.015 * (k - 1))
            offsets_sorted[idx] = np.linspace(-span, span, k)
    offsets = np.zeros_like(values)
    offsets[order] = offsets_sorted
    return offsets


def format_ci(val, lo, hi, decimals=2):
    def fmt(num, plus=False):
        if num < 0:
            return f"\u2212{abs(num):.{decimals}f}"
        return f"+{num:.{decimals}f}" if plus else f"{num:.{decimals}f}"

    hi_str = "\u22120.001" if (-0.005 < hi < 0) else fmt(hi, plus=False)
    lo_str = fmt(lo, plus=False)
    return f"{fmt(val, plus=True)} [{lo_str}, {hi_str}]"


def format_signed(num, decimals=2):
    if num < 0:
        return f"\u2212{abs(num):.{decimals}f}"
    return f"+{num:.{decimals}f}"


def style_axes_clean(ax, hide_left=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(not hide_left)
    for sp in ("bottom", "left"):
        if ax.spines[sp].get_visible():
            ax.spines[sp].set_color(SPINE)
            ax.spines[sp].set_linewidth(0.7)
    ax.grid(False, which="both")
    ax.set_axisbelow(True)


def county_tier_correlations(estimates, assignments):
    """Read the 18 sealed correlations and verify their training-side denominators."""
    keys = ["physical_event", "county", "training_half"]
    assert not assignments.duplicated(keys).any()
    assigned = assignments.loc[assignments.county_tier.notna()]
    assert assignments.county_tier.notna().equals(assignments.decline_pp.gt(0))
    assert set(assigned.county_tier) == set(COUNTY_TIERS)
    assert set(assigned.training_half) == {0, 1}
    assert assigned.groupby(["physical_event", "county"]).ngroups == 110
    split_sizes = assigned.groupby(["county_tier", "training_half"]).size()
    assert len(split_sizes) == 6 and split_sizes.eq(36).all()

    groups = assigned.groupby("county_tier")
    support = groups.agg(
        median_pp=("decline_pp", "median"),
        directions=("training_half", "size"),
        events=("physical_event", "nunique"),
    ).loc[list(COUNTY_TIERS)]
    support["units"] = (
        assigned.drop_duplicates(["county_tier", "physical_event", "county"])
        .groupby("county_tier")
        .size()
    )

    scopes = [f"county_{tier}" for tier in COUNTY_TIERS]
    use = estimates.scope.isin(scopes) & estimates.panel.eq("all")
    use &= estimates.weighting.eq("county") & estimates.stat.eq("r")
    rows = estimates.loc[use].set_index(["feature", "scope"], verify_integrity=True)
    assert len(rows) == (len(FAN_FOCAL_TRAITS) + len(FAN_NULL_TRAITS)) * len(scopes)
    assert set(rows.index.get_level_values("feature")) == set(ESTIMATE_FEATURES)
    for tier, scope in zip(COUNTY_TIERS, scopes):
        subset = rows.xs(scope, level="scope")
        for count in ["directions", "events", "units"]:
            assert subset[count].eq(support.loc[tier, count]).all()
    assert ((rows.sim_low <= rows.estimate) & (rows.estimate <= rows.sim_high)).all()
    return rows, support


def plot_outage_diverging_bars(fig, out_all, out_b80, rect=(0.088, 0.580, 0.362, 0.348), heading_pos=(0.020, 0.984), letter="a", legend_anchor=(0.266, 0.506), legend_fontsize=6.1, legend_colspacing=0.80):
    """Vertical staircase diverging bars with paired simultaneous 95% CIs (used in Extended Data Fig. 4a)."""
    panel_heading(fig, heading_pos[0], heading_pos[1], letter, "All-unit outage declines and observation consistency")
    ax = fig.add_axes(list(rect))
    ax.axhline(0, color=ZERO_LINE, lw=0.78, ls=(0, (2.4, 2.4)), zorder=1)

    bar_w = 0.26
    dx = 0.155
    x_pos = np.arange(len(PANEL_A_TRAITS))

    # Verify strict descending staircase order
    ests_check = [float(out_all.loc[k, "estimate"]) for k, _ in PANEL_A_TRAITS]
    assert ests_check == sorted(ests_check, reverse=True)

    for idx, (feat, _) in enumerate(PANEL_A_TRAITS):
        r_all = out_all.loc[feat]
        r_80 = out_b80.loc[feat]
        est_a, lo_a, hi_a = float(r_all.estimate), float(r_all.sim_low), float(r_all.sim_high)
        est_b, lo_b, hi_b = float(r_80.estimate), float(r_80.sim_low), float(r_80.sim_high)
        assert (lo_a <= est_a <= hi_a) and (lo_b <= est_b <= hi_b)

        is_sig = (lo_a > 0) or (hi_a < 0)
        if is_sig:
            if feat == "service_trades_production":
                main_col, soft_col = AMBER_MAIN, AMBER_SOFT
            elif est_a > 0:
                main_col, soft_col = BLUE_MAIN, BLUE_SOFT
            else:
                main_col, soft_col = ROSE_MAIN, ROSE_SOFT
            edge_80 = main_col
            whisker_80 = SLATE_NAVY
        else:
            main_col = NULL_DOT
            soft_col = NULL_SOFT
            edge_80 = "#B4C0C8"
            whisker_80 = "#8E9DA6"

        # 1. Left paired bar: All residents (10,728 tracts)
        xa = idx - dx
        ax.bar(
            xa,
            est_a,
            width=bar_w,
            color=soft_col,
            edgecolor=main_col,
            linewidth=0.75 if is_sig else 0.55,
            alpha=0.88 if is_sig else 0.65,
            zorder=2,
        )
        ax.vlines(
            xa,
            lo_a,
            hi_a,
            color=main_col,
            lw=1.45 if is_sig else 1.05,
            alpha=0.95 if is_sig else 0.75,
            zorder=4,
        )
        ax.plot(
            xa,
            est_a,
            marker="o",
            ms=4.6 if is_sig else 3.9,
            mfc=main_col,
            mec="white",
            mew=0.65,
            ls="none",
            zorder=5,
        )

        # 2. Right paired bar: Consistently observed >=80% days (10,696 tracts)
        xb = idx + dx
        ax.bar(
            xb,
            est_b,
            width=bar_w,
            color="white",
            edgecolor=edge_80,
            linewidth=0.75 if is_sig else 0.55,
            alpha=0.95,
            zorder=2,
        )
        ax.vlines(
            xb,
            lo_b,
            hi_b,
            color=whisker_80,
            lw=1.18 if is_sig else 0.92,
            alpha=0.90 if is_sig else 0.70,
            zorder=4,
        )
        ax.plot(
            xb,
            est_b,
            marker="s",
            ms=3.5 if is_sig else 3.1,
            mfc="white",
            mec=whisker_80,
            mew=0.88,
            ls="none",
            zorder=5,
        )

        # Crisp numeric readout outside the simultaneous 95% CI tip for significant traits
        if is_sig:
            y_tip = hi_a + 0.007 if est_a > 0 else lo_a - 0.007
            va_tip = "bottom" if est_a > 0 else "top"
            ax.text(
                xa,
                y_tip,
                format_signed(est_a, 2),
                ha="center",
                va=va_tip,
                fontsize=6.35,
                fontweight="bold",
                color=main_col,
            )

    # Subtle physical direction cues tucked in completely empty corners
    ax.text(
        5.38,
        0.188,
        "Larger decline \u2191",
        ha="right",
        va="top",
        fontsize=6.25,
        color=TEAL_MAIN,
    )
    ax.text(
        -0.38,
        -0.168,
        "\u2193 Less decline",
        ha="left",
        va="bottom",
        fontsize=6.25,
        color=ROSE_MAIN,
    )

    ax.set(
        xlim=(-0.56, 5.56),
        ylim=(-0.186, 0.212),
        xticks=x_pos,
        xticklabels=[lbl for _, lbl in PANEL_A_TRAITS],
        yticks=[-0.15, -0.10, -0.05, 0, 0.05, 0.10, 0.15, 0.20],
        ylabel="Within-county correlation ($r$)",
    )
    ax.set_yticklabels(["\u22120.15", "", "\u22120.05", "0", "0.05", "", "0.15", ""])
    style_axes_clean(ax, hide_left=False)
    ax.tick_params(axis="x", length=0, labelsize=6.2, pad=3.8)
    ax.tick_params(axis="y", labelsize=6.85, length=2.6, pad=2.3)
    ax.yaxis.label.set_size(7.55)

    a_handles = [
        TriDot(BLUE_MAIN, AMBER_MAIN, ROSE_MAIN),
        Line2D([], [], ls="none", marker="o", ms=4.1, mfc=NULL_DOT, mec="white", mew=0.5),
        Line2D([], [], ls="none", marker="s", ms=3.7, mfc="white", mec=SLATE_NAVY, mew=0.9),
    ]
    fig.legend(
        handles=a_handles,
        labels=["All residents (CI excludes 0)", "CI spans 0", "\u226580% observed days"],
        handler_map={TriDot: TriDotHandler()},
        loc="upper center",
        bbox_to_anchor=legend_anchor,
        ncol=3,
        frameon=False,
        fontsize=legend_fontsize,
        handlelength=1.25,
        handletextpad=0.30,
        columnspacing=legend_colspacing,
        borderaxespad=0.0,
    )


def plot_decline_tertiles(fig, estimates, assignments):
    rows, support = county_tier_correlations(estimates, assignments)
    sd_rows = estimates.loc[
        estimates.scope.eq("county_strong")
        & estimates.panel.eq("all")
        & estimates.weighting.eq("county")
        & estimates.stat.eq("slope_sd")
    ].set_index("feature", verify_integrity=True)
    scopes = [f"county_{tier}" for tier in COUNTY_TIERS]
    positions = np.arange(len(scopes), dtype=float)

    panel_heading(fig, 0.020, 0.984, "a", "Income, occupation and vehicle access")
    ax = fig.add_axes([0.088, 0.580, 0.258, 0.348])
    ax.axhline(0, ls=(0, (2.4, 2.4)), color=ZERO_LINE, lw=0.76, zorder=1)

    for feature in FAN_NULL_TRAITS:
        series = rows.loc[[(feature, s) for s in scopes]]
        r = series.estimate.to_numpy()
        ax.plot(
            positions,
            r,
            ls="-",
            lw=0.92,
            color="#C9D3D9",
            alpha=0.88,
            zorder=2,
        )

    for feature, label, colour, line, dx, label_y in FAN_FOCAL_TRAITS:
        series = rows.loc[[(feature, s) for s in scopes]]
        r = series.estimate.to_numpy()
        lo = series.sim_low.to_numpy()
        hi = series.sim_high.to_numpy()
        sd_pp = float(sd_rows.loc[feature, "estimate"])
        xs = positions + dx

        ax.vlines(
            xs,
            lo,
            hi,
            color=colour,
            lw=1.32,
            alpha=0.74,
            capstyle="round",
            zorder=3,
        )
        ax.plot(
            xs,
            r,
            ls=line,
            lw=2.12,
            color=colour,
            zorder=4,
        )

        excludes_zero = (lo > 0) | (hi < 0)
        for include, face in [(excludes_zero, colour), (~excludes_zero, "white")]:
            ax.scatter(
                xs[include],
                r[include],
                marker="o",
                s=28,
                facecolors=face,
                edgecolors=colour,
                linewidths=1.08,
                zorder=6,
            )

        swatch_ls = (0, (2.6, 1.6)) if line != "-" else "-"
        ax.plot(
            [2.36, 2.57],
            [label_y, label_y],
            ls=swatch_ls,
            lw=1.95,
            color=colour,
            clip_on=False,
            zorder=5,
        )
        ax.text(
            2.62,
            label_y,
            f"{label}\n{format_signed(r[-1])} ({format_signed(sd_pp, 1)} pp/SD)",
            va="center",
            ha="left",
            color=colour,
            fontsize=6.35,
            weight="bold",
            linespacing=1.12,
            clip_on=False,
        )

    ax.text(
        -0.25,
        0.298,
        "Larger decline \u2191",
        ha="left",
        va="top",
        fontsize=6.25,
        color=TEAL_MAIN,
    )
    ax.text(
        -0.25,
        -0.316,
        "\u2193 Less decline",
        ha="left",
        va="bottom",
        fontsize=6.25,
        color=ROSE_MAIN,
    )

    tick_labels = [
        f"{label}\n{median:.1f} pp"
        for label, median in zip(("Mild", "Moderate", "Severe"), support.median_pp)
    ]
    ax.set(
        xlim=(-0.32, 2.32),
        ylim=(-0.336, 0.316),
        xticks=positions,
        xticklabels=tick_labels,
        yticks=[-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3],
        ylabel="Within-county correlation ($r$)",
    )
    ax.set_yticklabels(["\u22120.3", "\u22120.2", "\u22120.1", "0", "0.1", "0.2", "0.3"])
    style_axes_clean(ax)
    ax.tick_params(axis="both", labelsize=6.85, length=2.4, pad=2.0)
    ax.yaxis.label.set_size(7.55)
    ax.set_xlabel("County activity decline tertile", fontsize=7.5, labelpad=4.0, color=DARK)

    keys = [
        Line2D([], [], marker="o", mfc="white", mec=CHARCOAL, mew=0.95, ms=4.2, ls="none"),
        Line2D([], [], marker="o", mfc=CHARCOAL, mec=CHARCOAL, ms=4.1, ls="none"),
        Line2D([], [], marker="|", mfc=CHARCOAL, mec=CHARCOAL, mew=1.25, ms=7.6, alpha=0.82, ls="none"),
        Line2D([], [], color="#C2CDD4", lw=1.15, ls="-"),
    ]
    fig.legend(
        handles=keys,
        labels=["CI spans 0", "CI excludes 0", "Simultaneous 95% CI", "Other 3"],
        loc="upper center",
        bbox_to_anchor=(0.245, 0.506),
        frameon=False,
        ncol=4,
        fontsize=5.95,
        columnspacing=0.68,
        handlelength=1.00,
        handletextpad=0.28,
        borderaxespad=0.0,
    )


def strip_positions_severe(values):
    positions = []
    history = []
    offsets = (0.0, -0.055, 0.055, -0.11, 0.11)
    for value in values:
        nearby = {y for x, y in history if value - x < 0.032}
        offset = next(
            (candidate for candidate in offsets if candidate not in nearby), 0.0
        )
        positions.append(offset)
        history.append((value, offset))
    return np.array(positions)


def plot_severe_county_replication(
    fig,
    root,
    rect=(0.530, 0.120, 0.445, 0.287),
    heading_pos=(0.505, 0.448),
    letter="d",
    legend_bbox=(0.750, 0.674),
    legend_loc="upper center",
    legend_fontsize=5.80,
):
    """Trait-coloured horizontal half-violin + IQR + Feb. 2021 vs other storms across 36 severe county units (>=15 pp)."""
    atlas = root / "source_tables/multi_case_atlas_20261210/county_unit_acs_correlations.csv"
    corr = pd.read_csv(atlas, dtype={"county": str}, float_precision="round_trip")
    key = ["physical_event", "event", "county"]
    cov = corr.pivot(index=key, columns="feature", values="ntract_mean").ge(20)
    inc = corr.loc[corr.feature.eq("household_income")].set_index(key)
    eligible = inc.loc[cov.household_income & inc.mean_decline_pp.ge(15.0)].index
    traits = ("household_income", "service_trades_production", "no_vehicle")
    severe = corr.set_index(key).loc[eligible].reset_index()
    severe = severe.loc[severe.feature.isin(traits)].copy()
    n = severe.groupby(key).ngroups
    assert n == 36

    panel_heading(fig, heading_pos[0], heading_pos[1], letter, "County declines of at least 15 pp")
    ax = fig.add_axes(list(rect))
    style_axes_clean(ax, hide_left=True)
    ax.axvline(0, color=ZERO_LINE, lw=0.80, ls=(0, (2.4, 2.4)), zorder=1)

    feb_id = "february_winter_storm_sequence_20210210"
    specs = [
        ("household_income", "Median household income", "positive", 1, BLUE_MAIN, BLUE_SOFT),
        ("service_trades_production", "Service, trades & production", "negative", -1, AMBER_MAIN, AMBER_SOFT),
        ("no_vehicle", "No household vehicle", "negative", -1, ROSE_MAIN, ROSE_SOFT),
    ]
    for y_base, (feature, title_txt, direction, sign, main_col, soft_col) in zip((2.40, 1.30, 0.20), specs):
        sub = severe.loc[severe.feature.eq(feature)].sort_values(["r_decline", *key])
        vals = sub.r_decline.to_numpy()
        q1, median, q3 = sub.r_decline.quantile([0.25, 0.5, 0.75])

        # Trait-colored horizontal half-violin density cloud above y_base
        x_grid = np.linspace(max(-0.68, vals.min() - 0.08), min(0.68, vals.max() + 0.08), 140)
        dens = gaussian_kde_1d(vals, x_grid, bw_scale=1.05)
        dens_scaled = dens / dens.max() * 0.40
        verts = (
            [(x_grid[0], y_base)]
            + list(zip(x_grid, y_base + dens_scaled))
            + [(x_grid[-1], y_base)]
        )
        ax.add_patch(
            Polygon(
                verts,
                closed=True,
                facecolor=soft_col,
                edgecolor=main_col,
                linewidth=0.80,
                alpha=0.84,
                zorder=2,
            )
        )

        # Trait title + bold directional count badge
        ax.text(-0.68, y_base + 0.53, title_txt, ha="left", va="center", fontsize=6.90, color=TITLE_INK)
        ax.text(
            0.68,
            y_base + 0.53,
            f"{sub.r_decline.mul(sign).gt(0).sum()}/{n} {direction}",
            ha="right",
            va="center",
            fontsize=6.75,
            color=main_col,
            weight="bold",
        )

        # Bold IQR bar + white-rimmed median diamond along the violin base
        ax.plot([q1, q3], [y_base, y_base], c=main_col, lw=2.3, solid_capstyle="round", alpha=0.92, zorder=4)
        ax.scatter(
            [median],
            [y_base],
            s=28,
            marker="D",
            facecolor=main_col,
            edgecolor="white",
            linewidth=0.75,
            zorder=5,
        )

        # Individual 36 county units below baseline: filled = Feb. 2021 winter storm (25), open = other 6 storms (11)
        offsets = strip_positions_severe(vals)
        is_feb = sub.physical_event.eq(feb_id).to_numpy()
        y_pts = (y_base - 0.17) + offsets
        ax.scatter(
            vals[is_feb],
            y_pts[is_feb],
            c=main_col,
            marker="o",
            s=15.5,
            edgecolor="white",
            lw=0.40,
            alpha=0.90,
            zorder=3,
        )
        ax.scatter(
            vals[~is_feb],
            y_pts[~is_feb],
            facecolor="white",
            edgecolor=main_col,
            marker="o",
            s=16.5,
            lw=1.05,
            zorder=4,
        )

    ax.set(
        xlim=(-0.70, 0.705),
        ylim=(-0.15, 3.12),
        yticks=[],
        xlabel="Within-county correlation with observed decline ($r$)",
    )
    ax.xaxis.set_major_locator(MultipleLocator(0.25))
    ax.xaxis.label.set_size(7.45)
    ax.tick_params(axis="x", length=2.5, pad=2.2, labelsize=6.85)

    d_handles = [
        Line2D([], [], ls="none", marker="o", ms=4.2, mfc=SLATE_NAVY, mec="white", mew=0.4, label="Feb. 2021 winter storm (25)"),
        Line2D([], [], ls="none", marker="o", ms=4.2, mfc="white", mec=SLATE_NAVY, mew=1.05, label="Other 6 storms (11)"),
        Line2D([], [], color=SLATE_NAVY, lw=2.0, marker="D", ms=3.8, mfc=SLATE_NAVY, mec="white", mew=0.55, label="Median & IQR"),
    ]
    fig.legend(
        handles=d_handles,
        loc=legend_loc,
        bbox_to_anchor=legend_bbox,
        ncol=3,
        frameon=False,
        fontsize=legend_fontsize,
        handlelength=1.35,
        handletextpad=0.35,
        columnspacing=1.05,
        borderaxespad=0.0,
    )


def severity_alignment_panel(fig, manuscript_root):
    """Panel c: Severity escalation of profile alignment slopes for chi (+0.13 -> +0.51 -> +0.93) vs mu (-0.18 -> -0.68 -> -1.28)."""
    al_path = manuscript_root / "results/gradient_bridge_20261212/alignment.csv"
    al = pd.read_csv(al_path, float_precision="round_trip")
    sub = al.query("weighting == 'county'").set_index(["model", "scope"], verify_integrity=True)

    scopes = ("county_weak", "county_middle", "county_strong")
    x = np.array([0.0, 1.0, 2.0])
    chi_s = np.array([sub.loc[("chi", s), "slope"] for s in scopes])
    chi_lo = np.array([sub.loc[("chi", s), "slope_lo"] for s in scopes])
    chi_hi = np.array([sub.loc[("chi", s), "slope_hi"] for s in scopes])
    mu_s = np.array([sub.loc[("mu", s), "slope"] for s in scopes])
    mu_lo = np.array([sub.loc[("mu", s), "slope_lo"] for s in scopes])
    mu_hi = np.array([sub.loc[("mu", s), "slope_hi"] for s in scopes])
    diff_chi = sub.loc[("chi", "strong_minus_weak")]

    ax = fig.add_axes([0.088, 0.088, 0.365, 0.288])
    style_axes_clean(ax, hide_left=False)

    ax.axhline(0.0, color=ZERO_LINE, lw=0.80, ls=(0, (2.4, 2.2)), zorder=1)
    ax.axhline(1.0, color=BLUE_DOT, lw=0.95, ls=":", zorder=1)
    ax.text(-0.32, 1.05, "1:1 alignment", fontsize=6.15, color=SLATE_NAVY, ha="left", va="bottom", zorder=2)

    mean_grey = "#8C7EA8"
    ax.fill_between(x, chi_lo, chi_hi, color="#90B4CF", alpha=0.30, lw=0, zorder=2)
    ax.fill_between(x, mu_lo, mu_hi, color="#DDD7EA", alpha=0.45, lw=0, zorder=1.5)

    ax.plot(x, mu_s, color=mean_grey, lw=1.70, ls="--", marker="o", ms=4.2, mfc="white", mec=mean_grey, mew=1.05, zorder=3)
    ax.plot(x, chi_s, color=BLUE_MAIN, lw=2.25, ls="-", marker="o", ms=4.8, mfc=BLUE_MAIN, mec="white", mew=0.65, zorder=4)

    halo = [patheffects.withStroke(linewidth=2.0, foreground="white", alpha=0.94)]
    for xi, cv, mv, chi_off, mu_off in [
        (0.0, chi_s[0], mu_s[0], (0, 8), (0, -10)),
        (1.0, chi_s[1], mu_s[1], (-4, 8), (-4, -10)),
        (2.0, chi_s[2], mu_s[2], (-10, -10), (-10, -12)),
    ]:
        ax.annotate(
            f"{cv:+.2f}",
            (xi, cv),
            xytext=chi_off,
            textcoords="offset points",
            ha="right" if xi == 2.0 else "center",
            va="top" if xi == 2.0 else "bottom",
            fontsize=6.75,
            fontweight="bold",
            color=BLUE_MAIN,
            path_effects=halo,
            zorder=6,
        )
        ax.annotate(
            f"\u2212{abs(mv):.2f}",
            (xi, mv),
            xytext=mu_off,
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=6.55,
            fontweight="bold",
            color="#6A5B8E",
            path_effects=halo,
            zorder=6,
        )

    ax.text(
        0.04,
        0.10,
        f"Severe \u2212 mild (\u03c7): +{diff_chi['slope']:.2f} [{diff_chi['slope_lo']:.2f}, {diff_chi['slope_hi']:.2f}]",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.15,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F8FAFB", edgecolor="#D8E2E6", lw=0.60),
        zorder=6,
    )

    ax.set_xlim(-0.38, 2.38)
    ax.set_ylim(-2.45, 1.55)
    ax.set_xticks([0.0, 1.0, 2.0])
    ax.set_xticklabels(["Mild\n1.9 pp", "Moderate\n11.4 pp", "Severe\n36.7 pp"], fontsize=6.90)
    yticks_c = [-2.0, -1.0, 0.0, 1.0]
    ax.set_yticks(yticks_c)
    ax.set_yticklabels(["\u22122.0", "\u22121.0", "0", "1.0"], fontsize=6.85)
    ax.tick_params(length=2.4, pad=2.0)
    ax.set_xlabel("County activity decline tertile", fontsize=7.55, labelpad=3.5, color=DARK)
    ax.set_ylabel("Routine-to-crisis\nalignment slope", fontsize=7.55, labelpad=3.0, color=DARK)

    leg_c = [
        Line2D([], [], marker="o", ms=4.4, mfc=BLUE_MAIN, mec="white", mew=0.45, ls="-", color=BLUE_MAIN, lw=2.0, label=r"Everyday routines ($\chi$, 95% CI)"),
        Line2D([], [], marker="o", ms=4.1, mfc="white", mec=mean_grey, mew=1.0, ls="--", color=mean_grey, lw=1.6, label=r"Daily aggregate ($\mu$, 95% CI)"),
    ]
    fig.legend(
        handles=leg_c,
        loc="upper left",
        bbox_to_anchor=(0.048, 0.415),
        ncol=2,
        frameon=False,
        fontsize=6.15,
        handlelength=1.35,
        handletextpad=0.35,
        columnspacing=0.75,
        borderaxespad=0.0,
    )


def severe_quadrant_showdown_panel(fig, manuscript_root):
    """Panel d: Severe-outage quadrant showdown (Individual Eq. 1: 6/6 signs, r=0.985 vs Tract mean Eq. 1: 1/6, r=-0.388)."""
    gb_path = manuscript_root / "results/gradient_bridge_20261212/gradients.csv"
    grad = pd.read_csv(gb_path, float_precision="round_trip")
    sev = grad.query("weighting == 'county' and metric == 'r' and scope == 'county_strong'").set_index(
        ["feature", "model"], verify_integrity=True
    )

    ax = fig.add_axes([0.595, 0.088, 0.380, 0.288])
    style_axes_clean(ax, hide_left=False)

    xlim_d = (-0.232, 0.215)
    ylim_d = (-0.145, 0.140)
    ax.set_xlim(*xlim_d)
    ax.set_ylim(*ylim_d)

    ax.fill_between([0.0, xlim_d[1]], 0.0, ylim_d[1], color="#EFF5FA", zorder=0)
    ax.fill_between([xlim_d[0], 0.0], ylim_d[0], 0.0, color="#EFF5FA", zorder=0)
    ax.fill_between([0.0, xlim_d[1]], ylim_d[0], 0.0, color="#FBF1F3", zorder=0)
    ax.fill_between([xlim_d[0], 0.0], 0.0, ylim_d[1], color="#FBF1F3", zorder=0)

    ax.axhline(0.0, color=ZERO_LINE, lw=0.82, ls=(0, (2.4, 2.2)), zorder=1)
    ax.axvline(0.0, color=ZERO_LINE, lw=0.82, ls=(0, (2.4, 2.2)), zorder=1)

    ax.text(0.205, 0.128, "Same sign", fontsize=6.05, color=BLUE_MAIN, ha="right", va="top", alpha=0.88, zorder=1.5)
    ax.text(0.205, -0.132, "Reversed sign", fontsize=6.05, color=ROSE_MAIN, ha="right", va="bottom", alpha=0.88, zorder=1.5)

    obs_v = np.array([float(sev.loc[(k, "observed"), "estimate"]) for k, _, _ in ALIGN_TRAITS])
    ind_v = np.array([float(sev.loc[(k, "individual"), "estimate"]) for k, _, _ in ALIGN_TRAITS])
    mean_v = np.array([float(sev.loc[(k, "mean_odds"), "estimate"]) for k, _, _ in ALIGN_TRAITS])

    r_ind = float(np.corrcoef(obs_v, ind_v)[0, 1])
    r_mean = float(np.corrcoef(obs_v, mean_v)[0, 1])
    s_ind = int(np.sum(np.sign(obs_v) == np.sign(ind_v)))
    s_mean = int(np.sum(np.sign(obs_v) == np.sign(mean_v)))
    assert s_ind == 6 and s_mean == 1

    xfit = np.linspace(-0.205, 0.185, 100)
    b1_ind, b0_ind = np.polyfit(obs_v, ind_v, 1)
    b1_mean, b0_mean = np.polyfit(obs_v, mean_v, 1)
    ax.plot(xfit, b0_ind + b1_ind * xfit, color=BLUE_MAIN, lw=1.45, ls="-", alpha=0.72, zorder=2)
    ax.plot(xfit, b0_mean + b1_mean * xfit, color=ROSE_MAIN, lw=1.30, ls="--", alpha=0.72, zorder=2)

    rads = {
        "household_income": 0.0,
        "home_work": -0.28,
        "age_65": 0.28,
        "density": 0.20,
        "service_trades_production": -0.20,
        "no_vehicle": 0.0,
    }
    for ox, iy, my, (key, _, _) in zip(obs_v, ind_v, mean_v, ALIGN_TRAITS):
        ax.annotate(
            "",
            xy=(ox, my),
            xytext=(ox, iy),
            arrowprops=dict(
                arrowstyle="->",
                color="#7E8D96",
                lw=0.80,
                alpha=0.58,
                shrinkA=4.0,
                shrinkB=4.0,
                mutation_scale=6.5,
                connectionstyle=f"arc3,rad={rads[key]}",
            ),
            zorder=3,
        )

    ax.scatter(obs_v, ind_v, s=36, marker="o", facecolor=BLUE_MAIN, edgecolor="white", linewidth=0.65, zorder=5)
    ax.scatter(obs_v, mean_v, s=30, marker="s", facecolor="white", edgecolor=ROSE_MAIN, linewidth=1.15, zorder=5)

    halo = [patheffects.withStroke(linewidth=2.1, foreground="white", alpha=0.94)]
    label_specs = {
        "household_income": (0.145, 0.106, "center", "bottom", "Income"),
        "home_work": (0.106, -0.092, "left", "center", "Work from\nhome"),
        "age_65": (0.072, 0.036, "right", "bottom", "Aged 65+"),
        "density": (-0.112, 0.044, "left", "bottom", "Density"),
        "service_trades_production": (-0.156, 0.044, "right", "bottom", "Service &\ntrades"),
        "no_vehicle": (-0.172, -0.128, "left", "center", "No vehicle"),
    }
    for key, (tx, ty, ha, va, txt) in label_specs.items():
        ax.text(tx, ty, txt, fontsize=6.15, color=DARK, ha=ha, va=va, linespacing=1.08, path_effects=halo, zorder=6)

    leg_d = [
        Line2D([], [], marker="o", ms=4.5, mfc=BLUE_MAIN, mec="white", mew=0.45, ls="-", color=BLUE_MAIN, lw=1.6, label=f"Routines Eq. 1 ({s_ind}/6, $r$ = {r_ind:.3f})"),
        Line2D([], [], marker="s", ms=4.1, mfc="white", mec=ROSE_MAIN, mew=1.10, ls="--", color=ROSE_MAIN, lw=1.4, label=f"Aggregate Eq. 1 ({s_mean}/6, $r$ = \u2212{abs(r_mean):.3f})"),
    ]
    fig.legend(
        handles=leg_d,
        loc="upper left",
        bbox_to_anchor=(0.540, 0.415),
        ncol=2,
        frameon=False,
        fontsize=6.05,
        handlelength=1.25,
        handletextpad=0.30,
        columnspacing=0.60,
        borderaxespad=0.0,
    )

    xticks_d = [-0.2, -0.1, 0.0, 0.1, 0.2]
    ax.set_xticks(xticks_d)
    ax.set_xticklabels([f"\u2212{abs(x):.1f}" if x < 0 else ("0" if x == 0 else f"{x:.1f}") for x in xticks_d], fontsize=6.85)
    yticks_d = [-0.1, 0.0, 0.1]
    ax.set_yticks(yticks_d)
    ax.set_yticklabels(["\u22120.1", "0", "0.1"], fontsize=6.85)
    ax.tick_params(length=2.4, pad=2.0)
    ax.set_xlabel("Observed severe-disruption correlation ($r$)", fontsize=7.55, labelpad=4.0, color=DARK)
    ax.set_ylabel("Calibrated Eq. 1 predicted\ncorrelation ($r$)", fontsize=7.55, labelpad=3.0, color=DARK)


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

    cross_section = pd.read_csv(
        assets.within_tract / "acs_estimates.csv", float_precision="round_trip"
    )
    out_all = cross_section.query(
        "scope=='all' and weighting=='county' and stat=='r' and panel=='all'"
    ).set_index("feature", verify_integrity=True)
    out_b80 = cross_section.query(
        "scope=='all' and weighting=='county' and stat=='r' and panel=='both80'"
    ).set_index("feature", verify_integrity=True)

    directions = pd.read_csv(
        assets.continuous_strength / "event_direction_slopes.csv", float_precision="round_trip"
    )
    event_points = pd.read_csv(
        assets.continuous_strength / "event_points.csv", float_precision="round_trip"
    )
    event_points = event_points[event_points.panel.eq("all")].copy()

    trends_all = pd.read_csv(
        assets.continuous_strength / "continuous_trends.csv", float_precision="round_trip"
    )
    loo = pd.read_csv(
        assets.continuous_strength / "leave_one_event_out.csv", float_precision="round_trip"
    )
    loo_all = loo.query("panel=='all' and weighting=='event_equal'")

    ribbons = replay_bootstrap_draws(directions, trends_all)

    # Balanced 2 x 2 four-genre canvas matching Fig. 3 exact width (7.85 in)
    fig = plt.figure(figsize=(7.85, 7.70), facecolor="white")
    halo = [patheffects.withStroke(linewidth=2.0, foreground="white", alpha=0.94)]

    # ==================================================================
    # Panel a (Top-left): County Decline Tertile Severity Activation
    # ==================================================================
    assignments = pd.read_csv(
        assets.within_tract / "strength_assignment.csv",
        dtype={"county": str},
        float_precision="round_trip",
    )
    plot_decline_tertiles(fig, cross_section, assignments)

    # ==================================================================
    # Panel b (Top-right): Spotlight 18-Disaster Continuous Steepening
    # ==================================================================
    panel_heading(fig, 0.505, 0.984, "b", "Vehicle access gap across all 18 disasters")
    ax_c = fig.add_axes([0.580, 0.580, 0.395, 0.348])

    trends_eq = trends_all[trends_all.weighting.eq("event_equal")].set_index(["panel", "feature"])
    all_alpha, all_gamma = ribbons["all"]
    b80_alpha, b80_gamma = ribbons["both80"]

    feat_c = "no_vehicle"
    fi_c = ESTIMATE_FEATURES.index(feat_c)
    obs_c = event_points[event_points.feature.eq(feat_c)].copy()
    assert len(obs_c) == obs_c.physical_event.nunique() == 18
    obs_c["scored_tracts"] = obs_c["tract_directions"] / 2.0
    obs_c = obs_c.sort_values("scored_tracts", ascending=False, kind="stable")

    xmin_c, xmax_c = obs_c["contraction_pp"].min(), obs_c["contraction_pp"].max()
    xgrid_c = np.linspace(xmin_c, xmax_c, 180)

    boot_c = all_alpha[1:, fi_c][:, None] + all_gamma[1:, fi_c][:, None] * (xgrid_c[None, :] / 10.0)
    lo_c, hi_c = np.quantile(boot_c, [0.025, 0.975], axis=0)
    ax_c.fill_between(xgrid_c, lo_c, hi_c, color=ROSE_SOFT, alpha=0.62, lw=0, zorder=1)
    ax_c.axhline(0, color=ZERO_LINE, lw=0.74, ls=(0, (2.2, 2.2)), zorder=2)

    sub_loo_c = loo_all[loo_all.feature.eq(feat_c)]
    for _, row_l in sub_loo_c.iterrows():
        ax_c.plot(
            xgrid_c,
            row_l["intercept"] + row_l["trend"] * (xgrid_c / 10.0),
            color=ROSE_FAN,
            lw=0.68,
            alpha=0.32,
            zorder=3,
        )

    ax_c.scatter(
        obs_c["contraction_pp"],
        obs_c["heldout_slope"],
        s=bubble_area(obs_c["scored_tracts"]),
        c=ROSE_DOT,
        alpha=0.70,
        edgecolors="white",
        linewidths=0.65,
        zorder=4,
    )

    fit_all_c = all_alpha[0, fi_c] + all_gamma[0, fi_c] * (xgrid_c / 10.0)
    fit_b80_c = b80_alpha[0, fi_c] + b80_gamma[0, fi_c] * (xgrid_c / 10.0)
    ax_c.plot(xgrid_c, fit_all_c, color=ROSE_MAIN, lw=2.1, ls="-", zorder=6)
    ax_c.plot(xgrid_c, fit_b80_c, color=CHARCOAL, lw=1.35, ls=(0, (3.2, 2.0)), zorder=7)

    obs_by_ev_c = obs_c.set_index("physical_event")
    c_labels = [
        ("virginia_snowstorm_20220103", "Virginia snow\n(27 tracts)", -7.5, -1.0, "right", "center", False),
        ("Laura_2020", "Laura\n(42 tracts)", 8.0, 2.0, "left", "center", False),
        ("Isaias_2020_NYC", "Isaias", 13.0, 18.0, "left", "bottom", True),
        ("Nicholas_2021_Houston", "Nicholas", -8.5, -10.5, "right", "top", True),
        ("february_winter_storm_sequence_20210210", "Feb. 2021\nwinter storm", -36.0, -24.0, "right", "top", True),
        ("Ida_2021", "Ida", 1.0, 9.0, "center", "bottom", False),
        ("dorian_2019", "Dorian", -7.0, 0.0, "right", "center", False),
    ]
    for ev_id, label, dx, dy, ha, va, use_leader in c_labels:
        r_ev = obs_by_ev_c.loc[ev_id]
        is_outlier = ev_id in ("virginia_snowstorm_20220103", "Laura_2020")
        arrow_kw = (
            dict(arrowstyle="-", color="#86959D", lw=0.58, shrinkA=1.5, shrinkB=5.5)
            if use_leader
            else None
        )
        ax_c.annotate(
            label,
            xy=(r_ev["contraction_pp"], r_ev["heldout_slope"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=5.85 if is_outlier else 6.20,
            color="#5C6C76" if is_outlier else "#25343C",
            linespacing=1.10,
            arrowprops=arrow_kw,
            path_effects=halo,
            zorder=8,
        )

    reg_c_all = trends_eq.loc[("all", feat_c)]
    ax_c.text(
        0.98,
        0.95,
        f"No household vehicle (per 10 pp)\nSlope: {format_ci(reg_c_all.trend, reg_c_all.sim_low, reg_c_all.sim_high)}",
        transform=ax_c.transAxes,
        ha="right",
        va="top",
        fontsize=6.55,
        color=ROSE_MAIN,
        fontweight="bold",
        linespacing=1.32,
    )

    ax_c.set(
        xlim=(-4.5, 42.2),
        ylim=(-4.85, 3.65),
        xticks=[0, 10, 20, 30, 40],
        yticks=[-4, -2, 0, 2],
        xlabel="Overall local activity decline (percentage points)",
        ylabel="Slope of activity decline\n(pp per 10 pp no vehicle)",
    )
    ax_c.set_yticklabels(["\u22124", "\u22122", "0", "2"])
    style_axes_clean(ax_c, hide_left=False)
    ax_c.tick_params(axis="both", labelsize=6.85, length=2.6, pad=2.3)
    ax_c.xaxis.label.set_size(7.55)
    ax_c.yaxis.label.set_size(7.55)

    # Compact legend under Panel b
    fig.text(0.540, 0.502, "Tracts:", ha="right", va="center", fontsize=6.05, color=DARK)
    c_size_handles = [
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            ms=np.sqrt(bubble_area(n)),
            mfc=ROSE_DOT,
            alpha=0.72,
            mec="white",
            mew=0.45,
            label=f"{n:,}",
        )
        for n in (50, 500, 4000)
    ]
    fig.legend(
        handles=c_size_handles,
        loc="center left",
        bbox_to_anchor=(0.544, 0.502),
        ncol=3,
        frameon=False,
        fontsize=5.95,
        handlelength=1.00,
        handletextpad=0.34,
        columnspacing=0.68,
        borderaxespad=0.0,
    )
    c_fit_handles = [
        Line2D([], [], color=ROSE_MAIN, lw=2.0, ls="-", label="All"),
        Line2D([], [], color=ROSE_FAN, lw=0.75, alpha=0.6, ls="-", label="18 deletions"),
        Patch(facecolor=ROSE_SOFT, edgecolor="none", alpha=0.85, label="95% CI"),
        Line2D([], [], color=CHARCOAL, lw=1.30, ls=(0, (3.2, 2.0)), label="\u226580%"),
    ]
    fig.legend(
        handles=c_fit_handles,
        loc="center left",
        bbox_to_anchor=(0.736, 0.502),
        ncol=4,
        frameon=False,
        fontsize=5.90,
        handlelength=1.00,
        handletextpad=0.22,
        columnspacing=0.44,
        borderaxespad=0.0,
    )

    # ==================================================================
    # Panel c (Bottom-left): Progressive Routine-to-Crisis Alignment
    # Panel d (Bottom-right): Severe-Disruption Quadrant Showdown
    # ==================================================================
    panel_heading(fig, 0.020, 0.448, "c", "Alignment deepens as disruptions intensify")
    panel_heading(fig, 0.505, 0.448, "d", "Severe disruptions: routines vs. aggregates")
    severity_alignment_panel(fig, assets.root)
    severe_quadrant_showdown_panel(fig, assets.root)

    # Save PDF before plot_style.save() closes the figure
    pdf_path = assets.main / "fig_5.pdf"
    png_path = assets.main / "fig_5.png"
    fig.savefig(pdf_path, facecolor="white", metadata={"Creator": "Matplotlib"})
    save(fig, png_path)
    print(f"Saved {png_path} and {pdf_path}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    render(Assets(root))
