"""Render Extended Data Fig. 5 and Supplementary Figs. S1 and S2."""

import argparse
import gzip
import json
from pathlib import Path
import shutil

import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib import cm, colors, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from draw_fig3 import DARK, HAZARDS, panel, style
from framework import COUNTY_PERCENTILES, MAP_SILHOUETTE, county_map_scale
from export_multi_case_atlas import (
    ATLAS,
    BOUNDARIES,
    CORRELATIONS,
    KEY,
    MAPS,
    PROVENANCE,
    SCREEN,
    analysis_support,
    read_csv,
    sha,
)
from extended_catalogue_overview import LOCAL_COL, MISS_BG, OUTSIDE_COL, style_clean
from prepare_multi_case_geometry import CRS, DAILY_FILES, verify_manifest

INK = "#16232B"
MUTED = "#52646F"
SUPPORT_GREY = MAP_SILHOUETTE
TRACT_EDGE = "#D5DCE0"
ZERO = "#8B9CA5"
# Across 1,928 displayed tracts the 95th percentile of |tract - county| is 14.13 pp.
DECLINE_LIMIT_PP = 15
MAP_FIELDS = [
    ("mu", "mu_pct", r"Average local activity ($\mu$)"),
    ("E", "E_pct", r"Everyday fluctuation ($E$)"),
    ("household_income", "household_income_pct", "Median household income"),
    ("decline_pp", "decline_vs_county_pp", "Observed drop vs county"),
]
TRAIT_PALETTE = {
    "household_income": ("#337BAC", "#D5E8F1"),
    "home_work": ("#4E8F9F", "#D9ECF0"),
    "service_trades_production": ("#B08232", "#F6E9CC"),
    "no_vehicle": ("#D5697F", "#F6DCE2"),
}
CASE_MARKERS = ("s", "^", "D")
ED_ASSET = "ed_3"


def gaussian_kde_1d(samples, grid, bw_scale=1.05):
    x = np.asarray(samples, dtype=float)
    n = len(x)
    std = np.std(x, ddof=1) if n > 1 else 0.1
    iqr = np.subtract(*np.percentile(x, [75, 25])) if n > 1 else std
    sigma = min(std, iqr / 1.34) if iqr > 0 else std
    bw = max(0.06, bw_scale * 0.9 * sigma * (n ** (-0.2)))
    diff = (grid[:, None] - x[None, :]) / bw
    dens = np.exp(-0.5 * diff * diff).mean(axis=1) / (bw * np.sqrt(2.0 * np.pi))
    return dens


def event_labels(overview):
    labels = overview.set_index("event", verify_integrity=True).label.to_dict()
    labels.update(
        {
            "february_winter_storm_sequence_20210210": "Feb. 2021 winter storm",
            "midwest_derecho_20211215": "Midwest derecho (2021)",
            "western_wind_fire_system_20200907": "Western wind and fire (2020)",
        }
    )
    return labels


def signed(value, decimals=2):
    return f"{value:+.{decimals}f}".replace("-", "−")


def county_label(case):
    suffix = "Parish" if case.state_abbr == "LA" else "County"
    return f"{case.county_name} {suffix}, {case.state_abbr}"


def map_layer(world, maps, case):
    chosen = maps.loc[
        maps.physical_event.eq(case.physical_event)
        & maps.event.eq(case.event)
        & maps.county.eq(case.county)
    ]
    assert len(chosen) == case.displayable_tracts and chosen.tract.is_unique
    assert chosen.household_income.gt(0).all()
    base = world.loc[world.tract.str.startswith(case.county)]
    joined = base.merge(chosen, on="tract", how="left", validate="one_to_one")
    assert joined.mu.notna().sum() == len(chosen)
    # Keep raw measures for correlations. Grey tracts never enter the ranks.
    for field, display, _ in MAP_FIELDS:
        values = joined[field]
        assert values.count() == case.displayable_tracts
        if field == "decline_pp":
            # Use the county-wide decline in the row heading, before rounding.
            joined[display] = values - case.mean_decline_pp
        else:
            joined[display] = 100 * (values.rank(method="average") - 0.5) / values.count()
    return joined


def map_scales():
    cmap, percentile = county_map_scale()
    limit = DECLINE_LIMIT_PP
    relative = colors.TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    ranks = (percentile, COUNTY_PERCENTILES, [f"{p}th" for p in COUNTY_PERCENTILES])
    drops = (relative, [-limit, 0, limit], [f"−{limit} pp", "0", f"+{limit} pp"])
    return cmap, {
        field: drops if field == "decline_pp" else ranks for field, _, _ in MAP_FIELDS
    }


def draw_tract_map(ax, tracts, field, norm, cmap, bounds, scale_bar=False):
    observed = tracts[field].notna()
    if (~observed).any():
        tracts.loc[~observed].plot(
            ax=ax, color=SUPPORT_GREY, edgecolor=TRACT_EDGE, linewidth=0.22
        )
    tracts.loc[observed].plot(
        column=field, ax=ax, cmap=cmap, norm=norm, edgecolor="#FFFFFF", linewidth=0.18
    )
    xmin, ymin, xmax, ymax = bounds
    width, height = xmax - xmin, ymax - ymin
    ax.set(
        xlim=(xmin - 0.022 * width, xmax + 0.022 * width),
        ylim=(ymin - 0.145 * height, ymax + 0.025 * height),
    )
    ax.set_aspect("equal", anchor="C")
    ax.set_axis_off()
    ax.grid(False)
    if scale_bar:
        km = max(k for k in (1, 2, 5, 10, 20, 30, 50, 100) if k * 1000 <= width * 0.26)
        start, y = xmin, ymin - 0.062 * height
        ax.plot([start, start + 1000 * km], [y, y], color=DARK, lw=0.95)
        ax.annotate(
            f"{km} km",
            (start + 1000 * km, y),
            xytext=(3, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=6.0,
        )


def map_grid(fig, cases, maps, world, events, top, bottom):
    left_edge, col_width = 0.039, 0.231
    cmap, scales = map_scales()
    # One key per column with the same physical height in both figures.
    inch = 1.0 / fig.get_figheight()
    for column, (field, _, title) in enumerate(MAP_FIELDS):
        x = left_edge + column * col_width
        fig.text(
            x + 0.5 * col_width,
            top + 0.011,
            title,
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=INK,
            weight="bold",
        )
        norm, ticks, labels = scales[field]
        bar_ax = fig.add_axes(
            [x + 0.032, top - 0.012 * inch, col_width - 0.064, 0.046 * inch]
        )
        scale = fig.colorbar(
            cm.ScalarMappable(norm=norm, cmap=cmap),
            cax=bar_ax,
            orientation="horizontal",
            ticks=ticks,
            extend="both",
            extendfrac=0.065,
        )
        scale.solids.set_rasterized(False)
        scale.set_ticklabels(labels)
        scale.outline.set_visible(False)
        scale.ax.tick_params(labelsize=6.55, length=1.6, pad=1)

    top -= 0.185 * inch
    row_height = (top - bottom) / len(cases)
    for row, case in enumerate(cases.itertuples(index=False)):
        y_top = top - row * row_height
        dense = len(cases) > 3
        if row > 0:
            fig.add_artist(
                Line2D(
                    [left_edge, 0.961],
                    [y_top + 0.008 * row_height, y_top + 0.008 * row_height],
                    transform=fig.transFigure,
                    color="#E5ECEF",
                    lw=0.65,
                )
            )
        tracts = map_layer(world, maps, case)
        # The southern parish extends far beyond the populated tracts. Keep
        # the same support-based extent in all four Jefferson panels.
        if case.county == "22051" and case.physical_event == "Ida_2021":
            bounds = tracts.loc[tracts.mu.notna()].total_bounds
        else:
            bounds = tracts.total_bounds
        accent = HAZARDS[case.hazard_group][1]
        fig.text(
            left_edge - 0.005,
            y_top - 0.028 * row_height,
            "●",
            color=accent,
            va="top",
            fontsize=6.8,
        )
        label = f"{county_label(case)}   ·   {events[case.physical_event]}"
        fig.text(
            left_edge + 0.014,
            y_top - 0.018 * row_height,
            label,
            color=INK,
            va="top",
            fontsize=7.85 if dense else 7.95,
            weight="bold",
        )
        fig.text(
            0.960,
            y_top - 0.026 * row_height,
            f"{case.displayable_tracts} tracts  ·  {case.mean_decline_pp:.1f} pp county decline",
            ha="right",
            va="top",
            color=MUTED,
            fontsize=6.8 if dense else 6.9,
        )
        for column, (field, display, _) in enumerate(MAP_FIELDS):
            x = left_edge + column * col_width
            norm = scales[field][0]
            ax = fig.add_axes(
                [
                    x + 0.005,
                    y_top - 0.845 * row_height,
                    col_width - 0.010,
                    0.719 * row_height,
                ]
            )
            draw_tract_map(ax, tracts, display, norm, cmap, bounds, scale_bar=column == 0)
            if field == "household_income":
                median_k = tracts.household_income.median() / 1000
                subtitle = f"Median across tracts · ${median_k:.0f}k"
                sub_col = MUTED
                sub_w = "normal"
            else:
                r_val = float(tracts[field].corr(tracts.household_income))
                subtitle = f"r = {signed(r_val)} with income"
                if r_val >= 0.12:
                    sub_col = "#337BAC"
                    sub_w = "bold"
                elif r_val <= -0.12:
                    sub_col = "#C85A70"
                    sub_w = "bold"
                else:
                    sub_col = MUTED
                    sub_w = "normal"
            fig.text(
                x + col_width / 2,
                y_top - 0.866 * row_height,
                subtitle,
                ha="center",
                va="top",
                fontsize=6.45 if dense else 6.65,
                color=sub_col,
                weight=sub_w,
            )


def support_key():
    return Patch(fc=SUPPORT_GREY, ec=TRACT_EDGE, lw=0.5, label="Insufficient support")


def hazard_keys():
    return [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=4.8,
            mec="white",
            mew=0.45,
            mfc=colour,
            label=label,
        )
        for label, colour in HAZARDS.values()
    ]


def strip_positions(values, gap=0.035):
    """Spread close points vertically with a fixed deterministic spacing."""
    positions = []
    history = []
    offsets = (0.0, 0.09, -0.09, 0.18, -0.18, 0.27, -0.27)
    for value in values:
        nearby = {y for x, y in history if value - x < gap}
        offset = next(
            (candidate for candidate in offsets if candidate not in nearby), 0.0
        )
        positions.append(offset)
        history.append((value, offset))
    return np.array(positions)


def plot_baseline(fig, baseline_all, cases):
    panel(fig, 0.039, 0.362, "b", "Socioeconomic shifts across 91 county units before disasters")
    n = baseline_all.groupby(KEY).ngroups
    ax = fig.add_axes([0.056, 0.098, 0.892, 0.232])
    style_clean(ax, hide_left=True)
    ax.axvline(0, color=ZERO, lw=0.82, linestyle=(0, (2.4, 2.4)), zorder=1)
    specs = [
        ("household_income", "Median household income", "higher", 1),
        ("home_work", "Working from home", "higher", 1),
        ("service_trades_production", "Service, trades & production", "lower", -1),
        ("no_vehicle", "No household vehicle", "lower", -1),
    ]
    case_lookup = {
        (r.physical_event, r.event, r.county): marker
        for r, marker in zip(cases.itertuples(), CASE_MARKERS)
    }
    xgrid = np.linspace(-1.38, 1.38, 260)
    row_centers = (3.40, 2.34, 1.28, 0.22)
    for y, (feature, title, direction, sign) in zip(row_centers, specs):
        sub = baseline_all.loc[baseline_all.feature.eq(feature)].copy()
        sub["shift"] = sub.r_E - sub.r_mu
        sub = sub.sort_values(["shift", *KEY])
        vals = sub["shift"].to_numpy(dtype=float)
        q1, median, q3 = np.quantile(vals, [0.25, 0.5, 0.75])
        edge_col, fill_col = TRAIT_PALETTE[feature]

        # Subtle horizontal baseline guide per row
        ax.axhline(y, color="#E7EDF0", lw=0.65, zorder=0)

        # Trait-colored horizontal upper half-violin density cloud
        dens = gaussian_kde_1d(vals, xgrid, bw_scale=1.02)
        if dens.max() > 0:
            dens = dens / dens.max() * 0.46
        lo_g, hi_g = vals.min() - 0.06, vals.max() + 0.06
        mask = (xgrid >= lo_g) & (xgrid <= hi_g)
        ax.fill_between(
            xgrid[mask],
            y,
            y + dens[mask],
            color=fill_col,
            alpha=0.82,
            lw=0,
            zorder=2,
        )
        ax.plot(xgrid[mask], y + dens[mask], color=edge_col, lw=1.05, alpha=0.92, zorder=3)

        # Compact, quiet trait-colored dot strip just beneath baseline (transparent 91 units)
        offsets = strip_positions(vals, gap=0.042)
        is_case = np.array([(r.physical_event, r.event, r.county) in case_lookup for r in sub.itertuples(index=False)])
        non_case = sub.loc[~is_case]
        non_off = offsets[~is_case]
        ax.scatter(
            non_case["shift"],
            y - 0.145 + non_off * 0.28,
            c=edge_col,
            s=8.5,
            alpha=0.38,
            edgecolors="none",
            zorder=2,
        )

        # Bold IQR bar + crisp median diamond right on baseline
        ax.plot([q1, q3], [y, y], c=edge_col, lw=2.55, solid_capstyle="round", zorder=4)
        ax.scatter(
            [median],
            [y],
            marker="D",
            s=30,
            facecolor=edge_col,
            edgecolor="white",
            linewidth=0.70,
            zorder=5,
        )

        # Bold mapped case markers on top so the 3 Panel a counties stand out cleanly
        for row in sub.loc[is_case].itertuples(index=False):
            mk = case_lookup[(row.physical_event, row.event, row.county)]
            ax.scatter(
                row.shift,
                y,
                c=HAZARDS[row.hazard_group][1],
                marker=mk,
                s=34,
                edgecolor=INK,
                lw=0.80,
                alpha=0.98,
                zorder=6,
            )

        ax.text(
            -1.39, y + 0.56, title, ha="left", va="center", fontsize=7.45, color=INK, weight="bold"
        )
        ax.text(
            1.39,
            y + 0.56,
            f"{sub['shift'].mul(sign).gt(0).sum()}/{n} {direction}  (median {signed(median)})",
            ha="right",
            va="center",
            fontsize=7.0,
            color=edge_col,
            weight="bold",
        )
    ax.set(
        xlim=(-1.42, 1.42),
        ylim=(-0.28, 4.18),
        yticks=[],
        xlabel=r"Baseline correlation shift ($r_E - r_\mu$)",
    )
    ax.xaxis.set_major_locator(MultipleLocator(0.25))
    ax.xaxis.label.set_size(8.0)
    ax.tick_params(axis="x", length=2.4, pad=2, labelsize=7.2)
    case_keys = [
        Line2D(
            [],
            [],
            ls="",
            marker=m,
            ms=4.5,
            mec=INK,
            mfc=HAZARDS[c.hazard_group][1],
            mew=0.75,
            label=c.county_name,
        )
        for c, m in zip(cases.itertuples(index=False), CASE_MARKERS)
    ]
    case_keys.append(
        Line2D(
            [],
            [],
            ls="-",
            color="#5C6C76",
            lw=2.2,
            marker="D",
            ms=4.2,
            mfc="#5C6C76",
            mec="white",
            mew=0.6,
            label="Median & IQR (91 units)",
        )
    )
    fig.legend(
        handles=case_keys,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.028),
        ncol=4,
        frameon=False,
        fontsize=6.85,
        handlelength=1.45,
        handletextpad=0.42,
        columnspacing=1.15,
    )


def extended_data(cases, maps, world, baseline, severe, events):
    fig = plt.figure(figsize=(7.7, 8.30), facecolor="white")
    panel(fig, 0.039, 0.986, "a", "Baseline activity, income and measured declines")
    fig.legend(
        handles=[support_key()],
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.974, 0.989),
        fontsize=7.05,
        handlelength=1.05,
    )
    map_grid(fig, cases, maps, world, events, top=0.912, bottom=0.394)
    plot_baseline(fig, baseline, cases)
    fig.legend(
        handles=hazard_keys(),
        loc="lower center",
        bbox_to_anchor=(0.50, 0.002),
        ncol=4,
        frameon=False,
        fontsize=7.15,
        handletextpad=0.19,
        columnspacing=1.45,
    )
    return fig


def spatial_atlas(cases, maps, world, events):
    fig = plt.figure(figsize=(7.7, 10.25), facecolor="white")
    fig.legend(
        handles=[support_key()],
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.974, 0.989),
        fontsize=7.05,
        handlelength=1.05,
    )
    map_grid(fig, cases, maps, world, events, top=0.934, bottom=0.046)
    fig.legend(
        handles=hazard_keys(),
        loc="lower center",
        bbox_to_anchor=(0.50, 0.008),
        ncol=4,
        frameon=False,
        fontsize=7.15,
        handletextpad=0.19,
        columnspacing=1.45,
    )
    return fig


def daily_events(screen, daily):
    """Use the ED5 time window and order the full primary sample by hazard and peak."""
    cohort = (
        screen[["physical_event", "hazard_group"]]
        .drop_duplicates()
        .rename(columns={"physical_event": "event"})
    )
    assert len(cohort) == 18 and cohort.event.is_unique
    selected = daily.merge(cohort, on="event", validate="many_to_one")
    assert (
        selected.groupby("event").size().eq(22).all()
        and not selected.duplicated(["event", "day_from_physical"]).any()
    )
    eligible = selected.loc[
        selected.both_halves_observed & selected.day_from_physical.between(-3, 14)
    ]
    peaks = eligible.groupby("event").inside_out_net_pp.min().rename("min_local")
    cohort = cohort.merge(peaks, on="event", validate="one_to_one")
    assert len(cohort) == 18
    cohort["hazard_order"] = cohort.hazard_group.map(
        {name: i for i, name in enumerate(HAZARDS)}
    )
    order = cohort.sort_values(["hazard_order", "min_local", "event"])
    return selected, order


def daily_atlas(screen, daily, events):
    selected, order = daily_events(screen, daily)
    fig = plt.figure(figsize=(7.8, 8.85), facecolor="white")
    # Two-tier vertical scale so moderate, winter, wind & flood disasters get 3.1x magnification
    gs_top = fig.add_gridspec(
        2, 3, left=0.104, right=0.975, top=0.868, bottom=0.630, hspace=0.52, wspace=0.14
    )
    gs_bot = fig.add_gridspec(
        4, 3, left=0.104, right=0.975, top=0.536, bottom=0.072, hspace=0.52, wspace=0.14
    )
    fig.text(
        0.104,
        0.899,
        "Full amplitude scale (\u221282 to +86 pp)  ·  Major hurricanes",
        ha="left",
        va="bottom",
        fontsize=7.3,
        color=MUTED,
        style="italic",
    )
    fig.add_artist(
        Line2D(
            [0.104, 0.975],
            [0.588, 0.588],
            transform=fig.transFigure,
            color="#D7E1E6",
            lw=0.80,
            ls="--",
        )
    )
    fig.text(
        0.104,
        0.568,
        "Zoomed vertical scale (\u221238 to +16 pp, 3.1\u00d7 magnification)  ·  Moderate cyclones, winter, wind & flood",
        ha="left",
        va="bottom",
        fontsize=7.3,
        color="#337BAC",
        weight="bold",
    )

    days = np.arange(-7, 15)
    for idx, event in enumerate(order.itertuples(index=False)):
        r, c = divmod(idx, 3)
        ax = fig.add_subplot(gs_top[r, c] if r < 2 else gs_bot[r - 2, c])
        style_clean(ax, hide_left=c != 0)
        sub = (
            selected.loc[selected.event.eq(event.event)]
            .set_index("day_from_physical")
            .reindex(days)
        )
        assert sub.event.notna().all()
        miss = ~sub.both_halves_observed.to_numpy(bool)
        for day in days[miss]:
            ax.axvspan(day - 0.5, day + 0.5, color=MISS_BG, lw=0, zorder=0)
        ax.axvline(0, ls=":", color=ZERO, lw=0.8, zorder=2)
        ax.axhline(0, color="#CDD6DB", lw=0.65, zorder=1)
        for source, colour in (("inside_out", LOCAL_COL), ("away", OUTSIDE_COL)):
            h0 = sub[f"{source}_half0_pp"].where(~miss).to_numpy()
            h1 = sub[f"{source}_half1_pp"].where(~miss).to_numpy()
            mid = sub[f"{source}_net_pp"].where(~miss).to_numpy()
            np.testing.assert_allclose(mid[~miss], ((h0 + h1) / 2)[~miss], rtol=0, atol=1e-12)
            ax.fill_between(
                days,
                0.0,
                mid,
                color=colour,
                alpha=0.13,
                lw=0,
                zorder=1,
            )
            ax.fill_between(
                days,
                np.minimum(h0, h1),
                np.maximum(h0, h1),
                color=colour,
                alpha=0.24,
                lw=0,
                zorder=2,
            )
            ax.plot(
                days,
                mid,
                color=colour,
                lw=1.45,
                zorder=3,
            )
        colour = HAZARDS[event.hazard_group][1]
        ax.set_title(
            events[event.event],
            loc="left",
            pad=6.2,
            fontsize=8.15,
            weight="bold",
            color=INK,
        )
        ax.plot(
            [0.0, 1.0],
            [1.016, 1.016],
            transform=ax.transAxes,
            clip_on=False,
            color=colour,
            lw=1.20,
            solid_capstyle="butt",
        )
        if r < 2:
            ax.set(
                xlim=(-7.5, 14.5),
                ylim=(-82, 86),
                xticks=[-7, 0, 7, 14],
                yticks=[-60, 0, 60],
            )
            ax.set_yticklabels(["\u221260", "0", "60"])
        else:
            ax.set(
                xlim=(-7.5, 14.5),
                ylim=(-38, 16),
                xticks=[-7, 0, 7, 14],
                yticks=[-30, 0, 15],
            )
            ax.set_yticklabels(["\u221230", "0", "15"])
        ax.tick_params(
            axis="x", length=2.1, pad=1.5, labelbottom=(r == 1 or r == 5), labelsize=7.2
        )
        ax.tick_params(
            axis="y",
            left=c == 0,
            labelleft=c == 0,
            length=2.1,
            pad=1.6,
            labelsize=7.25,
        )
    keys = [
        Line2D([], [], color=LOCAL_COL, lw=1.75, label="Local activity"),
        Line2D([], [], color=OUTSIDE_COL, lw=1.75, label="Outside travel"),
        Patch(fc=MISS_BG, label="Missing observation day"),
    ]
    fig.legend(
        handles=keys,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.986),
        ncol=3,
        frameon=False,
        fontsize=8.0,
        handletextpad=0.45,
        columnspacing=1.6,
    )
    fig.legend(
        handles=hazard_keys(),
        loc="upper center",
        bbox_to_anchor=(0.54, 0.950),
        ncol=4,
        frameon=False,
        fontsize=7.15,
        handletextpad=0.19,
        columnspacing=1.45,
    )
    fig.text(
        0.028,
        0.48,
        "Net activity change (pp)",
        ha="center",
        va="center",
        rotation=90,
        fontsize=8.5,
        color=DARK,
    )
    fig.text(
        0.540, 0.032, "Days from disaster onset", ha="center", fontsize=8.5, color=DARK
    )
    return fig


def figure_inputs(bundle):
    verify_manifest(bundle, (SCREEN, MAPS, CORRELATIONS, BOUNDARIES, PROVENANCE))
    screen, maps, correlations = (
        read_csv(bundle / name) for name in (SCREEN, MAPS, CORRELATIONS)
    )
    world = gpd.GeoDataFrame.from_features(
        json.loads(gzip.decompress((bundle / BOUNDARIES).read_bytes())), crs=CRS
    )
    baseline_inc, severe = analysis_support(correlations)
    soc_traits = (
        "household_income",
        "home_work",
        "service_trades_production",
        "no_vehicle",
    )
    baseline = (
        correlations.set_index(KEY)
        .loc[baseline_inc.set_index(KEY).index]
        .reset_index()
    )
    baseline = baseline.loc[baseline.feature.isin(soc_traits)].copy()
    assert baseline.groupby("feature").size().eq(91).all()
    ed_cases = screen.loc[screen.selected_ed2.notna()].sort_values("selected_ed2")
    supplement = screen.loc[screen.selected_supp_s1.notna()].sort_values(
        "selected_supp_s1"
    )
    assert (
        len(ed_cases) == 3
        and len(supplement) == 7
        and supplement.hazard_group.nunique() == 4
    )
    return screen, maps, world, baseline, severe, ed_cases, supplement


def save_figure(fig, destination, stem):
    destination.mkdir(parents=True, exist_ok=True)
    png = destination / f"{stem}.png"
    fig.savefig(png, dpi=320, facecolor="white")
    # Embed TrueType text to preserve minus signs in copied colour-bar labels.
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(
            destination / f"{stem}.pdf",
            facecolor="white",
            metadata={"Creator": "Matplotlib / FFR figure sources", "CreationDate": None},
        )
    plt.close(fig)
    return png


def render_extended_data(bundle, overview, destination):
    """Extended Data Fig. 5 entry point used by the Fig. 4 renderer."""
    style()
    _, maps, world, baseline, severe, ed_cases, _ = figure_inputs(bundle)
    provenance = json.loads((bundle / PROVENANCE).read_text())
    assert sha(overview) == provenance["daily_source_sha256"][overview.name]
    fig = extended_data(
        ed_cases, maps, world, baseline, severe, event_labels(read_csv(overview))
    )
    return save_figure(fig, destination, ED_ASSET)


def render(bundle, daily_sources, destination):
    style()
    screen, maps, world, baseline, severe, ed_cases, supp_cases = figure_inputs(bundle)
    provenance = json.loads((bundle / PROVENANCE).read_text())
    for name in DAILY_FILES:
        assert (
            sha(daily_sources / name) == provenance["daily_source_sha256"][name]
        ), name
    events = event_labels(read_csv(daily_sources / "ed1_event_overview.csv"))
    daily = read_csv(daily_sources / "ed1_event_daily.csv")
    figures = [
        (extended_data(ed_cases, maps, world, baseline, severe, events), ED_ASSET),
        (spatial_atlas(supp_cases, maps, world, events), "supp_fig_1"),
        (daily_atlas(screen, daily, events), "supp_fig_2"),
    ]
    for fig, stem in figures:
        save_figure(fig, destination, stem)
        print(f"Saved {destination / (stem + '.png')} and {destination / (stem + '.pdf')}")


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[2]
    source = repo / "data/source_tables"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=source / ATLAS)
    parser.add_argument(
        "--daily-sources", type=Path, default=source / "people_place_figures_20261203"
    )
    parser.add_argument(
        "--destination", type=Path, default=repo / "outputs/figures"
    )
    args = parser.parse_args()
    render(args.bundle, args.daily_sources, args.destination)
