"""Draw Figure 3 (ordinary-time everyday routines, benchmark gains and tract RMSE reduction) and Extended Data."""

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, colors, cm, patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from prepare_fig3b_gain import digest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
from framework import HAZARDS
from extended_rule_alignment import TRAITS as ALIGN_TRAITS, load_alignment_data
from plot_style import Assets

DARK = "#273C47"
GREY = "#EEF2F4"
PALETTE = colors.LinearSegmentedColormap.from_list(
    "baseline_dispersion", ["#fff4d3", "#bddabc", "#80b8aa", "#3c8c8d", "#165664", "#153749"]
)
NORM = colors.Normalize(0, 0.09)
# Unified Nature Climate Change / Communications / Methods / Immunology palette (matching Fig. 1)
TEAL = "#337BAC"           # Nature Climate Change deep oceanic blue
TEAL_LIGHT = "#90B4CF"     # Nature Climate Change mist blue
SLATE_NAVY = "#4C6C9A"     # Nature Communications slate navy
ROSE = "#D5697F"           # Nature Methods / Cell Systems rose
ROSE_SOFT = "#E9B6BE"      # Nature Immunology soft rose
SAGE = "#A7C4A3"           # Nature Communications sage
MEAN_GREY = "#8C7EA8"      # Soft harmonised lavender-slate (derived from #B9A7D6)
CHARCOAL = "#3B4F5C"
LAVENDER = "#8F7BB8"
DIV_STOPS = ["#D5697F", "#E9B6BE", "#FAF8F5", "#90B4CF", "#337BAC"]
MU_STOPS = ["#F4F1FA", "#C9BBE6", "#8E7DB7", "#4F3F75"]
FEATURES = [
    ("household_income", "Median household income"),
    ("home_work", "Working from home"),
    ("service_trades_production", "Service, trades & production"),
    ("no_vehicle", "No household vehicle"),
    ("age_65", "Residents aged 65+"),
    ("density", "Population density"),
]


def style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8.3,
            "axes.titlesize": 9.3,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.linewidth": 0.7,
            "axes.edgecolor": "#788890",
            "xtick.color": DARK,
            "ytick.color": DARK,
            "axes.labelcolor": DARK,
            "text.color": DARK,
            "savefig.facecolor": "white",
        }
    )


def panel(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=11.6, fontweight="bold", va="top", color="#16232B")
    fig.text(
        x + 0.026,
        y - 0.002,
        title,
        fontsize=9.45,
        fontweight="bold",
        va="top",
        color="#16232B",
    )


def forest_axes(ax):
    ax.axvline(0, color="#6D7D86", lw=0.85, ls=(0, (2.5, 2.5)), zorder=2)
    ax.grid(False, which="both")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def geometry(data):
    payload = json.loads(
        gzip.decompress((data / "case_boundaries_2019.geojson.gz").read_bytes())
    )
    return gpd.GeoDataFrame.from_features(payload, crs=4326).to_crs(5070)


def load_map(data, world, role):
    raw = pd.read_csv(
        data / (role + "_case_map.csv"), dtype={"tract": str, "county": str}
    )
    base = world[world.tract.str.startswith(raw.county.iloc[0])].copy()
    g = base.merge(raw, on="tract", validate="one_to_one", how="left")
    return g


def draw_map(ax, g, field, norm, palette, km=None, zoom=False):
    valid = g[g[field].notna()]
    g.plot(ax=ax, color=GREY, edgecolor="white", linewidth=0.20)
    valid.plot(
        column=field, ax=ax, cmap=palette, norm=norm, edgecolor="white", linewidth=0.22
    )
    outline = g.geometry.union_all()
    gpd.GeoSeries([outline], crs=g.crs).boundary.plot(
        ax=ax, color="#7D8A90", linewidth=0.55
    )
    xmin, ymin, xmax, ymax = (valid if zoom else g).total_bounds
    dx, dy = xmax - xmin, ymax - ymin
    ax.set_xlim(xmin - 0.03 * dx, xmax + 0.03 * dx)
    ax.set_ylim(ymin - 0.04 * dy, ymax + 0.04 * dy)
    ax.set_aspect("equal")
    ax.axis("off")
    if km is not None:
        start = xmin + 0.035 * dx
        y = ymin + 0.015 * dy
        m = 1000 * km
        ax.plot([start, start + m], [y, y], color=DARK, lw=1.45, zorder=4)
        ax.text(
            start + m / 2,
            y + dy * 0.025,
            f"{km} km",
            ha="center",
            va="bottom",
            fontsize=6.9,
            bbox=dict(boxstyle="square,pad=.08", fc="white", ec="none", alpha=0.88),
        )


def bar(fig, box, norm, palette, ticks, label):
    cax = fig.add_axes(box)
    cb = fig.colorbar(
        cm.ScalarMappable(norm=norm, cmap=palette),
        cax=cax,
        orientation="horizontal",
        ticks=ticks,
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7.1, length=2, pad=1)
    cb.set_label(label, fontsize=7.7, labelpad=1.4)


def association_forest(fig, ax, result):
    """Panel a: Clean single-layer simultaneous 95% CI forest plot with soft mechanism bands."""
    profiles = pd.read_csv(
        result / "continuous_acs_profiles.csv", float_precision="round_trip"
    )
    profiles = profiles.query("roster==118 and weighting=='county'").set_index(
        ["feature", "outcome"], verify_integrity=True
    )
    assert len(profiles) == 24
    rows = np.array([6.40, 5.38, 4.02, 3.00, 1.64, 0.62])
    keys, labels = zip(*FEATURES)

    # Subtle mechanism grouping backdrop bands (no cramped inner text labels)
    ax.axhspan(4.80, 6.98, color="#F3F8FA", zorder=0)  # Flexible resources
    ax.axhspan(2.42, 4.60, color="#FAF4F6", zorder=0)  # Fixed schedule constraints

    metrics = [
        ("mu", r"Daily aggregate ($\mu$)", MEAN_GREY, "o", 0.24, "white", 3.8, 1.15),
        ("E", "Everyday fluctuation ($E$)", TEAL, "o", 0.0, TEAL, 5.0, 1.75),
        ("chi", r"Expected decline ($\chi$)", SLATE_NAVY, "D", -0.24, SLATE_NAVY, 3.8, 1.45),
    ]
    handles = []
    for outcome, label, color, marker, shift, face, ms, lw in metrics:
        records = profiles.loc[[(key, outcome) for key in keys]]
        sim_lo = records.simultaneous_low.to_numpy()
        sim_hi = records.simultaneous_high.to_numpy()
        r = records.r.to_numpy()
        assert np.all((sim_lo <= r) & (r <= sim_hi))

        ax.hlines(
            rows + shift,
            sim_lo,
            sim_hi,
            color=color,
            lw=lw,
            alpha=0.80 if outcome == "mu" else 0.94,
            zorder=3 if outcome == "mu" else 4,
        )
        ax.plot(
            r,
            rows + shift,
            marker=marker,
            mfc=face,
            mec="white" if outcome == "E" else color,
            mew=0.75 if outcome == "E" else 0.90,
            ls="none",
            ms=ms,
            zorder=6 if outcome == "E" else 5,
        )
        handles.append(
            Line2D(
                [],
                [],
                marker=marker,
                mfc=face,
                mec=color,
                mew=0.85,
                color=color,
                lw=1.35,
                ls="-",
                ms=4.1,
                label=label,
            )
        )

    ax.set(
        yticks=rows,
        yticklabels=labels,
        ylim=(-0.02, 7.05),
        xlim=(-0.45, 0.45),
        xticks=[-0.4, -0.2, 0, 0.2, 0.4],
        xlabel="Within-county correlation ($r$)",
    )
    forest_axes(ax)
    ax.tick_params(axis="y", labelsize=7.2, pad=3.2)
    ax.tick_params(axis="x", labelsize=7.0)
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.018, 0.942),
        ncol=3,
        frameon=False,
        fontsize=6.35,
        handlelength=1.05,
        handletextpad=0.32,
        columnspacing=0.62,
        borderaxespad=0.0,
    )


def bubble_area(tracts):
    """Marker area in square points, with a visible minimum for small counties."""
    return 7.0 + 0.12 * np.asarray(tracts)


def county_income_panel(fig, figure_inputs=None):
    """Panel b: County-by-county pre-disaster income correlation for E versus mu (n = 91 units)."""
    if figure_inputs is None:
        figure_inputs = Path(__file__).resolve().parents[2] / "data/source_tables"
    atlas_dir = figure_inputs / "multi_case_atlas_20261210"
    corr_path = atlas_dir / "county_unit_acs_correlations.csv"
    marks = dict(
        (file, checksum)
        for checksum, file in (
            line.split(maxsplit=1)
            for line in (atlas_dir / "SHA256SUMS").read_text().splitlines()
        )
    )
    assert digest(corr_path) == marks[corr_path.name]
    all_corr = pd.read_csv(
        corr_path,
        dtype={"county": str},
        float_precision="round_trip",
    )
    points = (
        all_corr.loc[
            all_corr.feature.eq("household_income") & all_corr.ntract_mean.ge(20)
        ]
        .dropna(subset=["r_mu", "r_E"])
        .sort_values("ntract_mean", ascending=False, kind="stable")
        .copy()
    )
    assert len(points) == 91
    shift = points.r_E - points.r_mu
    higher = int(shift.gt(0).sum())
    med_shift = float(shift.median())

    fig.text(
        0.556,
        0.942,
        f"Higher for $E$ in {higher} of {len(points)} county units",
        va="top",
        weight="bold",
        fontsize=7.35,
        color=CHARCOAL,
    )
    fig.text(
        0.974,
        0.942,
        f"Median {med_shift:+.2f}",
        ha="right",
        va="top",
        fontsize=7.35,
        weight="bold",
        color=TEAL,
    )
    ax = fig.add_axes([0.614, 0.608, 0.360, 0.292])
    xlim_b = (-0.66, 0.34)
    ylim_b = (-0.24, 0.76)
    ax.axvline(0, color="#DCE3E8", lw=0.65, zorder=0)
    ax.axhline(0, color="#DCE3E8", lw=0.65, zorder=0)
    diag = (-0.24, 0.34)
    ax.plot(diag, diag, color="#788890", lw=0.90, ls=(0, (2.6, 2.4)), zorder=1)
    ax.text(
        0.24,
        0.19,
        "1:1",
        fontsize=6.6,
        color="#5D6D76",
        ha="left",
        va="top",
        zorder=2,
    )

    hues = points.hazard_group.map({key: color for key, (_, color) in HAZARDS.items()})
    assert hues.notna().all()
    is_harris = points.physical_event.eq("february_winter_storm_sequence_20210210") & points.county.eq("48201")
    assert int(is_harris.sum()) == 1

    ax.scatter(
        points.loc[~is_harris, "r_mu"],
        points.loc[~is_harris, "r_E"],
        s=bubble_area(points.loc[~is_harris, "ntract_mean"]),
        c=hues.loc[~is_harris],
        alpha=0.82,
        edgecolors="white",
        linewidths=0.45,
        zorder=3,
    )
    hrow = points.loc[is_harris].iloc[0]
    ax.scatter(
        [hrow.r_mu],
        [hrow.r_E],
        s=bubble_area(hrow.ntract_mean),
        c=[HAZARDS[hrow.hazard_group][1]],
        alpha=0.96,
        edgecolors=SLATE_NAVY,
        linewidths=1.15,
        zorder=5,
    )
    ax.annotate(
        "Harris (Feb. 2021)",
        xy=(hrow.r_mu, hrow.r_E),
        xytext=(-0.03, 0.56),
        fontsize=6.65,
        color=DARK,
        weight="bold",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color="#6A7880", lw=0.72, shrinkA=1, shrinkB=5),
        zorder=6,
    )
    ax.set(
        xlim=xlim_b,
        ylim=ylim_b,
        xlabel=r"Correlation with daily aggregate ($\mu$)",
        ylabel="Correlation with\nfluctuation ($E$)",
    )
    ax.xaxis.set_major_locator(MultipleLocator(0.20))
    ax.yaxis.set_major_locator(MultipleLocator(0.20))
    ax.yaxis.label.set_size(7.35)
    ax.xaxis.label.set_size(7.70)
    ax.spines["left"].set_visible(True)
    ax.tick_params(labelsize=6.85, length=2.4, pad=2.0)
    ax.grid(False, which="both")

    hazards = [
        Line2D([], [], marker="o", ls="none", color=color, ms=4.0, label=label)
        for label, color in HAZARDS.values()
    ]
    fig.legend(
        handles=hazards,
        loc="upper left",
        bbox_to_anchor=(0.548, 0.546),
        frameon=False,
        ncol=2,
        fontsize=6.10,
        handlelength=0.80,
        handletextpad=0.30,
        columnspacing=0.65,
        labelspacing=0.34,
        borderaxespad=0,
    )
    fig.text(0.800, 0.520, "Tracts:", fontsize=6.10, color=DARK, va="center")
    sizes = [
        Line2D(
            [],
            [],
            marker="o",
            ls="none",
            mfc="#A5B5BC",
            mec="none",
            ms=np.sqrt(bubble_area(n)),
            label=str(n),
        )
        for n in (20, 100, 500)
    ]
    fig.legend(
        handles=sizes,
        loc="center left",
        bbox_to_anchor=(0.838, 0.520),
        frameon=False,
        ncol=3,
        fontsize=6.05,
        handlelength=0.92,
        handletextpad=0.40,
        columnspacing=0.52,
        borderaxespad=0,
    )


def harris_maps(fig, data, result):
    """Panel c: High-contrast quantile-anchored Harris County spatial comparison aligned with prose."""
    raw = pd.read_csv(
        result / "harris_continuous_map.csv",
        dtype={"tract": str},
        float_precision="round_trip",
    )
    acs = pd.read_csv(
        data / "acs_2019_manuscript_counties.csv.gz",
        dtype={"tract": str},
        usecols=["tract", "household_income"],
    )
    linked = raw.merge(acs, on="tract", how="left", validate="one_to_one")
    assert (
        len(linked) == 467
        and linked[["mu", "E", "household_income"]].notna().all().all()
    )
    linked["log_income"] = np.log10(linked["household_income"])
    # Match exact raw-income Pearson correlations reported in Results 2 prose
    r_mu_inc = linked["mu"].corr(linked["household_income"])
    r_e_inc = linked["E"].corr(linked["household_income"])

    world = geometry(data)
    harris = world[world.tract.str.startswith("48201")].merge(
        linked, on="tract", how="left", validate="one_to_one"
    )
    assert harris[["mu", "E", "household_income"]].notna().sum().eq(467).all()

    panel(fig, 0.022, 0.438, "c", "Baseline activity and household income in Harris County")
    fig.legend(
        handles=[Patch(fc=GREY, ec="#D5DCE0", lw=0.4, label="Insufficient support")],
        loc="upper right",
        bbox_to_anchor=(0.975, 0.438),
        frameon=False,
        fontsize=6.75,
        handlelength=0.95,
        handleheight=0.80,
        handletextpad=0.45,
        borderaxespad=0,
    )

    displays = [
        (
            "mu",
            r"Average local activity ($\mu$)",
            f"$r$ = {r_mu_inc:+.2f} with income".replace("-", "−"),
            colors.Normalize(0.64, 0.76),
            MU_STOPS,
            [0.64, 0.68, 0.72, 0.76],
            ["64%", "68%", "72%", "76%"],
            20,
        ),
        (
            "E",
            "Everyday fluctuation ($E$)",
            f"$r$ = {r_e_inc:+.2f} with income",
            colors.TwoSlopeNorm(vmin=0.140, vcenter=0.157, vmax=0.174),
            DIV_STOPS,
            [0.140, 0.157, 0.174],
            ["0.140", "0.157", "0.174"],
            None,
        ),
        (
            "log_income",
            "Median household income",
            "2019 USD",
            colors.TwoSlopeNorm(
                vmin=np.log10(35_000), vcenter=np.log10(65_000), vmax=np.log10(140_000)
            ),
            DIV_STOPS,
            [np.log10(35_000), np.log10(65_000), np.log10(140_000)],
            ["$35k", "$65k", "$140k"],
            None,
        ),
    ]
    for x, (field, ttl, sub, norm, stops, ticks, ticklabels, scale_km) in zip(
        [0.022, 0.348, 0.674], displays
    ):
        cmap = colors.LinearSegmentedColormap.from_list(field, stops)
        ax = fig.add_axes([x, 0.102, 0.304, 0.232])
        ax.text(
            0.50,
            1.11,
            ttl,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.1,
            weight="bold",
            color="#1A2932",
        )
        ax.text(
            0.50,
            1.02,
            sub,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=6.65,
            color=TEAL if field == "E" else "#5D6D76",
            weight="bold" if field == "E" else "normal",
        )
        draw_map(ax, harris, field, norm, cmap, km=scale_km)
        cb_ax = fig.add_axes([x + 0.028, 0.060, 0.248, 0.014])
        cb = fig.colorbar(
            cm.ScalarMappable(norm=norm, cmap=cmap),
            cax=cb_ax,
            orientation="horizontal",
            ticks=ticks,
            extend="both",
            extendfrac=0.06,
        )
        cb.set_ticklabels(ticklabels)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=6.7, length=2, pad=1.4)


def nonlinear_benchmark_panel(fig, manuscript_root):
    """Panel c: Everyday routines (chi) vs nonlinear mean benchmark (D) across observed decline and ACS traits."""
    base_path = manuscript_root / "results/gradient_bridge_20261212/baseline.csv"
    base = pd.read_csv(base_path, float_precision="round_trip")
    sub = base.query("weighting == 'county' and stat == 'r'").set_index(["feature", "model"], verify_integrity=True)
    part_v = sub_v = base.query(
        "weighting == 'county' and stat == 'partial_r' and model == 'V' and feature == 'outage_pp'"
    ).iloc[0]

    targets = [
        ("outage_pp", "Observed\ndecline", "point", TEAL, "#D5E8F1"),
        ("household_income", "Median\nincome", "sim", TEAL, "#D5E8F1"),
        ("home_work", "Work from\nhome", "sim", TEAL, "#D5E8F1"),
        ("service_trades_production", "Service &\ntrades", "sim", ROSE, "#F6DCE2"),
        ("no_vehicle", "No\nvehicle", "sim", ROSE, "#F6DCE2"),
    ]

    ax = fig.add_axes([0.108, 0.112, 0.368, 0.282])
    ax.spines["left"].set_visible(True)
    ax.grid(False, which="both")
    ax.set_axisbelow(True)
    ax.axhline(0.0, color="#6D7D86", lw=0.80, ls=(0, (2.4, 2.2)), zorder=1)

    xs = np.arange(len(targets), dtype=float)
    bar_w = 0.30
    dx = 0.175
    for i, (feat, _, ci_kind, chi_col, chi_fill) in enumerate(targets):
        r_mean = sub.loc[(feat, "mean_reference")]
        r_chi = sub.loc[(feat, "chi")]
        lo_k, hi_k = ("low", "high") if ci_kind == "point" else ("sim_low", "sim_high")

        xm = i - dx
        est_m, lo_m, hi_m = float(r_mean["estimate"]), float(r_mean[lo_k]), float(r_mean[hi_k])
        ax.bar(xm, est_m, width=bar_w, color="#EDE9F5", edgecolor=MEAN_GREY, lw=0.92, zorder=2)
        ax.vlines(xm, lo_m, hi_m, color=MEAN_GREY, lw=1.18, zorder=4)
        ax.plot(xm, est_m, marker="s", ms=3.3, mfc="white", mec=MEAN_GREY, mew=0.92, ls="none", zorder=5)

        xc = i + dx
        est_c, lo_c, hi_c = float(r_chi["estimate"]), float(r_chi[lo_k]), float(r_chi[hi_k])
        ax.bar(xc, est_c, width=bar_w, color=chi_fill, edgecolor=chi_col, lw=0.92, zorder=2)
        ax.vlines(xc, lo_c, hi_c, color=chi_col, lw=1.42, zorder=4)
        ax.plot(xc, est_c, marker="o", ms=4.3, mfc=chi_col, mec="white", mew=0.60, ls="none", zorder=5)

        ratio = abs(est_c / est_m)
        if est_c >= 0:
            y_tag = max(hi_c, hi_m, est_c) + 0.015
            va_tag = "bottom"
        else:
            y_tag = min(lo_c, lo_m, est_c) - 0.015
            va_tag = "top"
        ax.text(
            i + 0.04,
            y_tag,
            f"{ratio:.1f}\u00d7",
            ha="center",
            va=va_tag,
            fontsize=6.55,
            fontweight="bold",
            color=chi_col,
        )

    ax.text(
        0.03,
        0.04,
        f"Spread $V$ partial $r$ = \u2212{abs(float(sub_v['estimate'])):.3f}\non observed decline",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.05,
        color=DARK,
        linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F8FAFB", edgecolor="#D8E2E6", lw=0.60),
        zorder=6,
    )

    ax.set_xlim(-0.58, 4.58)
    ax.set_ylim(-0.34, 0.39)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl, _, _, _ in targets], fontsize=6.45)
    yticks_c = [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]
    ax.set_yticks(yticks_c)
    ax.set_yticklabels(["\u22120.3", "\u22120.2", "\u22120.1", "0", "0.1", "0.2", "0.3"], fontsize=6.85)
    ax.tick_params(axis="x", length=0, pad=3.2)
    ax.tick_params(axis="y", length=2.4, pad=2.0)
    ax.set_ylabel("Within-county correlation ($r$)", fontsize=7.65, labelpad=3.0)

    leg_c = [
        Patch(facecolor="#EDE9F5", edgecolor=MEAN_GREY, lw=0.92, label=r"Nonlinear mean ($D$)"),
        Patch(facecolor="#D5E8F1", edgecolor=TEAL, lw=0.92, label=r"Everyday routines ($\chi$)"),
    ]
    fig.legend(
        handles=leg_c,
        loc="upper left",
        bbox_to_anchor=(0.068, 0.436),
        ncol=2,
        frameon=False,
        fontsize=6.25,
        handlelength=1.15,
        handletextpad=0.35,
        columnspacing=0.85,
        borderaxespad=0.0,
    )


def tract_rmse_gain_panel(fig, manuscript_root):
    """Panel d: Tract RMSE reduction (aggregate Eq. 1 minus routines Eq. 1) across 118 county units."""
    err_dir = manuscript_root / "source_tables/fig3b_prediction_error_20261207"
    pts = pd.read_csv(err_dir / "county_event_points.csv", dtype={"county": str}, float_precision="round_trip")
    trd = pd.read_csv(err_dir / "trend.csv", float_precision="round_trip")
    summ = json.loads((err_dir / "summary.json").read_text())
    cmap_df = pd.read_csv(
        manuscript_root / "source_tables/framework_fig1_20261206/county_event_map.csv",
        dtype={"county": str},
    )
    rmse_tbl = pd.read_csv(
        manuscript_root / "source_tables/continuous_118_figures_20261203/tract_model_rmse.csv",
        float_precision="round_trip",
    ).query("roster == 118 and weighting == 'county'")

    pts = pts.merge(
        cmap_df[["physical_event", "county", "hazard_group"]],
        on=["physical_event", "county"],
        how="left",
        validate="one_to_one",
    )
    assert len(pts) == 118 and pts["hazard_group"].notna().all()
    hues = pts["hazard_group"].map({k: c for k, (_, c) in HAZARDS.items()})
    assert hues.notna().all()

    ax = fig.add_axes([0.614, 0.112, 0.360, 0.282])
    ax.spines["left"].set_visible(True)
    ax.grid(False, which="both")
    ax.set_axisbelow(True)
    ax.axhline(0.0, color="#6D7D86", lw=0.80, ls=(0, (2.4, 2.2)), zorder=1)

    trd_ok = trd[trd["bootstrap_range_coverage"] >= 0.95].sort_values("county_decline_pp")
    ax.fill_between(
        trd_ok["county_decline_pp"],
        trd_ok["point_low"],
        trd_ok["point_high"],
        color=TEAL_LIGHT,
        alpha=0.34,
        lw=0,
        zorder=2,
    )
    ax.plot(
        trd_ok["county_decline_pp"],
        trd_ok["fitted_gain_pp"],
        color=TEAL,
        lw=2.05,
        zorder=4,
    )

    is_bd = pts["boundary_directions"].gt(0)
    pts_in = pts.loc[~is_bd].sort_values("scored_tracts", ascending=False, kind="stable")
    hues_in = hues.loc[pts_in.index]
    ax.scatter(
        pts_in["county_decline_pp"],
        pts_in["rmse_gain_pp"],
        s=bubble_area(pts_in["scored_tracts"]),
        c=hues_in,
        alpha=0.82,
        edgecolors="white",
        linewidths=0.45,
        zorder=3,
    )
    if is_bd.any():
        pts_bd = pts.loc[is_bd]
        ax.scatter(
            pts_bd["county_decline_pp"],
            pts_bd["rmse_gain_pp"],
            s=bubble_area(pts_bd["scored_tracts"]),
            c=hues.loc[pts_bd.index],
            alpha=0.90,
            edgecolors=DARK,
            linewidths=0.85,
            zorder=5,
        )

    all_ind = float(rmse_tbl.query("scope=='all' and model=='individual_odds'")["rmse_pp"].iloc[0])
    all_mean = float(rmse_tbl.query("scope=='all' and model=='mean_odds'")["rmse_pp"].iloc[0])
    sev_ind = float(rmse_tbl.query("scope=='strong_training' and model=='individual_odds'")["rmse_pp"].iloc[0])
    sev_mean = float(rmse_tbl.query("scope=='strong_training' and model=='mean_odds'")["rmse_pp"].iloc[0])

    r_val = float(summ["pearson_r"])
    r_lo, r_hi = summ["pearson_95"]
    improved = int(summ["improved"])
    ax.text(
        0.035,
        0.96,
        f"Lower error in {improved}/118 units\n$r$ = {r_val:.2f} [{r_lo:.2f}, {r_hi:.2f}]\nAll: {all_mean:.2f} \u2192 {all_ind:.2f} pp\n\u226515 pp: {sev_mean:.2f} \u2192 {sev_ind:.2f} pp",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.05,
        color=DARK,
        linespacing=1.24,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFB", edgecolor="#D8E2E6", lw=0.60),
        zorder=6,
    )

    ax.set_xlim(-4.5, 53.5)
    ax.set_ylim(-0.75, 5.55)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.tick_params(labelsize=6.85, length=2.4, pad=2.0)
    ax.set_xlabel("Overall local activity decline (pp)", fontsize=7.65, labelpad=4.0)
    ax.set_ylabel("Tract RMSE reduction\n(aggregate minus routines, pp)", fontsize=7.65, labelpad=3.0)

    leg_d = [
        Line2D([], [], color=TEAL, lw=2.0, label="Spline & 95% CI"),
        Line2D([], [], marker="o", ms=4.2, mfc="white", mec=DARK, mew=0.95, ls="none", label="Odds boundary"),
    ]
    fig.legend(
        handles=leg_d,
        loc="upper left",
        bbox_to_anchor=(0.568, 0.436),
        ncol=2,
        frameon=False,
        fontsize=6.20,
        handlelength=1.25,
        handletextpad=0.35,
        columnspacing=0.80,
        borderaxespad=0.0,
    )


def fig3(data, result, figures):
    figure = plt.figure(figsize=(7.85, 7.70), facecolor="white")
    panel(figure, 0.022, 0.980, "a", "Everyday routines across 10,728 tracts")
    panel(figure, 0.538, 0.980, "b", "Income correlations in 91 county units")
    association_forest(figure, figure.add_axes([0.214, 0.586, 0.282, 0.304]), result)
    county_income_panel(figure, data.parent)
    panel(figure, 0.022, 0.474, "c", "Gains over nonlinear mean benchmark")
    panel(figure, 0.538, 0.474, "d", "Tract error reduction across 118 units")
    nonlinear_benchmark_panel(figure, data.parent.parent)
    tract_rmse_gain_panel(figure, data.parent.parent)
    figures.mkdir(parents=True, exist_ok=True)
    pdf_path = figures / "fig_4.pdf"
    png_path = figures / "fig_4.png"
    figure.savefig(pdf_path, facecolor="white")
    figure.savefig(png_path, dpi=320, facecolor="white")
    plt.close(figure)
    print(f"Saved {png_path} and {pdf_path}")


def ed5(data, supp):
    cases = json.loads((data / "case_definition.json").read_text())["selected"]
    if not any(c["case"] == "secondary" for c in cases):
        return
    g = load_map(data, geometry(data), "secondary")
    case = next(c for c in cases if c["case"] == "secondary")
    fig = plt.figure(figsize=(7.25, 4.8))
    fig.text(
        0.03,
        0.965,
        f"{case['county_name']}, Louisiana · Hurricane Ida",
        fontweight="bold",
        fontsize=12,
    )
    fig.text(
        0.03,
        0.916,
        f"{case['paired_tracts']} tracts have estimates in both halves. {case['displayable_tracts']} have ≥20 validation residents in each half.",
        fontsize=8.3,
    )
    panel(fig, 0.023, 0.858, "a", "Spread across residents (V)")
    panel(fig, 0.526, 0.858, "b", "Observed outage activity change")
    # Negative values are a decrease from the weekday-adjusted recovery reference.
    yvals = g.observed_pp.dropna()
    lim = float(5 * np.ceil(np.max(np.abs(yvals)) / 5))
    assert yvals.max() < 0
    norm = colors.Normalize(-lim, 0)
    col = colors.LinearSegmentedColormap.from_list(
        "response", ["#772f23", "#a84930", "#cc7045", "#e6a16e", "#f9dbb5", "#fff6e8"]
    )
    for x, field, n, cmap in [
        (0.035, "baseline_variance", NORM, PALETTE),
        (0.535, "observed_pp", norm, col),
    ]:
        ax = fig.add_axes([x, 0.23, 0.428, 0.55])
        draw_map(ax, g, field, n, cmap, 5, zoom=True)
    bar(
        fig,
        [0.085, 0.135, 0.325, 0.017],
        NORM,
        PALETTE,
        [0, 0.03, 0.06, 0.09],
        "Spread across residents (V)",
    )
    bar(
        fig,
        [0.589, 0.135, 0.325, 0.017],
        norm,
        col,
        np.linspace(-lim, 0, 6),
        "Observed net local activity change (pp)",
    )
    fig.text(
        0.03,
        0.012,
        "Map extent follows supported tracts. Grey tracts have insufficient display support.",
        fontsize=7.6,
    )
    fig.savefig(supp / "extended_data_fig_5_case_en.png", dpi=320, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=repo / "data/source_tables/tract_acs_20261203")
    p.add_argument(
        "--frozen-results",
        type=Path,
        default=repo / "data/source_tables/continuous_118_figures_20261203",
        help="Directory containing the sealed 118-unit plotting tables",
    )
    p.add_argument("--figures", type=Path, default=repo / "outputs/figures")
    p.add_argument("--supplement", type=Path, default=repo / "outputs/figures")
    p.add_argument("--main-only", action="store_true", default=True, help="render only Main Fig. 4")
    a = p.parse_args()
    style()
    fig3(a.data, a.frozen_results or a.data.parent / "continuous_118_figures_20261203", a.figures)
    if not a.main_only:
        from export_multi_case_atlas import ATLAS

        atlas = a.data.parent / ATLAS
        if atlas.is_dir():
            from draw_multi_case_atlas import render_extended_data

            overview = a.data.parent / "people_place_figures_20261203/ed1_event_overview.csv"
            render_extended_data(atlas, overview, a.supplement)
        else:
            ed5(a.data, a.supplement)
