"""Extended Data Fig. 4. Pooled 118-unit correlations, 36-county severe replication and continuous 18-disaster slopes across all six ACS characteristics."""

from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from community_response import (
    AMBER_MAIN,
    AMBER_SOFT,
    BLUE_DOT,
    BLUE_FAN,
    BLUE_MAIN,
    BLUE_SOFT,
    DARK,
    ESTIMATE_FEATURES,
    MUTED,
    ROSE_DOT,
    ROSE_FAN,
    ROSE_MAIN,
    ROSE_SOFT,
    SLATE_NAVY,
    SPINE,
    TITLE_INK,
    TriPatch,
    TriPatchHandler,
    ZERO_LINE,
    format_ci,
    panel_heading,
    plot_outage_diverging_bars,
    plot_severe_county_replication,
    replay_bootstrap_draws,
    style_axes_clean,
)
from plot_style import Assets, save, style

SLATE_MAIN = "#5B6F7B"
SLATE_FAN = "#8697A2"
SLATE_SOFT = "#E2E9ED"
SLATE_DOT = "#9BAAB4"
AMBER_DOT = "#D2A75A"

PANELS = [
    ("c", "no_vehicle", "No household vehicle", ROSE_MAIN, ROSE_FAN, ROSE_SOFT, ROSE_DOT),
    ("d", "service_trades_production", "Service, trades & production", AMBER_MAIN, AMBER_MAIN, AMBER_SOFT, AMBER_DOT),
    ("e", "household_income", "Median household income", BLUE_MAIN, BLUE_FAN, BLUE_SOFT, BLUE_DOT),
    ("f", "home_work", "Working from home", SLATE_MAIN, SLATE_FAN, SLATE_SOFT, SLATE_DOT),
    ("g", "age_65", "Residents aged 65+", SLATE_MAIN, SLATE_FAN, SLATE_SOFT, SLATE_DOT),
    ("h", "density", "Population density", SLATE_MAIN, SLATE_FAN, SLATE_SOFT, SLATE_DOT),
]


def sd_unit_label(feat, sd_val):
    if feat == "household_income":
        return f"1 SD = ${sd_val * 10:.1f}k"
    if feat == "density":
        return f"1 SD = {int(round(sd_val * 1000)):,}/km\u00b2"
    return f"1 SD = {sd_val * 10:.1f} pp"


def short_event_label(physical_event):
    lookup = {
        "Laura_2020": "Laura",
        "Delta_2020_Lafayette": "Delta",
        "virginia_snowstorm_20220103": "Va. snow",
        "Ida_2021": "Ida",
        "dorian_2019": "Dorian",
        "sally_2020": "Sally",
        "hanna_2020": "Hanna",
        "zeta_2020": "Zeta",
        "nicholas_2021": "Nicholas",
        "henri_2021": "Henri",
        "isaias_2020": "Isaias",
        "ian_2022": "Ian",
    }
    if physical_event in lookup:
        return lookup[physical_event]
    return physical_event.split("_")[0].title()


def ed_bubble_area(tracts):
    return 7.0 + 1.95 * np.sqrt(np.asarray(tracts, dtype=float))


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
    trends_eq = trends_all[trends_all.weighting.eq("event_equal")].set_index(["panel", "feature"])
    loo_all = pd.read_csv(
        assets.continuous_strength / "leave_one_event_out.csv", float_precision="round_trip"
    ).query("panel=='all' and weighting=='event_equal'")

    # Exact 118-unit RMS within-county SD directly from locked event_direction_slopes.csv
    sd_118 = {}
    for feat in ESTIMATE_FEATURES:
        f_ed = directions[directions.panel.eq("all") & directions.feature.eq(feat)]
        sd_118[feat] = float(np.sqrt(f_ed["within_xx"].sum() / f_ed["n_counties"].sum()))

    ribbons = replay_bootstrap_draws(directions, trends_all)
    all_alpha, all_gamma = ribbons["all"]
    b80_alpha, b80_gamma = ribbons["both80"]

    fig = plt.figure(figsize=(7.75, 9.20), facecolor="white")
    # Top-left Panel a: Pooled all-118-unit vs >=80% observed-day diverging bar audit
    plot_outage_diverging_bars(
        fig,
        out_all,
        out_b80,
        rect=(0.088, 0.728, 0.382, 0.218),
        heading_pos=(0.020, 0.986),
        letter="a",
        legend_anchor=(0.260, 0.668),
        legend_fontsize=5.65,
        legend_colspacing=0.52,
    )
    # Top-right Panel b: 36-county severe-outage replication (>=15 pp)
    plot_severe_county_replication(
        fig,
        assets.root,
        rect=(0.545, 0.728, 0.430, 0.218),
        heading_pos=(0.512, 0.986),
        letter="b",
        legend_bbox=(0.738, 0.668),
        legend_loc="upper center",
        legend_fontsize=5.45,
    )

    # Bottom Panels c-h: Standardized 18-disaster slopes across ALL 6 traits on ONE commensurate y-axis
    grid = fig.add_gridspec(2, 3, left=0.088, right=0.978, top=0.578, bottom=0.088, wspace=0.16, hspace=0.46)
    halo = [patheffects.withStroke(linewidth=1.8, foreground="white", alpha=0.92)]
    sub_axes = []
    YMIN_SHARED, YMAX_SHARED = -4.2, 5.25

    for idx, (letter, feat, title_txt, line_col, fan_col, rib_col, dot_col) in enumerate(PANELS):
        ax = fig.add_subplot(grid[idx // 3, idx % 3])
        sub_axes.append(ax)
        fi = ESTIMATE_FEATURES.index(feat)
        sc = sd_118[feat]

        obs = event_points[event_points.feature.eq(feat)].copy()
        assert len(obs) == obs.physical_event.nunique() == 18
        obs["scored_tracts"] = obs["tract_directions"] / 2.0
        obs["slope_sd"] = obs["heldout_slope"] * sc
        obs = obs.sort_values("scored_tracts", ascending=False, kind="stable")

        xgrid = np.linspace(obs["contraction_pp"].min(), obs["contraction_pp"].max(), 160)
        boot = (all_alpha[1:, fi][:, None] + all_gamma[1:, fi][:, None] * (xgrid[None, :] / 10.0)) * sc
        lo_band, hi_band = np.quantile(boot, [0.025, 0.975], axis=0)

        ax.fill_between(
            xgrid,
            np.clip(lo_band, YMIN_SHARED, YMAX_SHARED),
            np.clip(hi_band, YMIN_SHARED, YMAX_SHARED),
            color=rib_col,
            alpha=0.58,
            lw=0,
            zorder=1,
        )
        ax.axhline(0, color=ZERO_LINE, lw=0.72, ls=(0, (2.2, 2.2)), zorder=2)

        sub_loo = loo_all[loo_all.feature.eq(feat)]
        assert len(sub_loo) == 18
        for _, row_l in sub_loo.iterrows():
            ax.plot(
                xgrid,
                (row_l["intercept"] + row_l["trend"] * (xgrid / 10.0)) * sc,
                color=fan_col,
                lw=0.60,
                alpha=0.30,
                zorder=3,
            )

        in_view = obs["slope_sd"].between(YMIN_SHARED + 0.05, YMAX_SHARED - 0.05)
        ax.scatter(
            obs.loc[in_view, "contraction_pp"],
            obs.loc[in_view, "slope_sd"],
            s=ed_bubble_area(obs.loc[in_view, "scored_tracts"]),
            c=dot_col,
            alpha=0.74,
            edgecolors="white",
            linewidths=0.55,
            zorder=4,
        )
        # Edge-pin any off-scale small-sample extreme transparently (only 3 small-tract disasters in density)
        for row_o in obs.loc[~in_view].itertuples(index=False):
            ev_short = short_event_label(row_o.physical_event)
            n_tr = int(round(row_o.scored_tracts))
            if row_o.slope_sd > YMAX_SHARED:
                ax.scatter([row_o.contraction_pp], [YMAX_SHARED - 0.25], marker="^", s=26, c=line_col, edgecolor="white", lw=0.5, zorder=7)
                ax.text(
                    row_o.contraction_pp - 1.5,
                    YMAX_SHARED - 0.35,
                    f"{ev_short} ({row_o.slope_sd:+.1f}, {n_tr}tr)",
                    ha="right",
                    va="top",
                    fontsize=5.45,
                    color=MUTED,
                    path_effects=halo,
                    zorder=8,
                )
            else:
                ax.scatter([row_o.contraction_pp], [YMIN_SHARED + 0.25], marker="v", s=26, c=line_col, edgecolor="white", lw=0.5, zorder=7)
                ax.text(
                    row_o.contraction_pp + 1.05,
                    YMIN_SHARED + 0.14,
                    f"{ev_short}\n\u2212{abs(row_o.slope_sd):.1f} ({n_tr}tr)",
                    ha="left",
                    va="bottom",
                    fontsize=5.20,
                    linespacing=1.08,
                    color=MUTED,
                    path_effects=halo,
                    zorder=8,
                )

        fit_all = (all_alpha[0, fi] + all_gamma[0, fi] * (xgrid / 10.0)) * sc
        fit_b80 = (b80_alpha[0, fi] + b80_gamma[0, fi] * (xgrid / 10.0)) * sc
        ax.plot(xgrid, fit_all, color=line_col, lw=1.95, ls="-", zorder=6)
        ax.plot(xgrid, fit_b80, color=SLATE_NAVY, lw=1.25, ls=(0, (3.2, 2.0)), zorder=7)

        # Panel letter + bold title + right-aligned 1-SD scale + standardized slope summary
        reg_all = trends_eq.loc[("all", feat)]
        ax.text(
            -0.02,
            1.155,
            letter,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10.2,
            fontweight="bold",
            color=TITLE_INK,
        )
        ax.text(
            0.075,
            1.162,
            title_txt,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.65,
            fontweight="bold",
            color=TITLE_INK,
        )
        ax.text(
            1.0,
            1.038,
            sd_unit_label(feat, sc),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=5.75,
            color=MUTED,
        )
        ax.text(
            0.0,
            1.038,
            f"+10 pp: {format_ci(reg_all.trend * sc, reg_all.sim_low * sc, reg_all.sim_high * sc)}",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=6.05,
            color=line_col,
            fontweight="bold" if idx < 3 else "normal",
        )

        ax.set(
            xlim=(-4.8, 42.2),
            ylim=(YMIN_SHARED, YMAX_SHARED),
            xticks=[0, 10, 20, 30, 40],
            yticks=[-4, -2, 0, 2, 4],
        )
        ax.set_yticklabels(["\u22124", "\u22122", "0", "2", "4"])
        style_axes_clean(ax, hide_left=False)
        ax.tick_params(axis="both", labelsize=6.6, length=2.4, pad=2.2)
        if idx < 3:
            ax.tick_params(axis="x", labelbottom=False)
        if idx % 3 != 0:
            ax.tick_params(axis="y", labelleft=False)

    fig.text(
        0.536,
        0.056,
        "Overall local activity decline during outages (percentage points)",
        ha="center",
        va="center",
        fontsize=8.0,
        color=DARK,
    )
    fig.text(
        0.024,
        0.345,
        "Standardized activity decline slope (pp per 1 within-county SD)",
        rotation=90,
        ha="center",
        va="center",
        fontsize=7.85,
        color=DARK,
    )

    # Clean bottom legend row
    fig.text(0.172, 0.020, "Analysed tracts:", ha="right", va="center", fontsize=6.55, color=DARK)
    size_handles = [
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            ms=np.sqrt(ed_bubble_area(n)),
            mfc=SLATE_DOT,
            alpha=0.78,
            mec="white",
            mew=0.45,
            label=f"{n:,}",
        )
        for n in (50, 500, 4000)
    ]
    fig.legend(
        handles=size_handles,
        loc="center left",
        bbox_to_anchor=(0.178, 0.020),
        ncol=3,
        frameon=False,
        fontsize=6.5,
        handlelength=1.0,
        handletextpad=0.32,
        columnspacing=0.75,
        borderaxespad=0.0,
    )

    fit_handles = [
        Line2D([], [], color=DARK, lw=1.85, ls="-"),
        Line2D([], [], color=SLATE_FAN, lw=0.75, alpha=0.60, ls="-"),
        TriPatch(ROSE_SOFT, AMBER_SOFT, BLUE_SOFT, alpha=0.92),
        Line2D([], [], color=SLATE_NAVY, lw=1.28, ls=(0, (3.2, 2.0))),
    ]
    fig.legend(
        handles=fit_handles,
        labels=["All residents", "18 deletions", "95% bootstrap CI", "\u226580% of days"],
        handler_map={TriPatch: TriPatchHandler()},
        loc="center left",
        bbox_to_anchor=(0.415, 0.020),
        ncol=4,
        frameon=False,
        fontsize=6.45,
        handlelength=1.35,
        handletextpad=0.35,
        columnspacing=0.95,
        borderaxespad=0.0,
    )

    out_pdf = assets.ext / "ed_4.pdf"
    out_png = assets.ext / "ed_4.png"
    fig.savefig(out_pdf, facecolor="white", metadata={"Creator": "Matplotlib"})
    save(fig, out_png)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    render(Assets(root))
