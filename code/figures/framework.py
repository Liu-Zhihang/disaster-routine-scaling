"""Figure 1. Cross-disaster log-log odds collapse, Harris County unmasking, pre-disaster blind screening across 10,728 tracts and 18-disaster footprint."""

import argparse
import gzip
import json
import shutil
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib import cm, colors, patheffects, ticker
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Wedge

from plot_style import Assets, INK, style

DATA_DIR = "source_tables/framework_fig1_20261206"
COLLAPSE_DIR = "source_tables/fig1_collapse_20261214"
HARRIS_MAP_FILE = "source_tables/continuous_118_figures_20261203/harris_continuous_map.csv"
ACS_FILE = "source_tables/tract_acs_20261203/acs_2019_manuscript_counties.csv.gz"
BOUNDARIES_FILE = "source_tables/tract_acs_20261203/case_boundaries_2019.geojson.gz"
FIGURE = "fig_2"
DPI = 400

# Unified palette drawn directly from Nature Communications / Climate Change / Methods / Immunology references
ROSE = "#D88C9A"
ROSE_DEEP = "#D5697F"      # Nature Methods / Cell Systems rose
ROSE_SOFT = "#E9B6BE"      # Nature Immunology soft rose
SLATE_CYAN = "#6BA7B7"     # Nature Communications teal
TEAL_MIST = "#ABD7DF"      # Nature Climate Change mist aqua
HERO_BLUE = "#337BAC"      # Nature Climate Change deep oceanic blue
HERO_TEAL = "#337BAC"      # Preserved alias for sibling imports
BLUE_MIST = "#90B4CF"      # Nature Climate Change soft blue
SLATE_NAVY = "#4C6C9A"     # Nature Communications slate navy
TEAL_TEXT = "#2A6792"      # Crisp dark variant of #337BAC for text legibility
VIOLET = "#B9A7D6"         # Nature Communications lavender
VIOLET_DEEP = "#8F7BB8"
SAGE = "#A7C4A3"           # Nature Communications sage
MINT = "#A9D9BB"           # Nature Climate Change mint
SAND = "#F2E1B6"           # Nature Communications sand
GOLD_SOFT = "#F3E19C"      # Nature Immunology warm yellow-sand
SAND_DEEP = "#C89F4F"
MAP_CANVAS = "#F8FAFB"
MAP_SILHOUETTE = "#E9EDF0"
DIV_STOPS = ["#D5697F", "#E9B6BE", "#FAF8F5", "#90B4CF", "#337BAC"]
COUNTY_PERCENTILES = (5, 50, 95)

HOME = SAND
LOCAL = HERO_TEAL
OUTSIDE = VIOLET_DEEP
MUTED = "#63727C"
SPINE = "#97A5AE"
RULE = "#E4E9ED"

HAZARDS = {
    "tropical": ("Tropical cyclone", ROSE_DEEP),
    "winter": ("Winter storm / ice", VIOLET_DEEP),
    "wind_fire": ("Severe wind / fire", SAND_DEEP),
    "urban_flood": ("Urban flooding", SLATE_CYAN),
}
FEBRUARY_STORM = "february_winter_storm_sequence_20210210"
EVENT_LABELS = [
    (
        "western_wind_fire_system_20200907",
        (("41005", (0.115, 0.590)), ("49035", (0.190, 0.590))),
        "Western wind & fire",
        (0.015, 0.568),
        "left",
    ),
    ("Detroit_flood_2021", (("26125", (0.650, 0.875)),), "Detroit flood", (0.650, 0.924), "center"),
    ("Isaias_2020_NYC", (("36103", (0.942, 0.724)),), "Isaias", (0.985, 0.748), "right"),
    (FEBRUARY_STORM, (("48439", (0.310, 0.320)),), "Feb. 2021\nwinter storm", (0.205, 0.345), "center"),
    (
        "Nicholas_2021_Houston",
        (("48201", (0.618, 0.112)),),
        "Harris (b) · Nicholas",
        (0.618, 0.098),
        "left",
    ),
    ("Ian_2022_FortMyers", (("12095", (0.920, 0.240)),), "Ian", (0.982, 0.252), "right"),
]
ODDS_SHIFT = -1.0
TYPICAL_RATES = np.array([0.15, 0.60, 0.90])

# Preserved for verify.py compatibility
COMMUNITIES = (
    ("Neighbourhood A", "Alternating routines", np.full(20, 0.60), "#FFFFFF"),
    (
        "Neighbourhood B",
        "Split routines",
        np.tile(np.repeat([0.15, 0.90], [4, 6]), 2),
        "#FFFFFF",
    ),
)


def odds_change(probability, shift):
    multiplier = np.exp(shift)
    return probability * multiplier / (1 - probability + probability * multiplier)


def decline(probability, shift=ODDS_SHIFT):
    return probability - odds_change(probability, shift)


def response_curves(p):
    match = decline(TYPICAL_RATES[1])
    return (
        (100 * decline(p), "Common odds change", "#3B4A54", "-", 2.15),
        (100 * p * match / TYPICAL_RATES[1], "Proportional drop", "#9BA8B0", "--", 1.25),
        (100 * np.minimum(p, match), "Uniform shift", "#B4BFC6", "-.", 1.00),
    )


def panel_title(fig, x, y, letter, title):
    fig.text(x, y, letter, weight="bold", fontsize=11.4, va="top", color="#16232B")
    fig.text(x + 0.023, y - 0.002, title, weight="bold", fontsize=9.15, va="top", color="#16232B")


def dot_radius(records):
    return np.hypot(36_000, 82_000 * np.sqrt(records / 100_000))


def county_map_scale():
    """Shared palette and percentile limits for Fig. 1b, ED Fig. 5a and Fig. S1."""
    cmap = colors.LinearSegmentedColormap.from_list("shared_div", DIV_STOPS)
    return cmap, colors.Normalize(COUNTY_PERCENTILES[0], COUNTY_PERCENTILES[-1])


def draw_harris_tract_map(ax, g, outline_series, field, norm, palette, km=None):
    """Framed, tight-cropped urban choropleth: unified missing-area silhouette with minimal inner margin."""
    ax.set_facecolor(MAP_CANVAS)
    outline_series.plot(ax=ax, color=MAP_SILHOUETTE, edgecolor="none", zorder=1)
    valid = g[g[field].notna()]
    valid.plot(
        column=field,
        ax=ax,
        cmap=palette,
        norm=norm,
        edgecolor="#FFFFFF",
        linewidth=0.12,
        zorder=2,
    )
    outline_series.boundary.plot(ax=ax, color="#8D9BA3", linewidth=0.52, zorder=3)

    xmin, ymin, xmax, ymax = g.total_bounds
    dx, dy = xmax - xmin, ymax - ymin
    ax.set_xlim(xmin - 0.036 * dx, xmax + 0.036 * dx)
    ax.set_ylim(ymin - 0.056 * dy, ymax + 0.046 * dy)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#DCE3E8")
        sp.set_linewidth(0.62)

    if km is not None:
        start = xmin - 0.008 * dx
        y = ymin - 0.022 * dy
        m = 1000 * km
        ax.plot([start, start + m], [y, y], color="#344650", lw=1.25, zorder=5)
        ax.text(
            start + m / 2,
            y + dy * 0.020,
            f"{km} km",
            ha="center",
            va="bottom",
            fontsize=5.65,
            color="#344650",
            zorder=5,
        )


def harris_reveal_panels(fig, root):
    """Panel b (top-right) & Panel c (bottom-left): Physical-pp vs ACS 2x2 Harris quad + continuous 10,728-tract pre-disaster screening."""
    linked = pd.read_csv(
        root / COLLAPSE_DIR / "harris_fig1a_quad.csv",
        dtype={"tract": str},
        float_precision="round_trip",
    )
    req = ["mean_drop_exc", "indiv_drop_exc", "home_work_pct", "household_income_pct"]
    assert len(linked) == 467 and linked[req].notna().all().all()

    payload = json.loads(gzip.decompress((root / BOUNDARIES_FILE).read_bytes()))
    world = gpd.GeoDataFrame.from_features(payload, crs=4326).to_crs(5070)
    harris = world[world.tract.str.startswith("48201")].merge(
        linked, on="tract", how="left", validate="one_to_one"
    )
    assert harris[req].notna().sum().eq(467).all()
    outline_series = gpd.GeoSeries([harris.geometry.union_all()], crs=harris.crs)

    # Subtle vertical divider between Panel a (collapse, top-left) and Panel b (Harris maps, top-right)
    fig.add_artist(
        Line2D(
            [0.452, 0.452],
            [0.542, 0.978],
            transform=fig.transFigure,
            color=RULE,
            lw=0.72,
        )
    )

    # Panel b (top-right): 2x2 quad — Top row on ONE identical physical ±2.3 pp scale; Bottom row on ONE shared ACS percentile scale
    panel_title(fig, 0.468, 0.978, "b", "Everyday routines reveal Harris County divides")
    fig.legend(
        handles=[Patch(fc=MAP_SILHOUETTE, ec="#C8D2D8", lw=0.45, label="Insufficient support")],
        loc="upper right",
        bbox_to_anchor=(0.976, 0.977),
        frameon=False,
        fontsize=5.80,
        handlelength=0.84,
        handleheight=0.72,
        handletextpad=0.35,
        borderaxespad=0,
    )

    shared_cmap, norm_pct = county_map_scale()
    norm_pp = colors.TwoSlopeNorm(vmin=-2.3, vcenter=0.0, vmax=2.3)
    quad_displays = [
        (0.470, 0.752, "mean_drop_exc", norm_pp, r"From daily aggregate ($\mu$)", "#586872", None),
        (0.686, 0.752, "indiv_drop_exc", norm_pp, r"From everyday routines ($r_i$)", TEAL_TEXT, None),
        (0.470, 0.554, "home_work_pct", norm_pct, "Working from home (ACS)", "#1A2932", 20),
        (0.686, 0.554, "household_income_pct", norm_pct, "Median income (ACS)", "#1A2932", None),
    ]
    for x, y, field, nm, ttl, tcol, scale_km in quad_displays:
        ax = fig.add_axes([x, y, 0.206, 0.170])
        ax.text(
            0.50,
            1.028,
            ttl,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=6.50,
            weight="bold",
            color=tcol,
        )
        draw_harris_tract_map(ax, harris, outline_series, field, nm, shared_cmap, km=scale_km)

    # Top-row slim vertical colorbar: Identical physical percentage-point scale (-2.3 to +2.3 pp vs county mean)
    cb_top_ax = fig.add_axes([0.904, 0.762, 0.011, 0.150])
    cb_top = fig.colorbar(
        cm.ScalarMappable(norm=norm_pp, cmap=shared_cmap),
        cax=cb_top_ax,
        orientation="vertical",
        ticks=[-2, 0, 2],
        extend="both",
        extendfrac=0.06,
    )
    cb_top.set_ticklabels(["−2 pp", "0", "+2 pp"])
    cb_top.outline.set_visible(False)
    cb_top.ax.tick_params(labelsize=5.55, length=1.8, pad=1.4)
    cb_top.set_label("Decline\nvs. mean", fontsize=5.55, color=MUTED, labelpad=2.2)

    # Bottom-row slim vertical colorbar: Within-county ACS percentile (5th to 95th)
    cb_bot_ax = fig.add_axes([0.904, 0.564, 0.011, 0.150])
    cb_bot = fig.colorbar(
        cm.ScalarMappable(norm=norm_pct, cmap=shared_cmap),
        cax=cb_bot_ax,
        orientation="vertical",
        ticks=COUNTY_PERCENTILES,
        extend="both",
        extendfrac=0.06,
    )
    cb_bot.set_ticklabels([f"{p}th" for p in COUNTY_PERCENTILES])
    cb_bot.outline.set_visible(False)
    cb_bot.ax.tick_params(labelsize=5.55, length=1.8, pad=1.4)
    cb_bot.set_label("County\npct.", fontsize=5.55, color=MUTED, labelpad=2.2)

    # Panel c (bottom-left): Continuous 10,728-tract pre-disaster blind screening
    panel_title(fig, 0.022, 0.504, "c", "Everyday routines predict tract declines")

    # Load exact 118-county / 10,728-tract continuous kernel + 10-decile binscatter screening tables
    cont = pd.read_csv(root / COLLAPSE_DIR / "pre_disaster_continuous_screen_118.csv")
    contrasts = pd.read_csv(root / COLLAPSE_DIR / "pre_disaster_continuous_contrasts_118.csv")
    deciles = pd.read_csv(root / COLLAPSE_DIR / "pre_disaster_decile_bins_118.csv")

    def get_cont(rank_by, metric):
        g = cont[(cont.rank_by == rank_by) & (cont.metric == metric)].sort_values("pct")
        assert len(g) == 19 and (g["n_units"] == 118).all()
        return g

    def get_dec(rank_by, metric):
        g = deciles[(deciles.rank_by == rank_by) & (deciles.metric == metric)].sort_values("decile")
        assert len(g) == 10
        return g

    def get_diff(rank_by, metric):
        r = contrasts[(contrasts.rank_by == rank_by) & (contrasts.metric == metric)]
        assert len(r) == 1
        return float(r["p95_minus_p5"].iloc[0])

    chi_drop = get_cont("chi", "decline_pp_exc")
    mu_drop = get_cont("mu", "decline_pp_exc")
    chi_drop_d = get_dec("chi", "decline_pp_exc")
    mu_drop_d = get_dec("mu", "decline_pp_exc")

    chi_inc = get_cont("chi", "income_k")
    chi_inc_d = get_dec("chi", "income_k")
    chi_fl = get_cont("chi", "frontline_pct")
    chi_fl_d = get_dec("chi", "frontline_pct")

    mu_col = "#8C7EA8"  # Harmonised lavender-slate derived from #B9A7D6
    b_leg = [
        Line2D([], [], color=HERO_BLUE, lw=2.0, marker="o", ms=3.5, mfc=HERO_BLUE, mec="white", mew=0.55,
               label=r"Everyday routines ($\chi$)"),
        Line2D([], [], color=mu_col, lw=1.45, ls="--", marker="o", ms=3.3, mfc="white", mec=mu_col, mew=0.95,
               label=r"Daily aggregate ($\mu$)"),
    ]
    fig.legend(
        handles=b_leg,
        loc="upper left",
        bbox_to_anchor=(0.022, 0.472),
        ncol=2,
        numpoints=1,
        frameon=False,
        fontsize=5.85,
        handlelength=1.55,
        handletextpad=0.38,
        columnspacing=1.10,
        borderaxespad=0,
    )

    halo = [patheffects.withStroke(linewidth=2.1, foreground="white")]

    # Pixel-aligned with Panel a left spine (x = 0.096)
    ax_top = fig.add_axes([0.096, 0.300, 0.274, 0.130])
    ax_bot = fig.add_axes([0.096, 0.114, 0.274, 0.162])

    # Top tier: Subsequent outage decline relative to county mean (continuous smooth + 10 raw decile dots)
    ax_top.axhline(0.0, color="#CFD8DE", ls=":", lw=0.90, zorder=1)
    # Conventional mean mu (inverted-U / flat)
    ax_top.fill_between(
        mu_drop["pct"], mu_drop["ci_lo"], mu_drop["ci_hi"], color=VIOLET, alpha=0.22, lw=0, zorder=2
    )
    ax_top.plot(
        mu_drop["pct"], mu_drop["mean"], color=mu_col, lw=1.45, ls="--", zorder=3
    )
    ax_top.scatter(
        mu_drop_d["pct"], mu_drop_d["mean"], s=11, facecolor="white", edgecolor=mu_col,
        lw=0.80, alpha=0.78, zorder=3.5
    )
    # Pre-disaster individual routines chi (monotonic climb across continuous percentile)
    ax_top.fill_between(
        chi_drop["pct"], chi_drop["ci_lo"], chi_drop["ci_hi"], color=BLUE_MIST, alpha=0.30, lw=0, zorder=4
    )
    ax_top.plot(
        chi_drop["pct"], chi_drop["mean"], color=HERO_BLUE, lw=2.05, zorder=5
    )
    ax_top.scatter(
        chi_drop_d["pct"], chi_drop_d["mean"], s=13, facecolor=HERO_BLUE, edgecolor="white",
        lw=0.55, alpha=0.82, zorder=5.5
    )

    d_chi = get_diff("chi", "decline_pp_exc")
    ax_top.text(
        101.5, float(chi_drop["mean"].iloc[-1]) + 0.18,
        f"+{d_chi:.1f} pp",
        ha="left", va="center", fontsize=6.20, weight="bold", color=TEAL_TEXT,
        path_effects=halo, clip_on=False, zorder=6,
    )
    ax_top.text(
        101.5, float(mu_drop["mean"].iloc[-1]) - 0.18,
        "n.s.",
        ha="left", va="center", fontsize=5.90, color=mu_col,
        path_effects=halo, clip_on=False, zorder=6,
    )
    ax_top.set(
        xlim=(0.0, 100.0),
        ylim=(-3.05, 1.55),
        xticks=[0, 25, 50, 75, 100],
        xticklabels=[],
        yticks=[-3, -1.5, 0, 1.5],
        yticklabels=["−3", "−1.5", "0", "1.5"],
        ylabel="Decline vs.\ncounty (pp)",
    )
    ax_top.yaxis.label.set_size(6.35)
    ax_top.tick_params(axis="y", labelsize=6.05, length=2.1, pad=1.8)
    ax_top.tick_params(axis="x", length=1.9)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["left"].set_color(SPINE)
    ax_top.spines["bottom"].set_color("#CFD7DC")
    ax_top.grid(False, which="both")

    # Bottom tier: Socioeconomic divide revealed BLIND along continuous pre-disaster chi percentile
    ax_bot_r = ax_bot.twinx()

    # Left axis: Median household income ($k, #337BAC blue)
    ax_bot.fill_between(
        chi_inc["pct"], chi_inc["shape_lo"], chi_inc["shape_hi"], color=BLUE_MIST, alpha=0.28, lw=0, zorder=2
    )
    ax_bot.plot(
        chi_inc["pct"], chi_inc["mean"], color=HERO_BLUE, lw=2.05, zorder=5
    )
    ax_bot.scatter(
        chi_inc_d["pct"], chi_inc_d["mean"], s=13, facecolor=HERO_BLUE, edgecolor="white",
        lw=0.55, alpha=0.82, zorder=5.5
    )

    # Right axis: Service, trades & production jobs (%, #D5697F rose)
    ax_bot_r.fill_between(
        chi_fl["pct"], chi_fl["shape_lo"], chi_fl["shape_hi"], color=ROSE_SOFT, alpha=0.34, lw=0, zorder=2
    )
    ax_bot_r.plot(
        chi_fl["pct"], chi_fl["mean"], color=ROSE_DEEP, lw=2.05, zorder=4
    )
    ax_bot_r.scatter(
        chi_fl_d["pct"], chi_fl_d["mean"], s=11.5, marker="s", facecolor=ROSE_DEEP, edgecolor="white",
        lw=0.55, alpha=0.82, zorder=4.5
    )

    d_inc = get_diff("chi", "income_k")
    d_fl = get_diff("chi", "frontline_pct")
    ax_bot.text(
        96.0, float(chi_inc["mean"].iloc[-1]) + 2.6,
        f"+\\${d_inc:.0f}k",
        ha="right", va="bottom", fontsize=6.10, weight="bold", color=TEAL_TEXT,
        path_effects=halo, zorder=7,
    )
    ax_bot_r.text(
        96.0, float(chi_fl["mean"].iloc[-1]) - 1.3,
        f"{d_fl:+.1f} pp".replace("-", "−"),
        ha="right", va="top", fontsize=6.10, weight="bold", color=ROSE_DEEP,
        path_effects=halo, zorder=7,
    )

    ax_bot.set(
        xlim=(0.0, 100.0),
        ylim=(51.0, 93.5),
        xticks=[0, 25, 50, 75, 100],
        xticklabels=["0%", "25%", "50%", "75%", "100%"],
        yticks=[55, 65, 75, 85],
        xlabel=r"Within-county routine percentile ($\chi$; 10,728 tracts)",
        ylabel=r"Income (\$k)",
    )
    ax_bot_r.set(
        ylim=(33.0, 49.5),
        yticks=[35, 40, 45],
    )
    ax_bot_r.set_ylabel("Frontline jobs (%)", labelpad=3.5)
    ax_bot.xaxis.label.set_size(6.55)
    ax_bot.yaxis.label.set_size(6.45)
    ax_bot.yaxis.label.set_color(TEAL_TEXT)
    ax_bot_r.yaxis.label.set_size(6.45)
    ax_bot_r.yaxis.label.set_color(ROSE_DEEP)
    fig.align_ylabels([ax_top, ax_bot])
    ax_bot.tick_params(axis="x", labelsize=6.05, length=2.1, pad=2.0)
    ax_bot.tick_params(axis="y", labelsize=6.05, length=2.1, pad=1.8, colors=TEAL_TEXT)
    ax_bot_r.tick_params(axis="y", labelsize=6.05, length=2.1, pad=1.8, colors=ROSE_DEEP)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)
    ax_bot.spines["left"].set_color(HERO_BLUE)
    ax_bot.spines["bottom"].set_color(SPINE)
    ax_bot_r.spines["top"].set_visible(False)
    ax_bot_r.spines["left"].set_visible(False)
    ax_bot_r.spines["bottom"].set_visible(False)
    ax_bot_r.spines["right"].set_color(ROSE_DEEP)
    ax_bot.grid(False, which="both")
    ax_bot_r.grid(False, which="both")


def collapse_panel(fig, root):
    """Panel a (top-left): Cross-disaster log-log linear odds collapse across all 2,347 held-out strata."""
    panel_title(fig, 0.022, 0.978, "a", "Linear odds collapse across 18 disasters")

    cdir = root / COLLAPSE_DIR
    df = pd.read_csv(cdir / "collapse_strata_118.csv", dtype={"county": str})
    meta = json.loads((cdir / "collapse_summary_118.json").read_text())
    assert len(df) == meta["n_strata"] == 2347

    # Exact physical 1:1 square (0.308 * 7.90 in = 2.433 in; 0.360 * 6.75 in = 2.430 in), aligned at x = 0.096
    ax = fig.add_axes([0.096, 0.584, 0.308, 0.360])
    lim = (0.04, 240.0)
    halo = [patheffects.withStroke(linewidth=2.0, foreground="white")]

    # Palette harmonised from user's Nature Communications / Climate Change / Methods / Immunology references
    # Scatter clouds: Sage (#A7C4A3), Warm Sand-Yellow (#EED47B derived from #F3E19C), Rose (#D5697F)
    # Decile medians + IQR + y=x: Oceanic Deep Blue (#337BAC) — clean, refined contrast with zero harsh black
    med_col = HERO_BLUE
    mod_col = "#E7C96B"  # Warm readable step of #F3E19C (Nature Immunology)
    regimes = [
        ("Mild (<5 pp)", df["drop_pp"] < 5.0, SAGE, 0.42, 2),
        ("Moderate (5–20 pp)", (df["drop_pp"] >= 5.0) & (df["drop_pp"] < 20.0), mod_col, 0.48, 3),
        ("Severe (≥20 pp)", df["drop_pp"] >= 20.0, ROSE_DEEP, 0.36, 4),
    ]
    for _, mask, col, alpha, zo in regimes:
        g = df[mask]
        ax.scatter(
            g["x_odds"], g["y_odds_res"], s=7.0, color=col, alpha=alpha,
            edgecolors="none", rasterized=True, zorder=zo
        )

    # Zero-free-shape-parameter Eq. (1) unit-slope line y = x
    ax.plot(lim, lim, color=SLATE_NAVY, ls="--", lw=1.30, zorder=5)

    # 10 equal-count binned geometric medians + vertical IQR bars in #337BAC (Nature Climate Change)
    df["_xbin"] = pd.qcut(df["xl"], 10, labels=False)
    bins = df.groupby("_xbin", as_index=False).agg(
        x_med=("x_odds", "median"),
        y_med=("y_odds_res", "median"),
        y_q25=("y_odds_res", lambda s: np.quantile(s, 0.25)),
        y_q75=("y_odds_res", lambda s: np.quantile(s, 0.75)),
    )
    ax.vlines(
        bins["x_med"], bins["y_q25"], bins["y_q75"],
        color=med_col, lw=1.20, alpha=0.92, zorder=6
    )
    ax.scatter(
        bins["x_med"], bins["y_med"], s=26, color=med_col,
        edgecolor="white", lw=0.85, zorder=7
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(
        xlim=lim,
        ylim=lim,
        xlabel=r"Ordinary-time activity odds, $r/(1-r)$",
        ylabel=r"Rescaled crisis odds, $e^{\hat{\Delta c}}\,q/(1-q)$",
    )
    ticks = [0.1, 1.0, 10.0, 100.0]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.xaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.xaxis.label.set_size(6.90)
    ax.yaxis.label.set_size(6.85)
    ax.tick_params(axis="both", which="major", labelsize=6.25, length=2.5, pad=2.0)
    ax.tick_params(axis="both", which="minor", length=1.3, color="#B2BEC6")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.grid(False, which="both")

    # Crisp stat callout & compact legend in empty lower-right corner
    r2_val = meta["rescaled"]["r2_identity"]
    r_val = meta["rescaled"]["r"]
    sl_val = meta["rescaled"]["slope"]
    sl_lo, sl_hi = meta["rescaled"]["slope_ci"]
    ax.text(
        0.970, 0.040,
        f"$R^2$ = {r2_val:.2f} · $r$ = {r_val:.2f} ($n$ = 2,347)\nSlope = {sl_val:.2f} [{sl_lo:.2f}, {sl_hi:.2f}]",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=5.65, weight="bold", color="#2B3E4C",
        linespacing=1.34, path_effects=halo, zorder=8,
    )
    c_leg = [
        Line2D([], [], marker="o", ls="none", color=SAGE, ms=3.8, label="Mild (<5 pp)"),
        Line2D([], [], marker="o", ls="none", color=mod_col, ms=3.8, label="Mod. (5–20)"),
        Line2D([], [], marker="o", ls="none", color=ROSE_DEEP, ms=3.8, label="Severe (≥20)"),
        Line2D([], [], marker="o", ls="-", color=med_col, lw=1.05, ms=3.8, mec="white", mew=0.50, label="Decile median"),
        Line2D([], [], ls=(0, (3.2, 1.8)), color=SLATE_NAVY, lw=1.20, label=r"$y = x$ (Eq. 1)"),
    ]
    ax.legend(
        handles=c_leg,
        loc="lower right",
        bbox_to_anchor=(0.985, 0.168),
        frameon=False,
        fontsize=5.35,
        handlelength=1.80,
        handletextpad=0.38,
        labelspacing=0.24,
        borderaxespad=0,
    )

    # Compact upper-left inset: Unrescaled raw outage odds showing parallel separated bands before rescaling
    ax_in = fig.add_axes([0.134, 0.808, 0.116, 0.132], facecolor="#FAFBFD")
    for _, mask, col, alpha, zo in regimes:
        g = df[mask]
        ax_in.scatter(
            g["x_odds"], g["y_odds_raw"], s=2.6, color=col, alpha=min(0.55, alpha + 0.12),
            edgecolors="none", rasterized=True, zorder=zo
        )
    ax_in.plot(lim, lim, color=SLATE_NAVY, ls="--", lw=0.85, zorder=5)
    ax_in.set_xscale("log")
    ax_in.set_yscale("log")
    ax_in.set(xlim=lim, ylim=lim)
    ax_in.set_xticks([0.1, 10.0])
    ax_in.set_yticks([0.1, 10.0])
    ax_in.xaxis.set_minor_locator(ticker.NullLocator())
    ax_in.yaxis.set_minor_locator(ticker.NullLocator())
    ax_in.tick_params(axis="both", labelsize=5.0, length=1.6, pad=1.2, colors="#54646E")
    for sp in ax_in.spines.values():
        sp.set_visible(True)
        sp.set_color("#C5D0D7")
        sp.set_linewidth(0.65)
    ax_in.text(
        0.06, 0.94, "Before rescaling\n$R^2$ = −0.02",
        transform=ax_in.transAxes, ha="left", va="top",
        fontsize=5.10, weight="bold", color="#3A4A54",
        linespacing=1.22, path_effects=halo, zorder=7,
    )
    ax_in.grid(False, which="both")


def map_panel(fig, inputs):
    """Panel d (bottom-right): National 18-disaster, 118-county-unit footprint."""
    fig.add_artist(
        Line2D(
            [0.452, 0.452],
            [0.040, 0.506],
            transform=fig.transFigure,
            color=RULE,
            lw=0.72,
        )
    )
    panel_title(fig, 0.468, 0.504, "d", "Eighteen US disasters across 16 states")
    data = pd.read_csv(
        inputs / "county_event_map.csv", dtype={"county": str, "state_fips": str}
    )
    cohort = json.loads((inputs / "map_sources.json").read_text())["cohort"]
    states = gpd.GeoDataFrame.from_features(
        json.loads(
            gzip.decompress((inputs / "conus_states_2019.geojson.gz").read_bytes())
        ),
        crs=4326,
    ).to_crs(5070)
    assert len(states) == 49
    assert len(data) == cohort["county_events"] == 118 and data.county.nunique() == 103
    february = data.loc[data.physical_event.eq(FEBRUARY_STORM)]
    assert february.state_fips.nunique() == 6 and february.county.nunique() == 45

    ax = fig.add_axes([0.462, 0.096, 0.520, 0.388])
    studied_states = set(data.state_fips.unique())
    state_colors = [
        "#EFEAF6" if s in set(february.state_fips)
        else "#ECF1F4" if s in studied_states
        else "#F4F6F7"
        for s in states.state_fips
    ]
    states.plot(ax=ax, color=state_colors, edgecolor="#C7D0D6", linewidth=0.45)
    xmin, ymin, xmax, ymax = states.total_bounds
    ax.set(xlim=(xmin - 55_000, xmax + 80_000), ylim=(ymin - 85_000, ymax + 70_000))
    ax.set_aspect("equal")
    ax.set_axis_off()

    # Cartographic insets for Alaska and Hawaii (no sampled disasters in either state)
    ak_hi = gpd.GeoDataFrame.from_features(
        json.loads(
            gzip.decompress((inputs / "ak_hi_states_2019.geojson.gz").read_bytes())
        ),
        crs=4326,
    )
    ak = ak_hi[ak_hi["state_fips"].eq("02")].to_crs(3338)
    hi = ak_hi[ak_hi["state_fips"].eq("15")].to_crs(
        "+proj=aea +lat_1=8 +lat_2=18 +lat_0=13 +lon_0=-157 +datum=NAD83 +units=m +no_defs"
    )
    inset_specs = [
        (ak, [0.468, 0.114, 0.095, 0.082], "AK", 0.07),
        (hi, [0.568, 0.114, 0.056, 0.058], "HI", 0.12),
    ]
    for gdf_sub, rect, tag, pad_frac in inset_specs:
        ax_in = fig.add_axes(rect, facecolor="#FAFBFD")
        gdf_sub.plot(ax=ax_in, color="#F4F6F7", edgecolor="#C7D0D6", linewidth=0.42)
        ix0, iy0, ix1, iy1 = gdf_sub.total_bounds
        dx, dy = (ix1 - ix0) * pad_frac, (iy1 - iy0) * pad_frac
        ax_in.set(xlim=(ix0 - dx, ix1 + dx), ylim=(iy0 - dy * 1.4, iy1 + dy))
        ax_in.set_aspect("equal")
        ax_in.set_xticks([])
        ax_in.set_yticks([])
        for sp in ax_in.spines.values():
            sp.set_visible(True)
            sp.set_color("#D5DDE2")
            sp.set_linewidth(0.55)
        ax_in.text(
            0.06,
            0.08,
            tag,
            transform=ax_in.transAxes,
            ha="left",
            va="bottom",
            fontsize=5.35,
            weight="bold",
            color="#62717B",
        )

    coverage = data.groupby("county", as_index=False).agg(
        x_m=("x_m", "first"), y_m=("y_m", "first"), records=("records", "sum")
    )
    by_hazard = data.groupby(["county", "hazard_group"]).records.sum()
    for county in coverage.sort_values("records", ascending=False).itertuples(index=False):
        point = (county.x_m, county.y_m)
        radius = dot_radius(county.records)
        start = 90.0
        for hazard, count in by_hazard.loc[county.county].items():
            end = start + 360 * count / county.records
            ax.add_patch(
                Wedge(
                    point,
                    radius,
                    start,
                    end,
                    fc=HAZARDS[hazard][1],
                    ec="none",
                    zorder=3,
                )
            )
            start = end
        is_harris = county.county == "48201"
        ax.add_patch(
            Circle(
                point,
                radius,
                fill=False,
                ec=INK if is_harris else "white",
                lw=1.05 if is_harris else 0.48,
                zorder=5 if is_harris else 3,
            )
        )

    halo = [patheffects.withStroke(linewidth=2.3, foreground="white")]
    for event, county_anchors, name, (x, y), alignment in EVENT_LABELS:
        selected = data.loc[data.physical_event.eq(event)].set_index("county")
        for county_code, tail in county_anchors:
            point = tuple(selected.loc[county_code, ["x_m", "y_m"]])
            ax.annotate(
                "",
                xy=point,
                xytext=tail,
                textcoords="axes fraction",
                arrowprops=dict(
                    arrowstyle="-", color="#7C8B95", lw=0.62, shrinkA=1.0, shrinkB=3.0
                ),
                zorder=4,
            )
        ax.text(
            x,
            y,
            name,
            transform=ax.transAxes,
            ha=alignment,
            va="top",
            fontsize=6.25,
            weight="bold",
            color=VIOLET_DEEP if event == FEBRUARY_STORM else INK,
            path_effects=halo,
            zorder=6,
        )

    hazards = [
        Line2D([], [], marker="o", ls="none", color=color, ms=4.2, label=label)
        for label, color in HAZARDS.values()
    ]
    fig.legend(
        handles=hazards,
        loc="upper left",
        bbox_to_anchor=(0.468, 0.086),
        ncol=2,
        frameon=False,
        fontsize=6.15,
        handlelength=0.78,
        handletextpad=0.34,
        columnspacing=0.80,
        labelspacing=0.30,
        borderaxespad=0,
    )
    fig.canvas.draw()
    points_per_metre = ax.bbox.width * 72 / fig.dpi / np.ptp(ax.get_xlim())
    fig.text(0.752, 0.066, "Records:", fontsize=6.15, color=INK, va="center")
    size_handles = [
        Line2D(
            [],
            [],
            marker="o",
            ls="none",
            mfc="#B0BCC4",
            mec="none",
            ms=2 * dot_radius(records) * points_per_metre,
            label=label,
        )
        for records, label in [(5000, "5k"), (25_000, "25k"), (100_000, "100k")]
    ]
    fig.legend(
        handles=size_handles,
        loc="center left",
        bbox_to_anchor=(0.806, 0.066),
        ncol=3,
        frameon=False,
        fontsize=6.00,
        handlelength=1.15,
        handletextpad=0.42,
        columnspacing=1.05,
        borderaxespad=0,
    )


def render(assets):
    fig = plt.figure(figsize=(7.90, 6.75), dpi=144, facecolor="white")
    inputs = assets.root / DATA_DIR
    collapse_panel(fig, assets.root)
    harris_reveal_panels(fig, assets.root)
    fig.add_artist(
        Line2D(
            [0.022, 0.978],
            [0.528, 0.528],
            transform=fig.transFigure,
            color=RULE,
            lw=0.72,
        )
    )
    map_panel(fig, inputs)
    png = assets.main / f"{FIGURE}.png"
    fig.savefig(png, dpi=DPI, facecolor="white")
    fig.savefig(assets.main / f"{FIGURE}.pdf", facecolor="white")
    plt.close(fig)
    print(f"Saved {png} and {assets.main / (FIGURE + '.pdf')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[2]
    )
    args = parser.parse_args()
    style()
    render(Assets(args.repo.resolve()))
