"""Response profiles and event contrasts for Figure 2 and Extended Data Fig. 2."""

import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib import patheffects
from matplotlib import pyplot as plt

from framework import DATA_DIR as MAP_DATA_DIR, HAZARDS, HERO_TEAL
from plot_style import (
    fig,
    grid,
    save,
    title,
    err,
    handle,
    zero,
    INK,
    GREY,
    TEAL,
)

EVENT_NAMES = {
    "Delta_2020_Lafayette": "Delta",
    "Detroit_flood_2021": "Detroit flood",
    "Henri_2021_NYC": "Henri",
    "Ian_2022_FortMyers": "Ian",
    "Ida_2021": "Ida",
    "Isaias_2020_NYC": "Isaias",
    "Laura_2020": "Laura",
    "Nicholas_2021_Houston": "Nicholas",
    "Zeta_2020_NewOrleans": "Zeta",
    "dorian_2019": "Dorian",
    "hanna_2020": "Hanna",
    "february_winter_storm_sequence_20210210": "Feb. 2021 winter storm",
    "iowa_derecho_20200810": "Iowa derecho",
    "midwest_derecho_20211215": "Midwest derecho",
    "oklahoma_ice_storm_20201026": "Oklahoma ice",
    "sally_2020": "Sally",
    "virginia_snowstorm_20220103": "Virginia snow",
    "western_wind_fire_system_20200907": "Western wind & fire",
}


# Unified Nature Climate Change / Communications / Methods palette (matching Figs. 1 & 4)
HERO_BLUE = "#337BAC"
BLUE_MIST = "#90B4CF"
SLATE_NAVY = "#4C6C9A"
ROSE_MODEL = "#D5697F"
OBSERVED = "#337BAC"
TEXT_DARK = "#273C47"
COND_VIOLET = "#8F7BB8"
REF_SAND = "#C89F4F"
REF_GREY = "#94A2AA"
BANDS = ["b1", "b2", "b3", "b4", "b5"]
RAW_BANDS = ["raw_b1", "raw_b2", "raw_b3", "raw_b4", "raw_b5"]
GROUP_LABELS = ["1\nRarely out", "2", "3\nIntermediate", "4", "5\nAlmost daily"]


def county_profiles(directions, metric, cols=BANDS):
    keys = ["physical_event", "county"]
    halves = directions.loc[directions.metric.eq(metric)].set_index(
        keys + ["training_half"], verify_integrity=True
    )
    assert set(halves.index.get_level_values("training_half")) == {0, 1}
    grouped = halves.groupby(level=keys, sort=True)[cols]
    assert grouped.size().eq(2).all() and grouped.count().eq(2).all().all()
    profiles = grouped.mean()
    assert len(profiles) == 118
    return profiles


def bootstrap_band_means(frame, bootstrap):
    """Whole-disaster bootstrap pointwise 95% intervals for a 118-unit table."""
    event = frame.groupby(level="physical_event", sort=True)
    sums = event.sum().to_numpy()
    counts = event.size().to_numpy()
    n_events = len(counts)
    assert n_events == bootstrap["events"] == 18
    sampled = np.random.default_rng(bootstrap["bootstrap_seed"]).integers(
        n_events, size=(bootstrap["bootstrap_draws"], n_events)
    )
    replicates = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)[:, None]
    low, high = np.quantile(replicates, [0.025, 0.975], axis=0)
    return frame.mean().to_numpy(), low, high


def rebased_tract_curve(profiles, bootstrap):
    """Estimate differences from group 1 using the same whole-disaster replicates."""
    contrasts = profiles.sub(profiles["b1"], axis="index")
    return bootstrap_band_means(contrasts, bootstrap)


def centred_shape_ci(raw_profiles, observed_means, bootstrap):
    """Pointwise 95% CI for the within-county centred response shape."""
    centred = raw_profiles.sub(raw_profiles.mean(axis=1), axis="index")
    mean_dev, lo_dev, hi_dev = bootstrap_band_means(centred, bootstrap)
    grand_mean = float(np.mean(observed_means))
    np.testing.assert_allclose(
        mean_dev, observed_means - grand_mean, atol=0.03, rtol=0
    )
    return grand_mean + lo_dev, grand_mean + hi_dev, centred + grand_mean


def heading(figure, x, y, letter, text):
    figure.text(x, y, letter, fontsize=11.4, weight="bold", va="top")
    figure.text(x + 0.024, y - 0.002, text, fontsize=9.35, weight="bold", va="top")


def group_axis(ax, label):
    ax.set(
        xlim=(0.40, 5.76),
        xticks=range(1, 6),
        xticklabels=GROUP_LABELS,
        ylabel=label,
        xlabel="Usual local activity group",
    )
    ax.tick_params(axis="x", labelsize=6.85, pad=2.2)


def county_response(ax, assets):
    """Panel a: Continuous 10-decile response curve across usual local activity rate (0%-100%, 2,347 strata)."""
    cdir = assets.root / "source_tables/fig1_collapse_20261214"
    dec = pd.read_csv(cdir / "fig3a_decile_continuous_118.csv")
    tex = pd.read_csv(cdir / "fig3a_county_decile_profiles_118.csv", dtype={"county": str})
    assert len(dec) == 10

    # Background micro-texture: all 118 individual centred county decile curves on actual r_pct
    for _, g in tex.groupby(["physical_event", "county"]):
        g = g.sort_values("dec10")
        ax.plot(g["r_pct"], g["obs_centred"], color="#A9C0D4", lw=0.40, alpha=0.14, zorder=0)

    r_x = dec["r_pct"].to_numpy()
    obs_y = dec["obs_pp"].to_numpy()
    ax.fill_between(
        r_x,
        dec["shape_lo_pp"],
        dec["shape_hi_pp"],
        color=BLUE_MIST,
        alpha=0.30,
        lw=0,
        zorder=1,
    )

    halo = [patheffects.withStroke(linewidth=2.2, foreground="white")]
    for col, ref_label, line, y_off in [
        ("pred_level_pp", "Uniform", "-.", 0.35),
        ("pred_prop_pp", "Proportional", ":", 0.35),
    ]:
        yv = dec[col].to_numpy()
        ax.plot(r_x, yv, color="#98A6B0", ls=line, lw=1.10, alpha=0.88, zorder=2)
        ax.text(
            r_x[-1] + 1.6,
            float(yv[-1]) + y_off,
            ref_label,
            fontsize=5.80,
            color="#6E7F8A",
            ha="left",
            va="center",
            path_effects=halo,
            clip_on=False,
            zorder=4,
        )

    # Common odds model (Eq. 1) in warm rose for clean separation from blue Observed curve
    ax.plot(
        r_x,
        dec["pred_odds_pp"],
        color=ROSE_MODEL,
        ls="--",
        lw=1.75,
        marker="s",
        ms=3.1,
        mfc="white",
        mec=ROSE_MODEL,
        mew=0.95,
        label="Common odds (Eq. 1)",
        zorder=4,
    )
    # Observed 10-decile continuous arch in Nature Climate Change deep oceanic blue
    ax.plot(
        r_x,
        obs_y,
        color=HERO_BLUE,
        lw=2.15,
        marker="o",
        ms=4.1,
        mfc=HERO_BLUE,
        mec="white",
        mew=0.65,
        label="Observed",
        zorder=5,
    )

    # Clean endpoint and crest callouts (D1=9.4, D6=19.9, D10=13.2 pp)
    for idx, offset, ha in [
        (0, (-6.5, -1.5), "right"),
        (5, (0.0, 9.0), "center"),
        (9, (5.5, -1.5), "left"),
    ]:
        ax.annotate(
            f"{obs_y[idx]:.1f}",
            (r_x[idx], obs_y[idx]),
            xytext=offset,
            textcoords="offset points",
            color=HERO_BLUE,
            weight="bold",
            fontsize=6.95,
            ha=ha,
            va="center",
            path_effects=halo,
            zorder=7,
        )

    handles = [
        Line2D([], [], color=HERO_BLUE, marker="o", mfc=HERO_BLUE, mec="white", mew=0.55, ms=4.1, lw=2.1, label="Observed (10 deciles)"),
        Patch(facecolor=BLUE_MIST, alpha=0.38, edgecolor="none", label="95% shape CI"),
        Line2D([], [], color=ROSE_MODEL, marker="s", mfc="white", mec=ROSE_MODEL, mew=0.95, ms=3.2, lw=1.70, ls="--", label="Common odds (Eq. 1)"),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(-0.025, 1.025),
        ncol=3,
        frameon=False,
        fontsize=6.00,
        handlelength=1.65,
        handletextpad=0.35,
        columnspacing=0.60,
        borderaxespad=0.08,
    )
    ax.set(
        xlim=(8.0, 108.0),
        ylim=(0.0, 27.5),
        xticks=[20, 40, 60, 80, 100],
        xticklabels=["20%", "40%", "60%", "80%", "100%"],
        yticks=(0, 5, 10, 15, 20, 25),
        xlabel="Usual local activity rate ($r$)",
        ylabel="Local activity decline (pp)",
    )
    ax.tick_params(axis="x", labelsize=6.85, pad=2.2)


def within_tract_response(ax, assets):
    tab_dir = assets.root / "source_tables/fig1_collapse_20261214"
    dec_df = pd.read_csv(tab_dir / "fig3b_within_tract_decile10_summary_118.csv", float_precision="round_trip")
    con_df = pd.read_csv(tab_dir / "fig3b_within_tract_decile10_contrasts_118.csv", float_precision="round_trip")
    marg = dec_df.query("metric == 'marginal' and weighting == 'county'").sort_values("decile")
    cond = dec_df.query("metric == 'conditional' and weighting == 'county'").sort_values("decile")
    c_marg = con_df.query("metric == 'marginal' and weighting == 'county' and quantity == 'd6_minus_d10'").iloc[0]
    c_cond = con_df.query("metric == 'conditional' and weighting == 'county' and quantity == 'd6_minus_d10'").iloc[0]

    r_x = marg["r_pct"].to_numpy()
    m_y = marg["estimate_pp"].to_numpy()
    halo = [patheffects.withStroke(linewidth=2.2, foreground="white")]

    # 118-county IQR fan across all 10 continuous activity deciles
    ax.fill_between(
        r_x,
        marg["q25_pp"].to_numpy(),
        marg["q75_pp"].to_numpy(),
        color="#ECF1F4",
        alpha=0.95,
        lw=0,
        zorder=0,
    )
    # Whole-disaster 95% shape CI ribbon
    ax.fill_between(
        r_x,
        marg["low_pp"].to_numpy(),
        marg["high_pp"].to_numpy(),
        color=BLUE_MIST,
        alpha=0.32,
        lw=0,
        zorder=2,
    )
    # Primary within-tract 10-decile curve on continuous r axis
    ax.plot(
        r_x,
        m_y,
        color=OBSERVED,
        ls="-",
        lw=2.35,
        marker="o",
        ms=4.3,
        mfc=OBSERVED,
        mec="white",
        mew=0.60,
        zorder=5,
    )
    # Excluding outside travel overlaid crisply so similarity across all 10 deciles is directly visible
    ax.plot(
        cond["r_pct"].to_numpy(),
        cond["estimate_pp"].to_numpy(),
        color=COND_VIOLET,
        ls="--",
        lw=1.30,
        marker="s",
        ms=2.4,
        mfc="white",
        mec=COND_VIOLET,
        mew=0.85,
        zorder=6,
    )

    # Highlight crest (D6 at r = 76.1%) and rightmost extreme (D10 at r = 95.4%)
    peak_idx = int(np.argmax(m_y))
    peak_x, peak_y = float(r_x[peak_idx]), float(m_y[peak_idx])
    end_x, end_y = float(r_x[-1]), float(m_y[-1])
    np.testing.assert_allclose(peak_y - end_y, float(c_marg["estimate_pp"]), atol=1e-9, rtol=0)

    ax.annotate(
        f"{peak_y:.1f}",
        (peak_x, peak_y),
        xytext=(0.0, 8.5),
        textcoords="offset points",
        color=HERO_BLUE,
        weight="bold",
        fontsize=6.85,
        ha="center",
        va="bottom",
        path_effects=halo,
        zorder=7,
    )
    ax.annotate(
        f"{end_y:.1f}",
        (end_x, end_y),
        xytext=(-6.5, -9.0),
        textcoords="offset points",
        color=HERO_BLUE,
        weight="bold",
        fontsize=6.70,
        ha="center",
        va="top",
        path_effects=halo,
        zorder=7,
    )

    arrow_x = 100.8
    ax.hlines(
        [end_y, peak_y],
        [end_x + 1.1, peak_x + 1.5],
        arrow_x,
        color="#87999F",
        lw=0.72,
        ls=(0, (2.2, 2.2)),
        zorder=3,
    )
    ax.annotate(
        "",
        xy=(arrow_x, peak_y),
        xytext=(arrow_x, end_y),
        arrowprops=dict(arrowstyle="<->", lw=1.05, color=HERO_BLUE, mutation_scale=7.8),
        zorder=6,
    )
    ax.text(
        104.2,
        15.65,
        f"{c_marg['estimate_pp']:.2f} pp\n[{c_marg['sim_low_pp']:.2f}, {c_marg['sim_high_pp']:.2f}]",
        ha="right",
        va="bottom",
        color=HERO_BLUE,
        weight="bold",
        fontsize=6.60,
        linespacing=1.18,
        path_effects=halo,
        zorder=7,
    )
    ax.text(
        104.2,
        12.40,
        f"{c_cond['estimate_pp']:.2f} pp cond.",
        ha="right",
        va="bottom",
        color="#73609E",
        fontsize=6.15,
        path_effects=halo,
        zorder=7,
    )

    zero(ax)
    handles = [
        Line2D([], [], color=HERO_BLUE, marker="o", mfc=HERO_BLUE, mec="white", mew=0.55, ms=3.9, lw=2.0, label="All days (10 deciles)"),
        Line2D(
            [],
            [],
            color=COND_VIOLET,
            marker="s",
            mfc="white",
            mec=COND_VIOLET,
            mew=0.90,
            ms=3.0,
            lw=1.45,
            ls="--",
            label="Excl. outside travel",
        ),
        Patch(facecolor=BLUE_MIST, alpha=0.40, edgecolor="none", label="95% CI (all days)"),
        Patch(facecolor="#ECF1F4", edgecolor="#D2DCE2", lw=0.5, label="County IQR (n = 118)"),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(-0.015, 1.022),
        ncol=2,
        frameon=False,
        fontsize=6.35,
        handlelength=1.40,
        columnspacing=0.85,
        borderaxespad=0.08,
    )
    ax.set(
        xlim=(8.0, 108.0),
        ylim=(-4.0, 22.8),
        xticks=[20, 40, 60, 80, 100],
        xticklabels=["20%", "40%", "60%", "80%", "100%"],
        yticks=(0, 5, 10, 15, 20),
        xlabel="Usual local activity rate ($r$)",
        ylabel="Decline vs. lowest decile (pp)",
    )
    ax.tick_params(axis="x", labelsize=6.85, pad=2.2)


def spatial_invariance_and_model_test(ax, assets, directions):
    """Panel c: 118-county 1:1 bubble invariance + embedded model sign-reversal inset."""
    marg = (
        directions.loc[directions.metric.eq("marginal")]
        .groupby(["physical_event", "county"], as_index=False)
        .agg(
            county_gap=("raw_mid_high", "mean"),
            tract_gap=("mid_high", "mean"),
            tracts=("tracts", "mean"),
        )
    )
    roster = pd.read_csv(
        assets.root / MAP_DATA_DIR / "county_event_map.csv", dtype={"county": str}
    )
    hazards = (
        roster[["physical_event", "hazard_group"]]
        .drop_duplicates()
        .set_index("physical_event", verify_integrity=True)
    )
    assert len(marg) == 118
    marg["color"] = marg["physical_event"].map(lambda e: HAZARDS[hazards.loc[e, "hazard_group"]][1])

    # Clean white canvas matching Panels a, b and d (no inconsistent blue panel fill)
    ax.axhline(0, color="#C2CDD4", lw=0.70, ls=":", zorder=1)
    ax.axvline(0, color="#C2CDD4", lw=0.70, ls=":", zorder=1)
    ax.plot([-9.5, 19.5], [-9.5, 19.5], color=SLATE_NAVY, lw=1.05, ls="--", zorder=2)
    ax.text(
        19.6,
        17.3,
        "1:1",
        fontsize=6.5,
        color=SLATE_NAVY,
        ha="right",
        va="top",
        style="italic",
        zorder=3,
    )

    # Bubble area scales cleanly with census tract count per county
    sizes = 9.0 + 48.0 * np.sqrt(marg["tracts"] / 600.0)
    order = np.argsort(-marg["tracts"].to_numpy())
    ax.scatter(
        marg["county_gap"].to_numpy()[order],
        marg["tract_gap"].to_numpy()[order],
        s=sizes.to_numpy()[order],
        c=marg["color"].to_numpy()[order],
        alpha=0.84,
        edgecolors="white",
        linewidths=0.6,
        zorder=4,
    )

    corr = marg["county_gap"].corr(marg["tract_gap"])
    pos_counties = int(marg["tract_gap"].gt(0).sum())
    retention = 100.0 * marg["tract_gap"].mean() / marg["county_gap"].mean()
    ax.text(
        0.04,
        0.96,
        f"r = {corr:.2f}  ·  {retention:.0f}% retained\n{pos_counties} of 118 county units > 0",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.85,
        weight="bold",
        color=TEXT_DARK,
        linespacing=1.28,
        zorder=6,
    )
    # Compact tract-count bubble scale right below stats in the open upper-left sky
    ax.text(
        0.04,
        0.815,
        "Tracts:",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=6.15,
        color="#66737B",
        zorder=6,
    )
    for idx, (n_tr, lbl) in enumerate([(20, "20"), (150, "150"), (600, "600")]):
        bx = 0.195 + idx * 0.125
        sz = 9.0 + 48.0 * np.sqrt(n_tr / 600.0)
        ax.scatter(
            [bx],
            [0.815],
            s=sz,
            transform=ax.transAxes,
            fc="#B1BEC6",
            ec="white",
            lw=0.5,
            zorder=6,
        )
        ax.text(
            bx + 0.028 + 0.008 * idx,
            0.815,
            lbl,
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=6.0,
            color="#66737B",
            zorder=6,
        )

    ax.set(
        xlim=(-10.0, 20.5),
        ylim=(-10.0, 20.5),
        xticks=[-10, 0, 10, 20],
        yticks=[-10, 0, 10, 20],
        xlabel="County middle minus highest group (pp)",
        ylabel="Within-tract middle minus highest (pp)",
    )


def disaster_contrasts(ax, assets, marginal_profiles):
    units = (marginal_profiles.b3 - marginal_profiles.b5).rename("gap").reset_index()
    raw_events = pd.read_csv(
        assets.within_tract / "shape_events.csv", float_precision="round_trip"
    )
    adjusted = raw_events.query("metric=='marginal' and quantity=='mid_high'").set_index(
        "physical_event", verify_integrity=True
    )
    cond_ev = raw_events.query("metric=='conditional' and quantity=='mid_high'").set_index(
        "physical_event", verify_integrity=True
    )
    overall = (
        assets.current_table("event_directions")
        .query("roster==118")
        .set_index("physical_event", verify_integrity=True)
    )
    roster = pd.read_csv(
        assets.root / MAP_DATA_DIR / "county_event_map.csv", dtype={"county": str}
    )
    hazards = (
        roster[["physical_event", "hazard_group"]]
        .drop_duplicates()
        .set_index("physical_event", verify_integrity=True)
    )
    assert (
        set(adjusted.index)
        == set(overall.index)
        == set(hazards.index)
        == set(EVENT_NAMES)
    )
    assert len(roster) == len(units) == 118
    assert set(zip(units.physical_event, units.county)) == set(
        zip(roster.physical_event, roster.county)
    )
    grouped = units.groupby("physical_event", sort=True).gap
    np.testing.assert_allclose(
        grouped.mean(),
        adjusted.loc[grouped.mean().index, "estimate"],
        rtol=0,
        atol=1e-10,
    )
    np.testing.assert_array_equal(
        grouped.size(), adjusted.loc[grouped.size().index, "units"]
    )

    adjusted = adjusted.sort_values("estimate")
    positive = int(adjusted.estimate.gt(0).sum())
    negative = int(adjusted.estimate.lt(0).sum())
    ax.axhspan(-0.62, negative - 0.5, color="#F6F4F7", zorder=0)
    positions = np.arange(len(adjusted))
    dy = 0.165
    for y, row in zip(positions, adjusted.itertuples()):
        event = row.Index
        points = (
            units.loc[units.physical_event.eq(event)]
            .sort_values("county")
            .gap.to_numpy()
        )
        offsets = np.resize(
            np.array([-0.18, 0.15, 0.04, -0.09, 0.20, -0.03]), len(points)
        )
        ax.scatter(
            points, y + offsets, s=5.5, fc="#8E9FA9", ec="none", alpha=0.28, zorder=2
        )
        overall_gap = overall.loc[event, "middle_minus_high_pp"]
        color = HAZARDS[hazards.loc[event, "hazard_group"]][1]
        ax.plot(
            [overall_gap, row.estimate],
            [y + dy, y - dy],
            color=color,
            lw=0.80,
            alpha=0.58,
            zorder=3,
        )
        ax.scatter(
            [overall_gap],
            [y + dy],
            s=17,
            facecolor="white",
            edgecolor=color,
            lw=0.92,
            zorder=4,
        )
        ax.scatter(
            [row.estimate],
            [y - dy],
            s=21,
            facecolor=color,
            edgecolor="white",
            lw=0.65,
            zorder=5,
        )
        # On the 4 negative rows, overlay conditional (excluding outside travel) reversal so evacuation exceptions are self-evident
        if row.estimate < 0:
            c_val = float(cond_ev.loc[event, "estimate"])
            ax.annotate(
                "",
                xy=(c_val, y - dy),
                xytext=(row.estimate, y - dy),
                arrowprops=dict(arrowstyle="->", color=COND_VIOLET, lw=0.95, shrinkA=3.5, shrinkB=3.5, mutation_scale=6.5),
                zorder=5.5,
            )
            ax.scatter(
                [c_val],
                [y - dy],
                s=22,
                marker="D",
                facecolor=COND_VIOLET,
                edgecolor="white",
                lw=0.55,
                zorder=6,
            )
    zero(ax, True)
    ax.set(
        yticks=positions,
        yticklabels=[EVENT_NAMES[n] for n in adjusted.index],
        xlim=(-8.5, 16.5),
        xticks=[-5, 0, 5, 10, 15],
        ylim=(-0.62, len(adjusted) - 0.30),
        xlabel="Middle minus highest group (pp)",
    )
    ax.tick_params(axis="y", length=0, labelsize=6.35, pad=2.8)
    ax.text(
        15.8,
        1.92,
        f"Negative ({negative}/18)",
        ha="right",
        va="center",
        fontsize=5.85,
        color="#6A5B8E",
    )
    ax.scatter(
        [7.45],
        [1.12],
        s=15,
        marker="D",
        facecolor=COND_VIOLET,
        edgecolor="white",
        lw=0.45,
        zorder=6,
    )
    ax.text(
        15.8,
        1.12,
        "Excl. outside travel",
        ha="right",
        va="center",
        fontsize=5.65,
        color="#6A5B8E",
    )
    return positive, len(adjusted)


def render(assets):
    figure = plt.figure(figsize=(7.75, 7.20), facecolor="white")
    # Balanced high-density 2x2 layout with clean separation between rows
    a = figure.add_axes([0.088, 0.608, 0.386, 0.270])
    b = figure.add_axes([0.582, 0.608, 0.390, 0.270])
    c = figure.add_axes([0.088, 0.114, 0.386, 0.348])
    d = figure.add_axes([0.662, 0.114, 0.312, 0.348])
    for ax in (a, b, c, d):
        ax.grid(False, which="both")

    curves = assets.current_table("five_band_curves").query(
        "roster==118 and weighting=='county'"
    )
    curves_rmse = assets.current_table("shape_rmse").query(
        "roster==118 and weighting=='county'"
    )
    directions = pd.read_csv(
        assets.within_tract / "shape_directions.csv",
        dtype={"county": str},
        float_precision="round_trip",
    )
    bootstrap = json.loads((assets.within_tract / "run_summary.json").read_text())
    raw_profiles = county_profiles(directions, "marginal", cols=RAW_BANDS)
    county_response(a, assets)

    profiles = {
        metric: county_profiles(directions, metric)
        for metric in ("marginal", "conditional")
    }
    intervals = pd.read_csv(
        assets.within_tract / "shape_estimates.csv", float_precision="round_trip"
    )
    intervals = intervals.query("weighting=='county'").set_index(
        ["metric", "quantity"], verify_integrity=True
    )
    within_tract_response(b, assets)

    spatial_invariance_and_model_test(c, assets, directions)
    positive, disasters = disaster_contrasts(d, assets, profiles["marginal"])

    heading(figure, 0.022, 0.976, "a", "Declines across everyday routines")
    heading(figure, 0.514, 0.976, "b", "Declines within the same tract")
    heading(figure, 0.022, 0.506, "c", "Group contrasts in 118 county units")
    heading(
        figure,
        0.514,
        0.506,
        "d",
        f"Contrasts across 18 disasters ({positive}/18 > 0)",
    )

    keys = [
        Line2D(
            [],
            [],
            marker="o",
            ms=4.1,
            color=GREY,
            markerfacecolor="white",
            ls="none",
            label="County overall",
        ),
        Line2D(
            [],
            [],
            marker="o",
            ms=4.1,
            color=GREY,
            markeredgecolor="white",
            markeredgewidth=0.55,
            ls="none",
            label="Within tract",
        ),
        Line2D(
            [],
            [],
            marker="D",
            ms=3.8,
            color=COND_VIOLET,
            markeredgecolor="white",
            markeredgewidth=0.5,
            ls="none",
            label="Excl. outside",
        ),
        Line2D(
            [],
            [],
            marker="o",
            ms=2.4,
            color="#A8B5BC",
            ls="none",
            label="County",
        ),
    ]
    figure.legend(
        handles=keys,
        loc="lower left",
        bbox_to_anchor=(0.546, 0.466),
        ncol=4,
        frameon=False,
        fontsize=5.85,
        columnspacing=0.55,
        handlelength=0.70,
        handletextpad=0.28,
        borderaxespad=0,
    )

    # Shared 4-hazard legend cleanly centred below Panels c and d
    colors = [
        Line2D([], [], marker="o", ms=4.3, color=color, ls="none", label=label)
        for label, color in HAZARDS.values()
    ]
    figure.legend(
        handles=colors,
        loc="lower center",
        bbox_to_anchor=(0.525, 0.014),
        ncol=4,
        frameon=False,
        fontsize=6.75,
        columnspacing=1.25,
        handlelength=0.85,
        handletextpad=0.40,
        borderaxespad=0,
    )
    pdf_path = assets.main / "fig_3.pdf"
    png_path = assets.main / "fig_3.png"
    figure.savefig(pdf_path, facecolor="white")
    save(figure, png_path)
    print(f"Saved {png_path} and {pdf_path}")


def sensitivity(assets):
    from matplotlib.patches import Patch

    f = plt.figure(figsize=(8.05, 5.05), facecolor="white")
    gs = f.add_gridspec(2, 2, left=0.175, right=0.975, top=0.922, bottom=0.105, wspace=0.40, hspace=0.42)
    a = f.add_subplot(gs[0, 0])
    b = f.add_subplot(gs[0, 1])
    c = f.add_subplot(gs[1, 0])
    d = f.add_subplot(gs[1, 1])

    blue_main = HERO_BLUE
    blue_soft = "#D5E8F1"
    slate_navy = "#4C6C9A"
    muted_lbl = "#5E6E78"

    # --- Panel a: Paired horizontal shaded bars from 0 + 95% CI whiskers + numeric readouts ---
    shape = (
        assets.current_table("shape_rmse")
        .query("roster==118")
        .set_index(["weighting", "statistic"])
    )
    bar_h = 0.29
    for y, model in zip([2, 1, 0], ["odds", "level", "proportion"]):
        for w, dy, fill_c, edge_c, open_ in [
            ("county", +0.165, blue_soft, blue_main, False),
            ("event", -0.165, "white", slate_navy, True),
        ]:
            r = shape.loc[w, model]
            yy = y + dy
            a.barh(
                yy,
                r.estimate_pp,
                height=bar_h,
                color=fill_c,
                edgecolor=edge_c,
                linewidth=0.95,
                zorder=2,
            )
            a.plot([r.low_pp, r.high_pp], [yy, yy], color=edge_c, lw=1.25, zorder=4)
            a.plot(
                r.estimate_pp,
                yy,
                marker="o" if not open_ else "s",
                ms=3.6,
                mfc=edge_c if not open_ else "white",
                mec=edge_c,
                mew=0.95,
                zorder=5,
            )
            a.text(
                r.high_pp + 0.16,
                yy,
                f"{r.estimate_pp:.2f}",
                va="center",
                ha="left",
                fontsize=6.2,
                color=edge_c,
                fontweight="bold" if (w == "county" and model == "odds") else "normal",
                zorder=6,
            )
    a.set(
        yticks=[2, 1, 0],
        yticklabels=["Common odds", "Uniform shift", "Proportional"],
        xlim=(0, 8.7),
        xticks=[0, 2, 4, 6, 8],
        ylim=(-0.55, 2.78),
        xlabel="Within-county shape RMSE (pp)",
    )
    a.legend(
        handles=[
            Patch(facecolor=blue_soft, edgecolor=blue_main, lw=0.95, label="County weight"),
            Patch(facecolor="white", edgecolor=slate_navy, lw=0.95, label="Disaster weight"),
        ],
        loc="upper right",
        frameon=False,
        fontsize=6.3,
        ncol=2,
        handlelength=1.1,
        handletextpad=0.35,
        columnspacing=0.8,
    )
    a.grid(False, which="both")
    title(a, "a", "Centred prediction errors · 118 units")

    # --- Panel b: Shaded positive contrast bars from 0 + primary 118-unit reference line ---
    cont = (
        assets.table("fig2_high_contrasts")
        .query("series=='observed'")
        .set_index(["sample_role", "weighting"])
    )
    primary_118 = float(cont.loc[("expansion_200", "county"), "estimate_pp"])
    b.axvline(primary_118, color=blue_main, lw=0.85, ls=(0, (3, 2)), alpha=0.72, zorder=1)
    b.text(
        primary_118 + 0.14,
        2.56,
        f"Primary 118 ({primary_118:.2f})",
        ha="left",
        va="top",
        fontsize=5.9,
        color=blue_main,
    )
    for y, role in zip([2, 1, 0], ["manuscript", "new_counties_five_bands", "expansion_400"]):
        for w, dy, fill_c, edge_c, open_ in [
            ("county", +0.165, blue_soft, blue_main, False),
            ("event", -0.165, "white", slate_navy, True),
        ]:
            r = cont.loc[role, w]
            yy = y + dy
            b.barh(
                yy,
                r.estimate_pp,
                height=bar_h,
                color=fill_c,
                edgecolor=edge_c,
                linewidth=0.95,
                zorder=2,
            )
            b.plot([r.low_pp, r.high_pp], [yy, yy], color=edge_c, lw=1.25, zorder=4)
            b.plot(
                r.estimate_pp,
                yy,
                marker="o" if not open_ else "s",
                ms=3.6,
                mfc=edge_c if not open_ else "white",
                mec=edge_c,
                mew=0.95,
                zorder=5,
            )
    b.set(
        yticks=[2, 1, 0],
        yticklabels=["Earlier sample · 113", "Additional · 143", "≥400 per half · 117"],
        xlim=(-2.3, 7.6),
        xticks=[-2, 0, 2, 4, 6],
        ylim=(-0.55, 2.75),
        xlabel="Middle minus highest group (pp)",
    )
    b.grid(False, which="both")
    zero(b, True)
    title(b, "b", "Group contrasts by sample")

    # --- Panel c: Unity-anchored lollipops inside shaded 0.85-1.15 calibration corridor ---
    ret = assets.table("fig2_retention").set_index(["design", "weight_and_sample"])
    c.axvspan(0.85, 1.15, color="#EAF2F7", alpha=0.65, lw=0, zorder=0)
    c.axvline(1.0, color="#7C8D96", lw=0.85, ls="--", zorder=1)
    c.text(1.015, 3.45, "1.0 (ideal)", ha="left", va="top", fontsize=5.9, color=muted_lbl)
    for y, design, w in [
        (3, "fixed_predictions", "county_equal"),
        (2, "paired_reestimated_predictions", "county_equal"),
        (1, "fixed_predictions", "event_equal"),
        (0, "paired_reestimated_predictions", "event_equal"),
    ]:
        r = ret.loc[design, w]
        is_county = w == "county_equal"
        col = blue_main if is_county else slate_navy
        mk = "o" if design == "fixed_predictions" else "s"
        # Stem anchored from unity (1.0) to observed retention ratio
        c.plot([1.0, r.retention_ratio], [y, y], color=col, lw=2.3, alpha=0.35, zorder=2)
        c.plot([r.ratio_low, r.ratio_high], [y, y], color=col, lw=1.25, zorder=3)
        c.plot(
            r.retention_ratio,
            y,
            marker=mk,
            ms=4.5,
            mfc=col if is_county else "white",
            mec=col,
            mew=1.05,
            zorder=5,
        )
        c.text(
            r.retention_ratio,
            y + 0.19,
            f"{r.retention_ratio:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color=col,
            fontweight="bold" if is_county else "normal",
        )
    c.set(
        yticks=[3, 2, 1, 0],
        yticklabels=["County · fixed (113)", "County · re-est. (82)", "Disaster · fixed (113)", "Disaster · re-est. (82)"],
        xlim=(0.35, 1.24),
        xticks=[0.4, 0.6, 0.8, 1.0, 1.2],
        ylim=(-0.55, 3.72),
        xlabel="Cross-window calibration slope ratio",
    )
    c.grid(False, which="both")
    title(c, "c", "Calibration across baseline windows")

    # --- Panel d: Paired RMSE reduction dumbbells (Separate strata -> Common odds Eq. 1) ---
    cmp = assets.table("fig2_shared_vs_bin_rmse_pp").set_index("units")
    for y, n in [(1, 113), (0, 205)]:
        r = cmp.loc[n]
        # Crisp arrow from Separate strata (flexible) to Common odds (common)
        d.annotate(
            "",
            xy=(r.common + 0.12, y),
            xytext=(r.flexible - 0.12, y),
            arrowprops=dict(arrowstyle="-|>", color=blue_main, lw=1.35, mutation_scale=8.5, shrinkA=2, shrinkB=2),
            zorder=3,
        )
        d.plot(
            r.flexible,
            y,
            marker="s",
            ms=5.2,
            mfc="white",
            mec=slate_navy,
            mew=1.15,
            zorder=4,
        )
        d.plot(
            r.common,
            y,
            marker="o",
            ms=5.6,
            mfc=blue_main,
            mec="white",
            mew=0.75,
            zorder=5,
        )
        mid_x = 0.5 * (r.common + r.flexible)
        # Delta & 95% CI badge above dumbbell (keep inside plot frame)
        badge_x = max(mid_x, 5.75) if n == 113 else mid_x
        badge_ha = "left" if n == 113 else "center"
        d.text(
            badge_x if n == 113 else mid_x,
            y + 0.21,
            f"\u0394 = \u2212{abs(r.delta):.2f} [{r.lo:.2f}, {r.hi:.2f}] pp".replace("-", "\u2212"),
            ha=badge_ha,
            va="bottom",
            fontsize=6.25,
            color=blue_main,
            fontweight="bold",
        )
        # Exact RMSE values beside endpoints
        d.text(
            r.common - 0.35,
            y,
            f"{r.common:.2f}",
            ha="right",
            va="center",
            fontsize=6.2,
            color=blue_main,
            fontweight="bold",
        )
        d.text(
            r.flexible + 0.35,
            y,
            f"{r.flexible:.2f}",
            ha="left",
            va="center",
            fontsize=6.2,
            color=slate_navy,
        )
    d.legend(
        handles=[
            Line2D([], [], ls="none", marker="o", ms=5.0, mfc=blue_main, mec="white", mew=0.6, label="Common odds (Eq. 1)"),
            Line2D([], [], ls="none", marker="s", ms=4.8, mfc="white", mec=slate_navy, mew=1.1, label="Separate strata"),
        ],
        loc="upper right",
        frameon=False,
        fontsize=6.25,
        ncol=1,
        handlelength=1.1,
        handletextpad=0.35,
    )
    d.text(
        0.02,
        0.04,
        "\u2190 Lower out-of-sample error",
        transform=d.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.9,
        color=muted_lbl,
    )
    d.set(
        yticks=[1, 0],
        yticklabels=["Earlier sample · 113", "Additional · 205"],
        xlim=(5.2, 18.4),
        xticks=[6, 9, 12, 15, 18],
        ylim=(-0.55, 1.68),
        xlabel="Out-of-sample RMSE (pp)",
    )
    d.grid(False, which="both")
    title(d, "d", "Common odds vs. separate strata")

    for ax in (a, b, c, d):
        ax.tick_params(axis="y", length=0, labelsize=6.85)
        ax.tick_params(axis="x", labelsize=6.8)
    ed_pdf = assets.ext / "ed_2.pdf"
    ed_png = assets.ext / "ed_2.png"
    f.savefig(ed_pdf, facecolor="white")
    save(f, ed_png)
    print(f"Saved {ed_png} and {ed_pdf}")


if __name__ == "__main__":
    from plot_style import Assets, style

    style()
    assets = Assets(Path(__file__).resolve().parents[2])
    render(assets)
    sensitivity(assets)
