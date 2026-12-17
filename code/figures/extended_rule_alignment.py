"""Extended Data Fig. 5. Equal-disaster robustness: baseline reversal, alignment as disruptions intensify, and individual vs. mean Eq. 1."""

from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from plot_style import Assets, save, style

DARK = "#273C47"
TITLE_INK = "#16232B"
MUTED = "#5C6C76"
SPINE = "#7C8C94"
SLATE_NAVY = "#4C6C9A"
MEAN_LAV = "#8F7BB8"
MEAN_SOFT = "#DDD7EA"

BLUE_MAIN = "#337BAC"
BLUE_SOFT = "#90B4CF"
BLUE_PALE = "#D5E8F1"
ROSE_MAIN = "#D5697F"
ROSE_SOFT = "#E9B6BE"
ROSE_PALE = "#F9E6EA"

TRAITS = [
    ("household_income", "Median income", "Income"),
    ("home_work", "Work from home", "Work home"),
    ("age_65", "Aged 65+", "Aged 65+"),
    ("density", "Pop. density", "Density"),
    ("no_vehicle", "No vehicle", "No vehicle"),
    ("service_trades_production", "Service & trades", "Service"),
]


def load_alignment_data(assets):
    pre = pd.read_csv(
        assets.current / "continuous_acs_profiles.csv", float_precision="round_trip"
    )
    out = pd.read_csv(
        assets.within_tract / "acs_estimates.csv", float_precision="round_trip"
    )
    pre_c = pre[pre.roster.eq(118) & pre.weighting.eq("county")].set_index(["feature", "outcome"])
    pre_e = pre[pre.roster.eq(118) & pre.weighting.eq("event")].set_index(["feature", "outcome"])

    out_all = out[out.panel.eq("all") & out.weighting.eq("county") & out.scope.eq("all") & out.stat.eq("r")].set_index("feature")
    out_weak = out[out.panel.eq("all") & out.weighting.eq("county") & out.scope.eq("county_weak") & out.stat.eq("r")].set_index("feature")
    out_mid = out[out.panel.eq("all") & out.weighting.eq("county") & out.scope.eq("county_middle") & out.stat.eq("r")].set_index("feature")
    out_strong = out[out.panel.eq("all") & out.weighting.eq("county") & out.scope.eq("county_strong") & out.stat.eq("r")].set_index("feature")

    bundle = assets.gradient_bridge
    aligned = pd.read_csv(bundle / "alignment.csv", float_precision="round_trip")
    joint = aligned[aligned.model.eq("chi")].set_index(["weighting", "scope"], verify_integrity=True)
    summaries = {}
    for key, scope, weight in [
        ("all_county", "all", "county"),
        ("all_event", "all", "event"),
        ("mild", "county_weak", "county"),
        ("moderate", "county_middle", "county"),
        ("severe", "county_strong", "county"),
        ("mild_event", "county_weak", "event"),
        ("severe_event", "county_strong", "event"),
    ]:
        row = joint.loc[(weight, scope)]
        baseline = pre_c if weight == "county" else pre_e
        chi = baseline.xs("chi", level="outcome").r
        selected = out.query(
            "scope == @scope and weighting == @weight and stat == 'r' and panel == 'all'"
        ).set_index("feature").estimate.loc[chi.index]
        np.testing.assert_allclose(
            [row.slope, row["corr"]],
            [chi @ selected / (chi @ chi), selected.corr(chi)],
            rtol=0, atol=1e-12,
        )
        summaries[key] = row.to_dict()
    return pre_c, out_all, out_weak, out_mid, out_strong, summaries


def style_clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ("bottom", "left"):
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

    # Verify alignment integrity
    load_alignment_data(assets)

    pre = pd.read_csv(assets.current / "continuous_acs_profiles.csv", float_precision="round_trip")
    pre_e = pre[pre.roster.eq(118) & pre.weighting.eq("event")].set_index(["feature", "outcome"])

    bundle = assets.gradient_bridge
    aligned = pd.read_csv(bundle / "alignment.csv", float_precision="round_trip")
    ev_sub = aligned.query("weighting == 'event'").set_index(["model", "scope"], verify_integrity=True)

    grads = pd.read_csv(bundle / "gradients.csv", float_precision="round_trip")
    g_ev = grads.query("scope == 'county_strong' and metric == 'r' and weighting == 'event'").set_index(["feature", "model"])

    fig = plt.figure(figsize=(10.55, 4.10), facecolor="white")
    grid = fig.add_gridspec(
        1, 3,
        left=0.112, right=0.982, top=0.775, bottom=0.148,
        wspace=0.31,
        width_ratios=[1.02, 1.00, 1.05],
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])

    halo = [patheffects.withStroke(linewidth=2.0, foreground="white", alpha=0.92)]

    # ------------------------------------------------------------------
    # Panel a: 6-trait baseline reversal dumbbell (mu -> chi, equal disaster)
    # ------------------------------------------------------------------
    style_clean(ax_a)
    n_traits = len(TRAITS)
    y_positions = np.arange(n_traits)[::-1]

    ax_a.axvline(0.0, color=MUTED, lw=0.82, ls=(0, (2.6, 2.2)), zorder=1)
    for sep in np.arange(0.5, n_traits - 0.5, 1.0):
        ax_a.axhline(sep, color="#E8EEF1", lw=0.65, zorder=0)

    for y, (key, label, _) in zip(y_positions, TRAITS):
        mu_row = pre_e.loc[(key, "mu")]
        chi_row = pre_e.loc[(key, "chi")]
        mu_r = float(mu_row["r"])
        chi_r = float(chi_row["r"])
        col_chi = BLUE_MAIN if chi_r > 0 else ROSE_MAIN
        ci_chi_col = BLUE_SOFT if chi_r > 0 else ROSE_SOFT

        # Simultaneous 95% CIs subtly offset above/below the dumbbell arrow
        ax_a.plot(
            [mu_row["simultaneous_low"], mu_row["simultaneous_high"]],
            [y + 0.16, y + 0.16],
            color=MEAN_SOFT,
            lw=1.35,
            solid_capstyle="butt",
            zorder=2,
        )
        ax_a.plot(
            [chi_row["simultaneous_low"], chi_row["simultaneous_high"]],
            [y - 0.16, y - 0.16],
            color=ci_chi_col,
            lw=1.55,
            solid_capstyle="butt",
            zorder=2,
        )

        # Crisp directional reversal arrow from mu -> chi
        ax_a.annotate(
            "",
            xy=(chi_r, y),
            xytext=(mu_r, y),
            arrowprops=dict(
                arrowstyle="-|>",
                color=col_chi,
                lw=1.35,
                mutation_scale=8.5,
                shrinkA=3.5,
                shrinkB=4.5,
            ),
            zorder=3,
        )
        ax_a.scatter(
            [mu_r],
            [y],
            s=28,
            marker="o",
            facecolor="white",
            edgecolor=MEAN_LAV,
            linewidth=1.15,
            zorder=4,
        )
        ax_a.scatter(
            [chi_r],
            [y],
            s=36,
            marker="D",
            facecolor=col_chi,
            edgecolor="white",
            linewidth=0.65,
            zorder=5,
        )

    ax_a.set_yticks(y_positions)
    ax_a.set_yticklabels([t[1] for t in TRAITS], fontsize=7.6, color=DARK)
    ax_a.tick_params(axis="y", length=0, pad=4)
    ax_a.set_ylim(-0.55, n_traits - 0.08)
    ax_a.set_xlim(-0.32, 0.37)
    xticks_a = [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]
    ax_a.set_xticks(xticks_a)
    ax_a.set_xticklabels([f"\u2212{abs(x):.1f}" if x < 0 else ("0" if x == 0 else f"{x:.1f}") for x in xticks_a], fontsize=6.9)
    ax_a.set_xlabel("Baseline within-county r (equal disaster)", fontsize=7.7, labelpad=5)
    ax_a.text(
        -0.305, n_traits - 0.20,
        "All 6 traits reverse sign across zero (\u03bc \u2192 \u03c7)",
        ha="left", va="top",
        fontsize=6.25, color=MUTED, style="italic",
    )
    ax_a.set_title(r"$\mathbf{a}$  Baseline reversal across 18 disasters", loc="left", pad=30, fontsize=8.8, color=TITLE_INK)

    leg_a = [
        Line2D([], [], marker="o", ms=4.8, mfc="white", mec=MEAN_LAV, mew=1.15, ls="none", label="Usual mean \u03bc"),
        Line2D([], [], marker="D", ms=4.8, mfc=BLUE_MAIN, mec="white", mew=0.5, ls="none", label="Eq. 1 \u03c7 (> 0)"),
        Line2D([], [], marker="D", ms=4.8, mfc=ROSE_MAIN, mec="white", mew=0.5, ls="none", label="Eq. 1 \u03c7 (< 0)"),
    ]
    ax_a.legend(
        handles=leg_a,
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.02),
        ncol=3,
        frameon=False,
        fontsize=6.35,
        handlelength=1.0,
        handletextpad=0.30,
        columnspacing=0.65,
    )

    # ------------------------------------------------------------------
    # Panel b: Equal-disaster 3-tier severity alignment curve
    # ------------------------------------------------------------------
    style_clean(ax_b)
    scopes = ("county_weak", "county_middle", "county_strong")
    x = np.array([0.0, 1.0, 2.0])
    chi_s = np.array([ev_sub.loc[("chi", s), "slope"] for s in scopes])
    chi_lo = np.array([ev_sub.loc[("chi", s), "slope_lo"] for s in scopes])
    chi_hi = np.array([ev_sub.loc[("chi", s), "slope_hi"] for s in scopes])
    mu_s = np.array([ev_sub.loc[("mu", s), "slope"] for s in scopes])
    mu_lo = np.array([ev_sub.loc[("mu", s), "slope_lo"] for s in scopes])
    mu_hi = np.array([ev_sub.loc[("mu", s), "slope_hi"] for s in scopes])
    diff_chi = ev_sub.loc[("chi", "strong_minus_weak")]
    all_chi = ev_sub.loc[("chi", "all")]

    ax_b.axhline(0.0, color=MUTED, lw=0.78, ls=(0, (2.4, 2.2)), zorder=1)
    ax_b.axhline(1.0, color=BLUE_SOFT, lw=0.92, ls=":", zorder=1)
    ax_b.text(-0.33, 1.06, "1:1 alignment", fontsize=6.25, color=SLATE_NAVY, ha="left", va="bottom", path_effects=halo, zorder=6)

    ax_b.fill_between(x, chi_lo, chi_hi, color=BLUE_PALE, alpha=0.75, lw=0, zorder=2)
    ax_b.fill_between(x, mu_lo, mu_hi, color=MEAN_SOFT, alpha=0.55, lw=0, zorder=1.5)

    ax_b.plot(x, mu_s, color=MEAN_LAV, lw=1.65, ls="--", marker="o", ms=4.3, mfc="white", mec=MEAN_LAV, mew=1.05, zorder=3)
    ax_b.plot(x, chi_s, color=BLUE_MAIN, lw=2.15, ls="-", marker="o", ms=4.9, mfc=BLUE_MAIN, mec="white", mew=0.65, zorder=4)

    for xi, cv, mv, (cx_off, cy_off, cha, cva), (mx_off, my_off, mha, mva) in [
        (0.0, chi_s[0], mu_s[0], (0.0, 0.12, "center", "bottom"), (0.0, -0.14, "center", "top")),
        (1.0, chi_s[1], mu_s[1], (0.0, 0.12, "center", "bottom"), (0.0, -0.14, "center", "top")),
        (2.0, chi_s[2], mu_s[2], (-0.06, -0.12, "right", "top"), (-0.06, -0.14, "right", "top")),
    ]:
        ax_b.text(xi + cx_off, cv + cy_off, f"{cv:+.2f}", ha=cha, va=cva, fontsize=6.7, fontweight="bold", color=BLUE_MAIN, path_effects=halo, zorder=6)
        ax_b.text(xi + mx_off, mv + my_off, f"\u2212{abs(mv):.2f}", ha=mha, va=mva, fontsize=6.6, fontweight="bold", color="#6A5B8E", path_effects=halo, zorder=6)

    summary_text = (
        f"All 18: slope {all_chi['slope']:.2f}, r = {all_chi['corr']:.3f}\n"
        f"Severe \u2212 mild (\u03c7): +{diff_chi['slope']:.2f} [{diff_chi['slope_lo']:.2f}, {diff_chi['slope_hi']:.2f}]"
    )
    ax_b.text(
        -0.33, 1.88,
        summary_text,
        ha="left", va="top",
        fontsize=6.15, color=DARK, linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFB", edgecolor="#D8E2E6", linewidth=0.60),
        zorder=6,
    )

    ax_b.set_xlim(-0.40, 2.40)
    ax_b.set_ylim(-2.95, 2.02)
    ax_b.set_xticks([0.0, 1.0, 2.0])
    ax_b.set_xticklabels(["Mild\n1.9 pp", "Moderate\n11.4 pp", "Severe\n36.7 pp"], fontsize=6.9)
    ax_b.set_yticks([-2.0, -1.0, 0.0, 1.0])
    ax_b.set_yticklabels(["\u22122.0", "\u22121.0", "0", "1.0"], fontsize=6.9)
    ax_b.set_xlabel("County activity decline tertile", fontsize=7.7, labelpad=5)
    ax_b.set_ylabel("Routine-to-crisis alignment slope", fontsize=7.7, labelpad=3)
    ax_b.set_title(r"$\mathbf{b}$  Alignment as disruptions intensify", loc="left", pad=30, fontsize=8.8, color=TITLE_INK)

    leg_b = [
        Line2D([], [], marker="o", ms=4.3, mfc=BLUE_MAIN, mec="white", ls="-", color=BLUE_MAIN, lw=1.9, label="Routines \u03c7 (95% CI)"),
        Line2D([], [], marker="o", ms=4.0, mfc="white", mec=MEAN_LAV, mew=1.0, ls="--", color=MEAN_LAV, lw=1.55, label="Aggregate \u03bc (95% CI)"),
    ]
    ax_b.legend(
        handles=leg_b,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.02),
        ncol=2,
        frameon=False,
        fontsize=6.35,
        handlelength=1.45,
        handletextpad=0.35,
        columnspacing=0.80,
    )

    # ------------------------------------------------------------------
    # Panel c: Equal-disaster severe-outage 4-quadrant showdown (Individual vs Mean Eq. 1)
    # ------------------------------------------------------------------
    style_clean(ax_c)
    LIM = 0.255
    # Same-sign quadrants (Q1, Q3) soft blue; reversed-sign quadrants (Q2, Q4) soft rose
    ax_c.fill_between([0, LIM], 0, LIM, color=BLUE_PALE, alpha=0.28, lw=0, zorder=0)
    ax_c.fill_between([-LIM, 0], -LIM, 0, color=BLUE_PALE, alpha=0.28, lw=0, zorder=0)
    ax_c.fill_between([-LIM, 0], 0, LIM, color=ROSE_PALE, alpha=0.34, lw=0, zorder=0)
    ax_c.fill_between([0, LIM], -LIM, 0, color=ROSE_PALE, alpha=0.34, lw=0, zorder=0)

    ax_c.axhline(0.0, color="#9AA9B1", lw=0.72, ls="--", zorder=1)
    ax_c.axvline(0.0, color="#9AA9B1", lw=0.72, ls="--", zorder=1)
    ax_c.plot([-LIM, LIM], [-LIM, LIM], color="#9AA9B1", lw=0.75, ls=":", zorder=1)

    ax_c.text(0.014, LIM - 0.014, "Same sign", ha="left", va="top", fontsize=6.05, color=SLATE_NAVY, style="italic", zorder=2)
    ax_c.text(LIM - 0.014, -LIM + 0.014, "Reversed sign", ha="right", va="bottom", fontsize=6.05, color=ROSE_MAIN, style="italic", zorder=2)

    obs_vec, ind_vec, mean_vec = [], [], []
    lbl_offsets = {
        "household_income": (0.0, 0.022, "center", "bottom"),
        "home_work": (0.012, 0.016, "left", "bottom"),
        "age_65": (0.014, -0.010, "left", "top"),
        "density": (-0.016, 0.016, "right", "bottom"),
        "service_trades_production": (0.018, 0.028, "left", "bottom"),
        "no_vehicle": (0.008, -0.024, "left", "top"),
    }

    for key, _, short_lbl in TRAITS:
        xo = float(g_ev.loc[(key, "observed"), "estimate"])
        yi = float(g_ev.loc[(key, "individual"), "estimate"])
        ym = float(g_ev.loc[(key, "mean_odds"), "estimate"])
        obs_vec.append(xo)
        ind_vec.append(yi)
        mean_vec.append(ym)

        # Vertical arrow from Tract mean Eq. 1 -> Individual Eq. 1
        ax_c.annotate(
            "",
            xy=(xo, yi),
            xytext=(xo, ym),
            arrowprops=dict(
                arrowstyle="-|>",
                color=BLUE_MAIN,
                lw=1.20,
                mutation_scale=7.5,
                shrinkA=3.5,
                shrinkB=4.2,
            ),
            zorder=3,
        )
        ax_c.scatter([xo], [ym], s=26, marker="s", facecolor="white", edgecolor=MEAN_LAV, linewidth=1.1, zorder=4)
        ax_c.scatter([xo], [yi], s=36, marker="o", facecolor=BLUE_MAIN, edgecolor="white", linewidth=0.65, zorder=5)

        dx, dy, ha, va = lbl_offsets[key]
        ax_c.text(
            xo + dx,
            yi + dy,
            short_lbl,
            ha=ha,
            va=va,
            fontsize=6.35,
            color=DARK,
            path_effects=halo,
            zorder=6,
        )

    obs_arr = np.array(obs_vec)
    ind_arr = np.array(ind_vec)
    mean_arr = np.array(mean_vec)
    r_ind = float(np.corrcoef(obs_arr, ind_arr)[0, 1])
    r_mean = float(np.corrcoef(obs_arr, mean_arr)[0, 1])
    s_ind = int(np.sum(np.sign(obs_arr) == np.sign(ind_arr)))
    s_mean = int(np.sum(np.sign(obs_arr) == np.sign(mean_arr)))

    # Crisp stats legend above Panel c (with real markers, zero missing Unicode)
    leg_c = [
        Line2D([], [], marker="o", ms=4.8, mfc=BLUE_MAIN, mec="white", mew=0.6, ls="none",
               label=f"Routines Eq. 1 ({s_ind}/6, r = {r_ind:.3f})"),
        Line2D([], [], marker="s", ms=4.4, mfc="white", mec=MEAN_LAV, mew=1.1, ls="none",
               label=f"Aggregate Eq. 1 ({s_mean}/6, r = {r_mean:.3f})"),
    ]
    ax_c.legend(
        handles=leg_c,
        loc="lower left",
        bbox_to_anchor=(-0.03, 1.01),
        ncol=1,
        frameon=False,
        fontsize=6.30,
        handlelength=1.1,
        handletextpad=0.35,
        labelspacing=0.22,
    )

    ticks_c = [-0.2, -0.1, 0.0, 0.1, 0.2]
    tick_lbls = ["\u22120.2", "\u22120.1", "0", "0.1", "0.2"]
    ax_c.set_xlim(-LIM, LIM)
    ax_c.set_ylim(-LIM, LIM)
    ax_c.set_xticks(ticks_c)
    ax_c.set_xticklabels(tick_lbls, fontsize=6.9)
    ax_c.set_yticks(ticks_c)
    ax_c.set_yticklabels(tick_lbls, fontsize=6.9)
    ax_c.set_xlabel("Observed severe-disruption r (equal disaster)", fontsize=7.7, labelpad=5)
    ax_c.set_ylabel("Predicted severe-disruption r (Eq. 1)", fontsize=7.7, labelpad=3)
    ax_c.set_title(r"$\mathbf{c}$  Severe disruptions: routines vs. aggregates", loc="left", pad=30, fontsize=8.8, color=TITLE_INK)

    out_pdf = assets.ext / "ed_5.pdf"
    out_png = assets.ext / "ed_5.png"
    fig.savefig(out_pdf, facecolor="white", metadata={"Creator": "Matplotlib"})
    save(fig, out_png)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    render(Assets(root))
