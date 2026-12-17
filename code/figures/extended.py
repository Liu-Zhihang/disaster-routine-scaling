"""Extended Data figures 2–4. All measurements use the frozen tables prepared locally."""

import json
import shutil

import matplotlib.colors as mc
import matplotlib.patches as patches
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd

from plot_style import (
    fig,
    grid,
    save,
    title,
    err,
    handle,
    zero,
    COUNTIES,
    INK,
    GREY,
    TEAL,
    PURPLE,
    LAV,
    MEM,
    FORCE,
    ORANGE,
    NEUT,
    LAND,
)


def shape(assets):
    from matplotlib import pyplot as plt

    f = plt.figure(figsize=(8.05, 5.05), facecolor="white")
    g = f.add_gridspec(2, 2, left=0.095, right=0.975, top=0.922, bottom=0.105, wspace=0.40, hspace=0.40)
    a, b, c, d = [f.add_subplot(g[i, j]) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))]

    blue_main = "#337BAC"
    blue_soft = "#D5E8F1"
    slate_navy = "#4C6C9A"
    amber_main = "#B08232"
    amber_soft = "#F6E9CC"
    lav_main = "#8F7BB8"
    lav_soft = "#DDD7EA"
    muted_lbl = "#5E6E78"

    # --- Panel a: Upright observed local activity decline on % axis (matching Main Fig. 3a, b) ---
    bins = assets.table("ed2_observed_native_bins")
    for k, col, m, l in [
        (10, blue_main, "o", "91 units · deciles"),
        (5, slate_navy, "s", "22 units · quintiles"),
    ]:
        v = bins[bins.nominal_bins == k].sort_values("representative_r")
        rx = v.representative_r.to_numpy() * 100.0
        dy_up = -v.test_observed.to_numpy() * 100.0
        if k == 10:
            a.fill_between(rx, 0, dy_up, color=blue_soft, alpha=0.40, lw=0, zorder=1)
        a.plot(
            rx,
            dy_up,
            color=col,
            lw=2.0 if k == 10 else 1.45,
            ls="-" if k == 10 else "--",
            marker=m,
            mfc=col if k == 10 else "white",
            mec="white" if k == 10 else col,
            mew=0.75 if k == 10 else 0.95,
            ms=4.6 if k == 10 else 4.0,
            label=l,
            zorder=4 if k == 10 else 3,
        )
        peak_i = int(np.argmax(dy_up))
        a.annotate(
            f"{dy_up[peak_i]:.1f} pp",
            (rx[peak_i], dy_up[peak_i]),
            xytext=(0, 6 if k == 10 else -11),
            textcoords="offset points",
            ha="center",
            va="bottom" if k == 10 else "top",
            fontsize=6.25,
            fontweight="bold" if k == 10 else "normal",
            color=col,
        )
    a.set(
        xlim=(12, 102),
        ylim=(0, 21.2),
        xticks=[20, 40, 60, 80, 100],
        xticklabels=["20%", "40%", "60%", "80%", "100%"],
        yticks=[0, 5, 10, 15, 20],
        xlabel="Usual local activity rate",
        ylabel="Observed local activity decline (pp)",
    )
    a.legend(loc="upper left", frameon=False, fontsize=6.6, handlelength=1.6, handletextpad=0.45)
    a.grid(False, which="both")
    title(a, "a", "Responses across original strata")

    # --- Panel b: Diverging shaded bars from 0 + 95% CI whiskers ---
    sh = assets.table("ed2_shape_error").set_index(["weighting", "statistic"])
    options = [
        ("county", "odds_minus_level", "County · uniform shift"),
        ("county", "odds_minus_proportion", "County · proportional"),
        ("event", "odds_minus_level", "Disaster · uniform shift"),
        ("event", "odds_minus_proportion", "Disaster · proportional"),
    ]
    b.axvspan(-2.05, 0.0, color="#EAF2F7", alpha=0.52, lw=0, zorder=0)
    b.text(-1.95, 3.55, "\u2190 Favours common odds", ha="left", va="top", fontsize=5.85, color=blue_main)
    b.text(1.22, 3.55, "Comparator \u2192", ha="right", va="top", fontsize=5.85, color=muted_lbl)
    for y, (w, m, n) in zip(range(3, -1, -1), options):
        v = sh.loc[w, m]
        is_lvl = m == "odds_minus_level"
        col = amber_main if is_lvl else lav_main
        fill_c = (amber_soft if is_lvl else lav_soft) if w == "county" else "white"
        b.barh(y, v.estimate_pp, height=0.46, color=fill_c, edgecolor=col, linewidth=0.95, zorder=2)
        b.plot([v.low_pp, v.high_pp], [y, y], color=col, lw=1.30, zorder=4)
        b.plot(
            v.estimate_pp,
            y,
            marker="o" if w == "county" else "s",
            ms=4.0,
            mfc=col if w == "county" else "white",
            mec=col,
            mew=0.95,
            zorder=5,
        )
        lbl_x = v.high_pp + 0.07 if v.estimate_pp >= 0 else v.low_pp - 0.07
        ha_lbl = "left" if v.estimate_pp >= 0 else "right"
        b.text(
            lbl_x,
            y,
            f"{v.estimate_pp:+.2f}".replace("-", "\u2212"),
            ha=ha_lbl,
            va="center",
            fontsize=6.05,
            color=col,
            fontweight="bold" if (w == "county" and not is_lvl) else "normal",
        )
    b.set(
        xlim=(-2.05, 1.30),
        xticks=[-1.5, -1.0, -0.5, 0, 0.5, 1.0],
        ylim=(-0.62, 3.72),
        yticks=range(3, -1, -1),
        yticklabels=[v[2] for v in options],
        xlabel="Common odds minus comparator RMSE (pp)",
    )
    b.tick_params(axis="y", length=0, labelsize=6.65)
    zero(b, True)
    b.grid(False, which="both")
    title(b, "b", "Shape error after within-county centring")

    # --- Panels c & d: Continuous curves + shaded simultaneous 95% CI ribbons ---
    bw = assets.table("ed2_bandwidth")
    for ax, key, letter, nm, col, soft_c in [
        (c, "tendency_bins", "c", "Activity group prediction", blue_main, blue_soft),
        (d, "residential_tracts", "d", "Census tract prediction", lav_main, lav_soft),
    ]:
        v = bw[(bw.endpoint == key) & bw.bandwidth.ne("county")].copy()
        v["km"] = v.bandwidth.astype(float)
        v = v.sort_values("km")
        xs = np.arange(len(v))
        y = 100 * v.delta_rmse.to_numpy()
        lo = 100 * v.simultaneous_low.to_numpy()
        hi = 100 * v.simultaneous_high.to_numpy()
        ax.axhspan(-0.55, 0.0, color="#F3F7FA", alpha=0.80, lw=0, zorder=0)
        ax.fill_between(xs, lo, hi, color=soft_c, alpha=0.68, lw=0, zorder=1)
        ax.plot(xs, y, color=col, lw=2.0, marker="o", ms=4.8, mfc=col, mec="white", mew=0.8, zorder=4)
        ax.text(
            4.18,
            -0.06,
            "Single county (0)",
            ha="right",
            va="top",
            fontsize=5.8,
            color=muted_lbl,
        )
        ax.text(
            0.03,
            0.94,
            "95% simultaneous CI",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=5.95,
            color=col,
        )
        ax.set(
            xlim=(-0.32, 4.32),
            xticks=xs,
            xticklabels=[f"{int(km)} km" for km in v.km],
            xlabel="Spatial smoothing bandwidth",
            ylabel="Kernel minus single-county RMSE (pp)",
            ylim=(-0.55, 2.65),
            yticks=[0, 0.5, 1.0, 1.5, 2.0, 2.5],
        )
        zero(ax)
        ax.grid(False, which="both")
        title(ax, letter, nm)
    for ax in (a, b, c, d):
        ax.tick_params(axis="x", labelsize=6.7)
        if ax is not b:
            ax.tick_params(axis="y", labelsize=6.7)
    out_pdf = assets.ext / "ed_6.pdf"
    out_ed6 = assets.ext / "ed_6.png"
    f.savefig(out_pdf, facecolor="white")
    save(f, out_ed6)
    print(f"Saved {out_ed6} and {out_pdf}")


def daily_curves(ax, df, show_memory=False, mark_peak=False):
    group = df.groupby("day_from_physical")
    days = np.arange(int(df.day_from_physical.min()), int(df.day_from_physical.max()) + 1)
    obs = group.observed_target_pp.agg(["mean", "min", "max"]).reindex(days)
    pred = group.predicted_target_pp.mean().reindex(days)
    mask = obs["mean"].isna().to_numpy()
    if mask.any():
        idx = np.flatnonzero(mask)
        parts = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        for chunk in parts:
            ax.axvspan(
                days[chunk[0]] - 0.5,
                days[chunk[-1]] + 0.5,
                facecolor="#e6ebeb",
                alpha=0.82,
                zorder=-3,
            )
    restore = float(df.off_elapsed.unique().item())
    ax.axvline(restore, color=NEUT, lw=0.85)
    if mark_peak:
        ax.axvspan(0, restore, color=LAND, alpha=0.45, zorder=-4)
    zero(ax)
    ax.fill_between(days, obs["min"], obs["max"], color=LAV, alpha=0.28, lw=0)
    ax.plot(days, obs["mean"], color=PURPLE, lw=1.45)
    ax.plot(days, pred, color=FORCE, ls=(0, (4, 2)), lw=1.2)
    if show_memory:
        ax.plot(days, group.memory_only_pp.mean().reindex(days), color=MEM, ls=":", lw=1.3)
    if mark_peak:
        peaks = df[df.local_day.eq(df.peak_date)]
        for v in peaks.itertuples():
            if np.isfinite(v.observed_target_pp):
                ax.plot(
                    v.day_from_physical,
                    v.observed_target_pp,
                    ms=3,
                    marker="o",
                    mew=0.6,
                    color=PURPLE,
                    mfc=PURPLE if v.training_half == 0 else "white",
                )
    ax.spines[["top", "right"]].set_visible(False)


def returns(assets):
    df = assets.table("ed34_trajectories")
    cc = assets.table("ed3_county_fit_errors").sort_values("outage_days")
    share = assets.table("ed3_county_memory_fraction").set_index("county").loc[cc.county]
    scores = assets.table("ed3_pooled_errors").set_index("model")
    f = fig(7.5, 6.75)
    g = f.add_gridspec(3, 2, height_ratios=[1, 1.02, 1.28])
    a, b, c, d, e, h = [f.add_subplot(g[i, j]) for i in range(3) for j in range(2)]
    for ax, co, k, name in [
        (a, "22019", "a", "Calcasieu · Laura"),
        (b, "22051", "b", "Jefferson (LA) · Ida"),
    ]:
        daily_curves(ax, df[df.county.eq(co)], True)
        ax.set(
            xlim=(-3, 41),
            xticks=[0, 14, 28, 40],
            ylim=(-13, 89),
            yticks=[0, 40, 80],
            xlabel="Days from landfall",
            ylabel="Outside excess (pp)" if k == "a" else None,
        )
        title(ax, k, name)
    a.legend(
        handles=[
            handle(PURPLE, marker="", line="-", label="Observed"),
            handle(FORCE, marker="", line="--", label="FFR"),
            handle(MEM, marker="", line=":", label="Memory alone"),
        ],
        loc="upper right",
        frameon=False,
        fontsize=6.2,
        handlelength=1.4,
    )
    for (ev, co, half), v in df.groupby(["event", "county", "training_half"]):
        v = v.sort_values("days_from_peak").query("days_from_peak>=0").copy()
        valid = v.observed_target_pp.notna() & v.predicted_target_pp.notna()
        y = v.normalized_target.where(valid)
        fit = v.normalized_prediction.where(valid)
        for ax, t in [(c, v.days_from_peak), (d, v.scaled_elapsed)]:
            ax.plot(t, y, color=LAV, alpha=0.82, lw=0.65)
            ax.plot(t, fit, color=FORCE, ls="--", alpha=0.65, lw=0.65)
    for ax in [c, d]:
        ax.set(ylim=(-0.2, 1.17), yticks=[0, 0.5, 1])
        grid(ax)
    c.set(
        xlim=(0, 56),
        xticks=[0, 14, 28, 42, 56],
        xlabel="Days from training peak",
        ylabel="Excess / training peak",
    )
    c.text(
        0.98,
        0.92,
        f"Held-out $r$ = {scores.loc['ffr','normalized_pearson']:.3f}\nRMSE = {scores.loc['ffr','normalized_rmse']:.3f}",
        transform=c.transAxes,
        fontsize=7,
        ha="right",
        va="top",
        color=INK,
    )
    d.set_xscale("function", functions=(lambda x: np.log1p(np.maximum(x, -0.99)), np.expm1))
    d.set(
        xlim=(0, 36),
        xticks=[0, 1, 2, 5, 10, 20],
        xticklabels=["0", "1", "2", "5", "10", "20"],
        xlabel="Time / training $\\tau$",
    )
    title(c, "c", "Time from peak")
    title(d, "d", "Time scaled by the fitted forcing")
    yy = np.arange(len(cc) - 1, -1, -1)
    labels = [COUNTIES[i] for i in cc.county]
    e.barh(yy, share.memory_share_positive * 100, color="#9ab1d1", height=0.56)
    e.axvline(share.memory_share_positive.mean() * 100, color=MEM, ls=":", lw=1.0)
    e.set(
        yticks=yy,
        yticklabels=labels,
        ylim=(-0.6, 8.65),
        xlim=(0, 23),
        xticks=[0, 10, 20],
        xlabel="Positive-area memory share (%)",
    )
    e.tick_params(axis="y", length=0, labelsize=6.8)
    title(e, "e", "Post-peak memory share")
    for y, row in zip(yy, cc.itertuples()):
        h.plot(
            [row.ffr_rmse_pp, row.memory_only_rmse_pp], [y, y], color="#c2cacd", lw=1.1, zorder=1
        )
        h.plot(row.ffr_rmse_pp, y, color=FORCE, marker="o", ms=3.6)
        h.plot(row.memory_only_rmse_pp, y, color=MEM, marker="D", ms=3.6)
    h.set(
        yticks=yy,
        yticklabels=labels,
        ylim=(-0.6, 9.5),
        xlim=(0, 36),
        xticks=[0, 10, 20, 30],
        xlabel="Held-out RMSE (pp)",
    )
    h.tick_params(axis="y", length=0, labelsize=6.8)
    grid(h, "x")
    h.legend(
        handles=[handle(FORCE, "o", label="FFR"), handle(MEM, "D", label="Memory alone")],
        loc="upper left",
        ncol=2,
        frameon=False,
        fontsize=6.5,
        handlelength=0.65,
    )
    title(h, "f", "Post-peak prediction error")
    save(f, assets.ext / "extended_data_fig_3_en.png")


def polygons(geom):
    if geom["type"] == "Polygon":
        return [geom["coordinates"]]
    if geom["type"] == "MultiPolygon":
        return geom["coordinates"]
    raise ValueError(geom["type"])


def draw_shape(ax, geom, fill, edge, lw, z):
    for polygon in polygons(geom):
        paths = []
        for i, ring in enumerate(polygon):
            xy = np.array(ring, float)
            signed = np.sum(xy[:-1, 0] * xy[1:, 1] - xy[1:, 0] * xy[:-1, 1])
            if (i == 0 and signed < 0) or (i > 0 and signed > 0):
                xy = xy[::-1]
            codes = np.full(len(xy), MplPath.LINETO, dtype=np.uint8)
            codes[0] = MplPath.MOVETO
            codes[-1] = MplPath.CLOSEPOLY
            paths.append(MplPath(xy, codes))
        ax.add_patch(
            patches.PathPatch(
                MplPath.make_compound_path(*paths), facecolor=fill, edgecolor=edge, lw=lw, zorder=z
            )
        )


def county_map(ax, meta):
    xmin, ymin, xmax, ymax = meta["extent_m"]
    dx = xmax - xmin
    dy = ymax - ymin
    ax.set_facecolor("#fbfcfc")
    for state in meta["background"]:
        draw_shape(ax, state["geometry"], "#f0f3f2", "white", 0.45, 0)
    color = mc.LinearSegmentedColormap.from_list("outage", ["#c7d3d7", INK])
    for row in meta["counties"]:
        fill = color(row["outage_days"] / 30) if row["analysis_county"] else "#e1e8e7"
        draw_shape(ax, row["geometry"], fill, "#6b7b81", 0.5, 2)
    coords = np.array([v["xy"] for v in meta["track"]])
    ax.plot(coords[:, 0], coords[:, 1], color=INK, lw=1.05, zorder=3)
    for pt in meta["landfalls"]:
        ax.plot(*pt["xy"], marker="x", color=INK, mew=1.0, ms=5, zorder=4)
    for row in meta["counties"]:
        if not row["analysis_county"]:
            continue
        ax.annotate(
            str(row["number"]),
            row["label_xy"],
            ha="center",
            va="center",
            fontsize=6.2,
            color=INK,
            weight="bold",
            bbox=dict(boxstyle="circle,pad=.09", edgecolor="none", facecolor="white", alpha=0.88),
            zorder=6,
        )
    for state in meta["state_labels"]:
        ax.text(*state["xy"], state["text"], ha="center", color="#738387", fontsize=6)
    arrow = meta["north_arrow"]
    ax.annotate(
        "", xy=arrow[1], xytext=arrow[0], arrowprops=dict(arrowstyle="-|>", lw=0.65, color=INK)
    )
    ax.text(arrow[1][0], arrow[1][1] + 0.025 * dy, "N", ha="center", fontsize=6)
    x = xmin + 0.055 * dx
    y = ymin + 0.09 * dy
    ax.plot([x, x + 100000], [y, y], color=INK, lw=1.1)
    ax.text(x + 50000, y + 0.033 * dy, "100 km", ha="center", fontsize=6)
    ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal", xticks=[], yticks=[])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return color


def geography(assets):
    geo = json.loads((assets.input / "ed4_map_context.json").read_text())
    df = assets.table("ed34_trajectories")
    stop = assets.table("ed4_calcasieu_followup").iloc[0]
    cutoff = (pd.Timestamp(stop.followup_stop_exclusive) - pd.Timestamp(stop.physical_anchor)).days
    f = fig(7.5, 7.05)
    out = f.add_gridspec(3, 1, height_ratios=[1.15, 0.32, 2.55], hspace=0.06)
    top = out[0].subgridspec(1, 2)
    m1, m2 = [f.add_subplot(top[i]) for i in range(2)]
    for ax, ev in [(m1, "Laura_2020"), (m2, "Ida_2021")]:
        color = county_map(ax, geo["events"][ev])
    title(m1, "a", "Hurricane Laura")
    m2.set_title("Hurricane Ida", loc="left", pad=7)
    keys = out[1].subgridspec(2, 1, hspace=0)
    lg = f.add_subplot(keys[0])
    lg.axis("off")
    lg.legend(
        handles=[
            patches.Patch(facecolor="#e1e8e7", edgecolor="#6b7b81", label="Registered area"),
            patches.Patch(facecolor=color(0.0), label="Outage · 0 d"),
            patches.Patch(facecolor=color(0.5), label="15 d"),
            patches.Patch(facecolor=color(1.0), label="30 d"),
            handle(INK, marker="", line="-", label="Best track"),
            handle(INK, "x", label="Landfall"),
        ],
        loc="center",
        frameon=False,
        ncol=6,
        fontsize=7,
        handlelength=1.35,
    )
    legs = f.add_subplot(keys[1])
    legs.axis("off")
    legs.legend(
        handles=[
            handle(PURPLE, marker="", line="-", label="Observed outside activity"),
            handle(FORCE, marker="", line="--", label="FFR prediction"),
            handle(NEUT, marker="|", label="Restoration"),
            patches.Patch(facecolor="#e6ebeb", label="Missing observations"),
        ],
        loc="center",
        frameon=False,
        ncol=4,
        fontsize=7,
        handlelength=1.35,
    )
    bottom = out[2].subgridspec(3, 3, hspace=0.18)
    order = ["22019", "48245", "48361", "22051", "22057", "22071", "22089", "22103", "22109"]
    for j, co in enumerate(order):
        row, jj = divmod(j, 3)
        ax = f.add_subplot(bottom[row, jj])
        daily_curves(ax, df[df.county == co], mark_peak=True)
        if co == "22019":
            ax.axvspan(
                cutoff - 0.5,
                58,
                facecolor="#eff1f1",
                edgecolor="#b3c0c5",
                hatch="///",
                lw=0,
                zorder=-2,
            )
            ax.text(47.7, 64, "Delta", color=GREY, ha="center", fontsize=6.5)
        name = f"{j+1}  {COUNTIES[co]}"
        if j in [0, 3]:
            title(ax, "b" if j == 0 else "c", name)
        else:
            ax.set_title(name, loc="left", pad=7, fontsize=8.6)
        ax.set(xlim=(-3, 57), ylim=(-13, 87), xticks=[0, 28, 56], yticks=[0, 40, 80])
        ax.tick_params(labelbottom=(row == 2), labelleft=(jj == 0))
        if jj == 0:
            ax.set_ylabel("Outside excess (pp)", fontsize=7.3)
        if row == 2:
            ax.set_xlabel("Days from landfall", fontsize=7.5)
    save(f, assets.ext / "extended_data_fig_4_en.png")
