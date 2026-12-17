"""Figure 1. Conceptual illustration: everyday routines, inverted-U scaling and neighbourhood divides."""
from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

from plot_style import Assets, style

DATA_DIR = "source_tables/framework_fig1_20261206"
CITY_ASSET = "fig1c_cityscape_strip.png"
FIGURE = "fig_1"
DPI = 400

# Unified FFR Nature Sustainability / NHB palette
INK = "#22313B"
MUTED = "#596974"
RULE = "#D6DFE5"
PILL_BG = "#F3F6F8"
PILL_EC = "#CDD7DE"
HERO_BLUE = "#337BAC"
BLUE_MID = "#5D9BC4"
BLUE_BG = "#EFF6FB"
BLUE_FILL = "#A6CBE3"
SAGE = "#5A9377"
SAGE_FILL = "#B8D8C8"
VIOLET = "#76639E"
VIOLET_SOFT = "#EFEAF6"
ROSE = "#C4546B"
ROSE_MID = "#D57488"
ROSE_FILL = "#F1BCC7"
SAND_TXT = "#8D6628"
SAND_FIG = "#B88A44"
SAND_ROOF = "#E3C390"
SAND_BG = "#FBF5E9"


def extract_transparent(im_rgb: np.ndarray, bg_thresh: int = 244, pad: int = 3) -> np.ndarray:
    """Flood-fill exterior white sky to alpha=0 while preserving interior whites."""
    h, w, _ = im_rgb.shape
    is_white = (im_rgb[:, :, 0] >= bg_thresh) & (im_rgb[:, :, 1] >= bg_thresh) & (im_rgb[:, :, 2] >= bg_thresh)
    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        if is_white[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if is_white[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if is_white[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if is_white[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_white[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))
    fg = ~visited
    ys, xs = np.where(fg)
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad)

    rgba = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
    rgba[:, :, :3] = im_rgb[y0:y1, x0:x1]
    sub_bg = visited[y0:y1, x0:x1]
    near_bg = binary_dilation(sub_bg, iterations=1) & (~sub_bg)
    alpha = np.where(sub_bg, 0, 255).astype(np.uint8)
    lum = im_rgb[y0:y1, x0:x1].mean(axis=2)
    fringe = near_bg & (lum > 224)
    alpha[fringe] = np.clip((255 - lum[fringe]) * 6, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = alpha
    return rgba


def decline_eq1(r: np.ndarray | float, dc: float) -> np.ndarray | float:
    q = (r * np.exp(-dc)) / (1.0 - r + r * np.exp(-dc))
    return (r - q) * 100.0


def draw_capsule(ax, p1, p2, radius_in: float, color: str, zorder: float = 5) -> None:
    lw_pt = 2.0 * radius_in * 72.0
    ax.plot(
        [p1[0], p2[0]],
        [p1[1], p2[1]],
        color=color,
        lw=lw_pt,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=zorder,
    )


def draw_aiga_person(ax, cx: float, y0: float, h_in: float, color: str, walking: bool = False, zorder: float = 5) -> None:
    """Classic AIGA / Nature solid flat-fill articulated human pictogram (in true inches)."""
    r_head = 0.092 * h_in
    head_cy = y0 + h_in - r_head
    ax.add_patch(Circle((cx, head_cy), r_head, fc=color, ec="none", zorder=zorder + 1))

    y_sh = head_cy - r_head - 0.055 * h_in
    y_hip = y0 + 0.43 * h_in
    r_arm = 0.036 * h_in
    r_leg = 0.044 * h_in

    if not walking:
        tw = 0.162 * h_in
        ax.add_patch(
            FancyBboxPatch(
                (cx - tw / 2, y_hip),
                tw,
                (y_sh + 0.015 * h_in) - y_hip,
                boxstyle=f"round,pad=0.0,rounding_size={0.045 * h_in}",
                fc=color,
                ec="none",
                zorder=zorder,
            )
        )
        draw_capsule(
            ax,
            (cx - 0.132 * h_in, y_sh - 0.01 * h_in),
            (cx + 0.132 * h_in, y_sh - 0.01 * h_in),
            r_arm * 1.15,
            color,
            zorder=zorder,
        )
        for sgn in (-1.0, 1.0):
            ax_sh = cx + sgn * 0.142 * h_in
            ax_hd = cx + sgn * 0.150 * h_in
            draw_capsule(ax, (ax_sh, y_sh - 0.018 * h_in), (ax_hd, y0 + 0.44 * h_in), r_arm, color, zorder=zorder)
        for sgn in (-1.0, 1.0):
            lx = cx + sgn * 0.055 * h_in
            draw_capsule(ax, (lx, y_hip + 0.02 * h_in), (lx, y0 + r_leg), r_leg, color, zorder=zorder)
    else:
        # Calm, natural commuting stride (arm swing refined ~15% narrower than brisk jog)
        tw = 0.144 * h_in
        lean = 0.020 * h_in
        torso = Polygon(
            [
                (cx - tw * 0.48 + lean, y_sh + 0.015 * h_in),
                (cx + tw * 0.52 + lean, y_sh + 0.015 * h_in),
                (cx + tw * 0.46, y_hip - 0.01 * h_in),
                (cx - tw * 0.46, y_hip - 0.01 * h_in),
            ],
            closed=True,
            fc=color,
            ec="none",
            zorder=zorder,
        )
        ax.add_patch(torso)
        draw_capsule(
            ax,
            (cx - 0.048 * h_in + lean, y_sh),
            (cx + 0.065 * h_in + lean, y_sh),
            r_arm * 1.22,
            color,
            zorder=zorder,
        )
        draw_capsule(
            ax,
            (cx - 0.03 * h_in + lean, y_sh - 0.01 * h_in),
            (cx - 0.140 * h_in, y0 + 0.465 * h_in),
            r_arm,
            color,
            zorder=zorder,
        )
        draw_capsule(
            ax,
            (cx + 0.055 * h_in + lean, y_sh - 0.01 * h_in),
            (cx + 0.165 * h_in, y0 + 0.490 * h_in),
            r_arm,
            color,
            zorder=zorder,
        )
        draw_capsule(
            ax,
            (cx - 0.018 * h_in, y_hip + 0.01 * h_in),
            (cx - 0.120 * h_in, y0 + r_leg),
            r_leg,
            color,
            zorder=zorder,
        )
        draw_capsule(
            ax,
            (cx + 0.028 * h_in, y_hip + 0.01 * h_in),
            (cx + 0.130 * h_in, y0 + r_leg),
            r_leg,
            color,
            zorder=zorder,
        )


def draw_house_outline(ax, x0, x1, y0, y_wall, y_peak, fill_bg, roof_col, ec=INK, lw=0.72, zorder=2):
    cx = 0.5 * (x0 + x1)
    ov = 0.060 * (x1 - x0)
    body = Polygon(
        [(x0, y0), (x1, y0), (x1, y_wall), (cx, y_peak), (x0, y_wall)],
        closed=True,
        fc=fill_bg,
        ec="none",
        zorder=zorder,
    )
    ax.add_patch(body)
    t = 0.028
    roof_poly = Polygon(
        [
            (x0 - ov, y_wall - 0.015),
            (cx, y_peak),
            (x1 + ov, y_wall - 0.015),
            (x1 + ov, y_wall + t - 0.015),
            (cx, y_peak + t),
            (x0 - ov, y_wall + t - 0.015),
        ],
        closed=True,
        fc=roof_col,
        ec=ec,
        lw=lw * 0.90,
        joinstyle="round",
        zorder=zorder + 1.5,
    )
    ax.add_patch(roof_poly)
    door_h = (y_wall - y0) * 0.68
    ax.plot([x0, x0], [y0, y_wall], color=ec, lw=lw, solid_capstyle="round", zorder=zorder + 1)
    ax.plot([x1, x1], [y0 + door_h, y_wall], color=ec, lw=lw, solid_capstyle="round", zorder=zorder + 1)


def draw_bus_stop_icon(ax, cx, y0, h_in, accent_col, ec=INK, lw=0.68, zorder=5):
    post_h = h_in * 0.96
    ax.plot([cx, cx], [y0, y0 + post_h], color=ec, lw=lw * 1.05, zorder=zorder)
    ax.plot([cx - 0.08 * h_in, cx + 0.08 * h_in], [y0, y0], color=ec, lw=lw * 1.1, zorder=zorder)
    sw, sh = 0.34 * h_in, 0.34 * h_in
    sy = y0 + post_h - sh * 0.92
    ax.add_patch(
        FancyBboxPatch(
            (cx - sw / 2, sy),
            sw,
            sh,
            boxstyle="round,pad=0.008,rounding_size=0.035",
            fc="white",
            ec=ec,
            lw=lw,
            zorder=zorder + 1,
        )
    )
    bw, bh = sw * 0.62, sh * 0.56
    bx, by = cx - bw / 2, sy + sh * 0.24
    ax.add_patch(
        FancyBboxPatch(
            (bx, by),
            bw,
            bh,
            boxstyle="round,pad=0.0,rounding_size=0.020",
            fc=accent_col,
            ec=ec,
            lw=lw * 0.72,
            zorder=zorder + 2,
        )
    )
    ax.add_patch(
        Rectangle((bx + bw * 0.14, by + bh * 0.44), bw * 0.72, bh * 0.38, fc="white", ec="none", zorder=zorder + 3)
    )
    for dx in (0.24, 0.76):
        ax.add_patch(Circle((bx + bw * dx, by + bh * 0.22), bw * 0.08, fc="white", ec="none", zorder=zorder + 3))


def stage_pill(fig, x, y, text, fg=MUTED, bg=PILL_BG, ec=PILL_EC):
    fig.text(
        x,
        y,
        text,
        ha="right",
        va="top",
        fontsize=6.15,
        weight="bold",
        color=fg,
        bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.32", fc=bg, ec=ec, lw=0.60),
    )


def render(assets: Assets, preview_dst: Path | None = None) -> None:
    city_path = assets.root / DATA_DIR / CITY_ASSET
    city_rgba = extract_transparent(np.array(Image.open(city_path).convert("RGB")), pad=3)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "axes.edgecolor": INK,
            "text.color": INK,
            "mathtext.fontset": "stixsans",
        }
    )

    fig = plt.figure(figsize=(7.85, 6.55), dpi=DPI, facecolor="white")
    fw, fh = fig.get_size_inches()
    halo = [patheffects.withStroke(linewidth=2.4, foreground="white")]

    # =========================================================================
    # PANEL A (Top-Left): In ordinary times — AIGA articulated pictograms
    # =========================================================================
    fig.text(0.020, 0.972, "a", fontsize=11.0, weight="bold", color=INK, va="top")
    fig.text(
        0.044,
        0.971,
        "Same daily aggregate, contrasting everyday routines",
        fontsize=8.85,
        weight="bold",
        color=INK,
        va="top",
    )
    # Aligned identically with Panel b's stage pill on row 2 (y = 0.941)!
    stage_pill(fig, 0.470, 0.941, "In ordinary times")

    ax_a_rect = [0.024, 0.494, 0.446, 0.422]
    ax_a = fig.add_axes(ax_a_rect, facecolor="white")
    aw_in = ax_a_rect[2] * fw
    ah_in = ax_a_rect[3] * fh
    ax_a.set_xlim(0.0, aw_in)
    ax_a.set_ylim(0.0, ah_in)
    ax_a.set_aspect("equal")
    ax_a.set_axis_off()

    hx0, hx1 = 0.08, 1.28
    div_x = 1.40
    out_x0, out_x1 = 1.54, 3.42
    ax_a.text(0.5 * (hx0 + hx1), ah_in - 0.09, "At home (2)", ha="center", va="top", fontsize=6.9, weight="bold", color=MUTED)
    ax_a.text(0.5 * (out_x0 + out_x1), ah_in - 0.09, "Out locally (3)", ha="center", va="top", fontsize=6.9, weight="bold", color=INK)

    person_h = 0.44

    # Top row: Flexible community
    y_top = 1.60
    draw_house_outline(ax_a, hx0, hx1, y_top, y_wall=y_top + 0.56, y_peak=y_top + 0.78, fill_bg=BLUE_BG, roof_col=BLUE_MID, lw=0.72)
    ax_a.plot([hx0 - 0.04, out_x1], [y_top, y_top], color=INK, lw=0.75, zorder=3.5)

    for px in (0.45, 0.89):
        draw_aiga_person(ax_a, px, y_top + 0.012, person_h, color=BLUE_MID, walking=False, zorder=5)
    for px in (1.92, 2.46, 3.00):
        draw_aiga_person(ax_a, px, y_top + 0.012, person_h, color=HERO_BLUE, walking=True, zorder=5)

    ax_a.add_patch(
        FancyArrowPatch(
            (1.14, y_top + 0.41),
            (1.66, y_top + 0.41),
            connectionstyle="arc3,rad=-0.34",
            arrowstyle="-|>",
            mutation_scale=7.0,
            color=HERO_BLUE,
            lw=0.95,
            ls="-",
            zorder=7,
        )
    )
    ax_a.add_patch(
        FancyArrowPatch(
            (1.66, y_top + 0.21),
            (1.14, y_top + 0.21),
            connectionstyle="arc3,rad=-0.34",
            arrowstyle="-|>",
            mutation_scale=7.0,
            color=HERO_BLUE,
            lw=0.95,
            ls="--",
            zorder=7,
        )
    )
    ax_a.text(1.48, y_top + 0.58, "Alternate across days", ha="left", va="bottom", fontsize=5.95, weight="bold", color=HERO_BLUE, path_effects=halo, zorder=8)

    ax_a.text(0.05, y_top - 0.08, "Flexible community", ha="left", va="top", fontsize=7.35, weight="bold", color=HERO_BLUE)
    ax_a.text(out_x1, y_top - 0.08, "Daily aggregate: 60%", ha="right", va="top", fontsize=6.6, weight="bold", color=VIOLET)
    ax_a.text(0.05, y_top - 0.23, "Residents alternate staying home and going out", ha="left", va="top", fontsize=6.25, color=MUTED)

    ax_a.plot([0.05, out_x1], [1.18, 1.18], color="#E1E7EC", lw=0.72, zorder=2)

    # Bottom row: Constrained community
    y_bot = 0.36
    ax_a.plot([div_x, div_x], [y_top, ah_in - 0.26], color="#CFD8DF", lw=0.75, ls=":", zorder=1)
    ax_a.plot([div_x, div_x], [y_bot, 1.13], color="#CFD8DF", lw=0.75, ls=":", zorder=1)

    draw_house_outline(ax_a, hx0, hx1, y_bot, y_wall=y_bot + 0.56, y_peak=y_bot + 0.78, fill_bg=SAND_BG, roof_col=SAND_ROOF, lw=0.72)
    ax_a.plot([hx0 - 0.04, out_x1], [y_bot, y_bot], color=INK, lw=0.75, zorder=3.5)

    for px in (0.45, 0.89):
        draw_aiga_person(ax_a, px, y_bot + 0.012, person_h, color=SAND_FIG, walking=False, zorder=5)
    for px in (1.76, 2.22, 2.68):
        draw_aiga_person(ax_a, px, y_bot + 0.012, person_h, color=ROSE, walking=True, zorder=5)
    draw_bus_stop_icon(ax_a, 3.18, y_bot + 0.010, h_in=0.62, accent_col=ROSE_MID, ec=INK, lw=0.68, zorder=4)

    ax_a.text(0.67, y_bot + 0.515, "Rarely leave home", ha="center", va="bottom", fontsize=5.90, weight="bold", color=SAND_TXT, path_effects=halo, zorder=7)
    ax_a.annotate("", xy=(2.98, y_bot + 0.56), xytext=(1.66, y_bot + 0.56), arrowprops=dict(arrowstyle="-|>", color=ROSE, lw=0.95, mutation_scale=7.0), zorder=7)
    ax_a.text(2.30, y_bot + 0.60, "Leave home almost daily", ha="center", va="bottom", fontsize=5.90, weight="bold", color=ROSE, path_effects=halo, zorder=7)

    ax_a.text(0.05, y_bot - 0.08, "Constrained community", ha="left", va="top", fontsize=7.35, weight="bold", color=ROSE)
    ax_a.text(out_x1, y_bot - 0.08, "Same daily aggregate: 60%", ha="right", va="top", fontsize=6.6, weight="bold", color=VIOLET)
    ax_a.text(0.05, y_bot - 0.23, "Fixed homebound residents and daily frontline workers", ha="left", va="top", fontsize=6.25, color=MUTED)

    fig.add_artist(Line2D([0.486, 0.486], [0.492, 0.972], transform=fig.transFigure, color=RULE, lw=0.72))

    # =========================================================================
    # PANEL B (Top-Right): During a crisis — 3-curve scaling family & full balance
    # =========================================================================
    fig.text(0.504, 0.972, "b", fontsize=11.0, weight="bold", color=INK, va="top")
    fig.text(0.528, 0.971, "Individual declines across everyday routines", fontsize=8.85, weight="bold", color=INK, va="top")
    stage_pill(fig, 0.976, 0.941, "During a crisis", fg=HERO_BLUE, bg=BLUE_BG, ec="#BDD7EA")

    TEAL = "#4A8E9B"
    TEAL_FILL = "#AED4DC"

    # Expanded upward to fill the top-right quadrant cleanly (matching Panel a's visual density!)
    ax_b = fig.add_axes([0.550, 0.632, 0.424, 0.296], facecolor="white")
    r = np.linspace(0.0, 1.0, 400)
    dc_1, dc_2, dc_3 = 0.55, 1.18, 1.95
    d_1 = decline_eq1(r, dc_1)
    d_2 = decline_eq1(r, dc_2)
    d_3 = decline_eq1(r, dc_3)

    ylim_b = (-4.5, 56.5)
    y0_frac = (0.0 - ylim_b[0]) / (ylim_b[1] - ylim_b[0])
    # Unobstructed violet band for typical daily aggregates (65–75%)
    ax_b.axvspan(0.65, 0.75, ymin=y0_frac, ymax=0.84, color=VIOLET_SOFT, alpha=0.72, zorder=1)
    ax_b.axvline(0.65, ymin=y0_frac, ymax=0.84, color=VIOLET, lw=0.65, ls="--", alpha=0.58, zorder=1.2)
    ax_b.axvline(0.75, ymin=y0_frac, ymax=0.84, color=VIOLET, lw=0.65, ls="--", alpha=0.58, zorder=1.2)

    # Smooth 3-tier scaling family: Mild -> Moderate -> Severe
    ax_b.fill_between(r, 0, d_3, color=BLUE_FILL, alpha=0.18, lw=0, zorder=2.0)
    ax_b.fill_between(r, 0, d_2, color=TEAL_FILL, alpha=0.20, lw=0, zorder=2.2)
    ax_b.fill_between(r, 0, d_1, color=SAGE_FILL, alpha=0.28, lw=0, zorder=2.4)
    ax_b.plot(r, d_3, color=HERO_BLUE, lw=2.20, zorder=3.6)
    ax_b.plot(r, d_2, color=TEAL, lw=1.85, zorder=3.4)
    ax_b.plot(r, d_1, color=SAGE, lw=1.65, zorder=3.2)

    # Exact Eq. (1) peak-shift locus: d*(r*) = 100*(2*r* - 1) rising cleanly from Mild -> Moderate -> Severe into 65–75%!
    r_pk_1 = float(1.0 / (1.0 + np.exp(-dc_1 / 2.0)))   # 0.568
    d_pk_1 = float(decline_eq1(r_pk_1, dc_1))           # 13.66
    r_pk_3 = float(1.0 / (1.0 + np.exp(-dc_3 / 2.0)))   # 0.726
    d_pk_3 = float(decline_eq1(r_pk_3, dc_3))           # 45.22

    # Crisp dashed arrow along the exact analytical peak locus + single clean label above the severe crest
    ax_b.annotate(
        "",
        xy=(r_pk_3, d_pk_3 - 0.6),
        xytext=(r_pk_1, d_pk_1 + 0.6),
        arrowprops=dict(arrowstyle="-|>", color=HERO_BLUE, lw=1.18, ls="--", mutation_scale=8.0, shrinkA=0, shrinkB=2),
        zorder=5.5,
    )
    ax_b.text(
        r_pk_3 - 0.015,
        d_pk_3 + 3.0,
        "Peak shifts right",
        ha="center",
        va="bottom",
        fontsize=6.55,
        weight="bold",
        color=HERO_BLUE,
        path_effects=halo,
        zorder=7,
    )

    # Embedded upper-left legend conforming naturally to the inverse triangle above the curve!
    leg_b = [
        Patch(facecolor=VIOLET_SOFT, edgecolor=VIOLET, lw=0.68, ls="--", label="Typical daily aggregates (65–75%)"),
        Line2D([], [], color=HERO_BLUE, lw=2.20, label="Severe"),
        Line2D([], [], color=TEAL, lw=1.85, label="Moderate"),
        Line2D([], [], color=SAGE, lw=1.65, label="Mild"),
    ]
    ax_b.legend(
        handles=leg_b,
        loc="upper left",
        bbox_to_anchor=(0.068, 0.985),
        ncol=1,
        frameon=False,
        fontsize=6.25,
        handlelength=1.45,
        handletextpad=0.45,
        labelspacing=0.38,
        borderaxespad=0,
    )

    ax_b.text(0.0, -1.7, "0%", ha="center", va="top", fontsize=5.9, color=MUTED)
    ax_b.text(1.0, -1.7, "100%", ha="center", va="top", fontsize=5.9, color=MUTED)

    ax_b.set_xlim(-0.03, 1.05)
    ax_b.set_ylim(ylim_b)
    ax_b.plot([0.0, 1.015], [0.0, 0.0], color=INK, lw=0.82, zorder=5)
    ax_b.annotate("", xy=(0.0, 55.5), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.82, mutation_scale=7.5), zorder=6)
    ax_b.annotate("", xy=(1.028, 0.0), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.82, mutation_scale=7.5), zorder=6)
    ax_b.text(-0.080, 25.5, "Decline in\nlocal activity", ha="center", va="center", rotation=90, fontsize=7.0, color=INK)

    ax_b.set_axis_off()

    # Enlarged (+25%) AIGA mini-emblems matching Panel a & c visual weight!
    bi_rect = [0.550, 0.484, 0.424, 0.146]
    ax_bi = fig.add_axes(bi_rect, facecolor="white")
    bi_w = bi_rect[2] * fw
    bi_h = bi_rect[3] * fh
    ax_bi.set_xlim(0.0, bi_w)
    ax_bi.set_ylim(0.0, bi_h)
    ax_bi.set_aspect("equal")
    ax_bi.set_axis_off()

    def r_to_in(rv: float) -> float:
        return (rv - (-0.03)) / (1.05 - (-0.03)) * bi_w

    ic_y0 = 0.40
    ic_h = 0.34

    x1 = r_to_in(0.16)
    draw_house_outline(ax_bi, x1 - 0.22, x1 + 0.22, ic_y0, y_wall=ic_y0 + 0.31, y_peak=ic_y0 + 0.43, fill_bg=SAND_BG, roof_col=SAND_ROOF, lw=0.68)
    ax_bi.plot([x1 - 0.25, x1 + 0.25], [ic_y0, ic_y0], color=INK, lw=0.70, zorder=4)
    draw_aiga_person(ax_bi, x1, ic_y0 + 0.010, ic_h * 0.88, color=SAND_FIG, walking=False, zorder=5)
    ax_bi.text(x1, 0.325, "Rarely out", ha="center", va="top", fontsize=6.65, weight="bold", color=SAND_TXT)

    x2 = r_to_in(0.54)
    ax_bi.plot([x2 - 0.44, x2 + 0.44], [ic_y0, ic_y0], color=INK, lw=0.70, zorder=4)
    draw_aiga_person(ax_bi, x2 - 0.24, ic_y0 + 0.010, ic_h, color=BLUE_MID, walking=False, zorder=5)
    draw_aiga_person(ax_bi, x2 + 0.24, ic_y0 + 0.010, ic_h, color=HERO_BLUE, walking=True, zorder=5)
    ax_bi.add_patch(FancyArrowPatch((x2 - 0.11, ic_y0 + 0.28), (x2 + 0.11, ic_y0 + 0.28), connectionstyle="arc3,rad=-0.34", arrowstyle="-|>", mutation_scale=6.2, color=HERO_BLUE, lw=0.90, zorder=7))
    ax_bi.add_patch(FancyArrowPatch((x2 + 0.11, ic_y0 + 0.14), (x2 - 0.11, ic_y0 + 0.14), connectionstyle="arc3,rad=-0.34", arrowstyle="-|>", mutation_scale=6.2, color=HERO_BLUE, lw=0.90, ls="--", zorder=7))
    ax_bi.text(x2, 0.325, "Flexible routines", ha="center", va="top", fontsize=6.65, weight="bold", color=HERO_BLUE)

    x3 = r_to_in(0.89)
    ax_bi.plot([x3 - 0.28, x3 + 0.28], [ic_y0, ic_y0], color=INK, lw=0.70, zorder=4)
    draw_aiga_person(ax_bi, x3 - 0.11, ic_y0 + 0.010, ic_h, color=ROSE, walking=True, zorder=5)
    draw_bus_stop_icon(ax_bi, x3 + 0.15, ic_y0 + 0.010, h_in=0.43, accent_col=ROSE_MID, ec=INK, lw=0.68, zorder=5)
    ax_bi.text(x3, 0.325, "Almost daily", ha="center", va="top", fontsize=6.65, weight="bold", color=ROSE)

    ax_bi.text(r_to_in(0.50), 0.02, "Everyday routine frequency in ordinary times", ha="center", va="bottom", fontsize=6.75, color=MUTED)

    fig.add_artist(Line2D([0.020, 0.980], [0.470, 0.470], transform=fig.transFigure, color=RULE, lw=0.72))

    # =========================================================================
    # PANEL C (Bottom Full Width): Zero-centered divides + balanced lower-right callout!
    # =========================================================================
    fig.text(0.020, 0.453, "c", fontsize=11.0, weight="bold", color=INK, va="top")
    fig.text(0.044, 0.452, "Neighbourhood divides relative to county average", fontsize=9.1, weight="bold", color=INK, va="top")

    leg_c = [
        Line2D([], [], color=HERO_BLUE, lw=2.30, ls="-", label="From everyday routines"),
        Line2D([], [], color=VIOLET, lw=1.75, ls="--", label="From daily aggregates"),
    ]
    fig.legend(
        handles=leg_c,
        loc="upper right",
        bbox_to_anchor=(0.976, 0.456),
        ncol=2,
        frameon=False,
        fontsize=6.85,
        handlelength=1.85,
        handletextpad=0.35,
        columnspacing=1.10,
        borderaxespad=0,
    )

    # Left-aligned cleanly (0.072) with Panel a left margin!
    ax_c = fig.add_axes([0.072, 0.184, 0.900, 0.232], facecolor="white")
    u = np.linspace(0.015, 0.985, 500)
    dc_city = 1.95
    ripple = 0.014 * np.sin(2 * np.pi * 2.4 * u - 0.3) + 0.007 * np.cos(2 * np.pi * 3.8 * u)
    mu_u = np.clip(0.755 - 0.195 * u + ripple, 0.50, 0.85)
    raw_agg = decline_eq1(mu_u, dc_city)

    w_flex = 0.06 + 0.90 * (u ** 1.20)
    r_low, r_high = 0.11, 0.955
    p_hi = np.clip((mu_u - r_low) / (r_high - r_low), 0.0, 1.0)
    d_polarized = p_hi * decline_eq1(r_high, dc_city) + (1.0 - p_hi) * decline_eq1(r_low, dc_city)
    d_concentrated = 0.5 * decline_eq1(mu_u - 0.05, dc_city) + 0.5 * decline_eq1(mu_u + 0.05, dc_city)
    raw_rout = w_flex * d_concentrated + (1.0 - w_flex) * d_polarized

    rel_rout = raw_rout - np.mean(raw_rout)
    rel_agg = raw_agg - np.mean(raw_agg)

    ax_c.plot([0.0, 0.985], [0.0, 0.0], color="#8E9CA6", lw=0.95, ls=":", zorder=2.5)
    ax_c.text(0.992, 0.0, "County\naverage", ha="left", va="center", fontsize=6.40, weight="bold", color=MUTED, linespacing=1.14)

    ax_c.fill_between(u, 0.0, rel_rout, where=(rel_rout <= 0.0), color=ROSE_FILL, alpha=0.42, lw=0, interpolate=True, zorder=2.0)
    ax_c.fill_between(u, 0.0, rel_rout, where=(rel_rout >= 0.0), color=BLUE_FILL, alpha=0.38, lw=0, interpolate=True, zorder=2.0)

    ax_c.plot(u, rel_agg, color=VIOLET, lw=1.85, ls="--", zorder=4.0)
    ax_c.plot(u, rel_rout, color=HERO_BLUE, lw=2.35, ls="-", zorder=4.5)

    # Left rose wedge callout
    ax_c.text(
        0.18,
        rel_rout[80] * 0.44,
        "Smaller decline: limited capacity\nto stay home (not resilience)",
        ha="center",
        va="center",
        fontsize=6.35,
        weight="bold",
        color=ROSE,
        linespacing=1.26,
        path_effects=halo,
        zorder=7,
    )
    # Right blue wedge callout
    ax_c.text(
        0.83,
        rel_rout[425] * 0.45,
        "Larger decline\nCapacity to stay home",
        ha="center",
        va="center",
        fontsize=6.45,
        weight="bold",
        color=HERO_BLUE,
        linespacing=1.26,
        path_effects=halo,
        zorder=7,
    )
    # Lower-right violet callout directly pointing to the reversed dipping tail (fills lower-right pocket!)
    idx_rev = 390  # u ~ 0.77
    ax_c.annotate(
        "",
        xy=(u[idx_rev], rel_agg[idx_rev] - 0.4),
        xytext=(u[idx_rev], rel_agg[idx_rev] - 3.6),
        arrowprops=dict(arrowstyle="-|>", color=VIOLET, lw=0.95, mutation_scale=7.0),
        zorder=6.5,
    )
    ax_c.text(
        u[idx_rev],
        rel_agg[idx_rev] - 4.2,
        "From daily aggregates:\nflat or reversed",
        ha="center",
        va="top",
        fontsize=6.45,
        weight="bold",
        color=VIOLET,
        linespacing=1.24,
        path_effects=halo,
        zorder=7,
    )

    ylim_c = (-13.5, 13.5)
    ax_c.annotate("", xy=(0.0, ylim_c[1] - 0.5), xytext=(0.0, ylim_c[0] + 0.5), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.88, mutation_scale=7.5), zorder=6)
    ax_c.text(-0.015, ylim_c[1] - 1.4, "+", ha="right", va="center", fontsize=7.5, weight="bold", color=HERO_BLUE)
    ax_c.text(-0.015, 0.0, "0", ha="right", va="center", fontsize=6.6, weight="bold", color=MUTED)
    ax_c.text(-0.015, ylim_c[0] + 1.4, "−", ha="right", va="center", fontsize=7.5, weight="bold", color=ROSE)
    ax_c.text(-0.052, 0.0, "Decline vs.\ncounty average", ha="center", va="center", rotation=90, fontsize=7.0, color=INK)

    ax_c.set_xlim(-0.02, 1.062)
    ax_c.set_ylim(ylim_c)
    ax_c.set_axis_off()

    city_rect = [0.072, 0.078, 0.900, 0.108]
    ax_cs = fig.add_axes(city_rect, facecolor="white")
    csw = city_rect[2] * fw
    csh = city_rect[3] * fh
    ax_cs.set_xlim(-0.02, 1.062)
    ax_cs.set_ylim(-0.38, 1.0)
    ax_cs.set_axis_off()

    hc, wc, _ = city_rgba.shape
    strip_w_in = (0.985 - 0.015) / 1.082 * csw
    strip_h_data = min((strip_w_in * (hc / wc)) / csh * 1.38, 0.96)
    ax_cs.imshow(city_rgba, extent=[0.015, 0.985, 0.0, strip_h_data], aspect="auto", zorder=4, interpolation="lanczos")
    ax_cs.plot([0.0, 0.992], [0.0, 0.0], color=INK, lw=0.82, zorder=5)
    ax_cs.annotate("", xy=(1.008, 0.0), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.82, mutation_scale=7.5), zorder=6)

    nb_zones = [
        (0.18, "Constrained communities", "Frontline workers · no vehicle"),
        (0.50, "Mixed", "Diverse everyday routines"),
        (0.83, "Flexible communities", "Flexible jobs · higher incomes"),
    ]
    for nx, ntitle, nsub in nb_zones:
        ax_cs.text(nx, -0.10, ntitle, ha="center", va="top", fontsize=7.25, color=INK, weight="bold")
        ax_cs.text(nx, -0.34, nsub, ha="center", va="top", fontsize=6.20, color=MUTED)

    png = assets.main / f"{FIGURE}.png"
    pdf = assets.main / f"{FIGURE}.pdf"
    fig.savefig(png, dpi=DPI, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    if preview_dst is not None:
        fig.savefig(preview_dst, dpi=DPI, facecolor="white")
    plt.close(fig)

    print(f"Saved {png} and {pdf}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--preview", type=Path, default=None)
    args = parser.parse_args()
    style()
    render(Assets(args.repo.resolve()), preview_dst=args.preview)
