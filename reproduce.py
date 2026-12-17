#!/usr/bin/env python3
"""One-command reproduction pipeline for figures, tables, and statistical models.

Usage:
    python3 reproduce.py                # Verify data, refit models, build tables & all 13 figures
    python3 reproduce.py --verify       # Verify SHA-256 checksums and statistical identities only
    python3 reproduce.py --models       # Refit statistical & socioeconomic gradient models only
    python3 reproduce.py --tables       # Build Supplementary Tables S1-S9 (CSV, Markdown, JSON)
    python3 reproduce.py --figures      # Render all 13 figures (PNG + PDF)
    python3 reproduce.py --figure fig2  # Render a single figure (fig1..fig5, ed1..ed6, supp)
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
PYTHON = sys.executable


def run_step(label: str, cmd: list[str]) -> None:
    t0 = time.perf_counter()
    print(f"\n==> {label}", flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)
    dt = time.perf_counter() - t0
    print(f"    [OK] {label} ({dt:.1f}s)", flush=True)


def run_verify() -> None:
    run_step("Verify SHA-256 checksums & statistical identities", [PYTHON, "code/verify_data.py"])


def run_models() -> None:
    run_step(
        "Refit continuous event-strength trends (1,999 whole-disaster bootstraps)",
        [PYTHON, "code/models/estimate.py"],
    )
    run_step(
        "Refit paired socioeconomic gradients, alignment & leave-one-disaster-out transfer",
        [PYTHON, "code/models/analyse.py"],
    )
    run_step(
        "Independent joint bootstrap check of rule-to-outage alignment",
        [PYTHON, "code/models/check_alignment.py"],
    )
    gain_out = REPO / "outputs/models/prediction_gain"
    gain_out.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy2(
        REPO / "data/source_tables/fig3b_prediction_error_20261207/county_event_points.csv",
        gain_out / "county_event_points.csv",
    )
    run_step(
        "Recompute county-unit tract prediction-error gain curve (Fig. 4d)",
        [
            PYTHON,
            "code/tract_acs/prepare_fig3b_gain.py",
            "trend",
            "--release",
            "data/results/continuous_118_20261203",
            "--out",
            "outputs/models/prediction_gain",
        ],
    )


def run_tables() -> None:
    run_step(
        "Build Supplementary Tables S1-S9 (CSV, Markdown, JSON)",
        [PYTHON, "code/tables/make_supplementary_tables.py"],
    )


FIGURE_TARGETS = {
    "fig1": ("Main Fig. 1 — Conceptual framework", [PYTHON, "code/figures/concept_fig1.py"]),
    "fig2": ("Main Fig. 2 — Threshold-choice scaling & cohort footprint", [PYTHON, "code/figures/framework.py"]),
    "fig3": (
        "Main Fig. 3 — Out-of-sample inverted-U & within-tract fixed effects",
        [
            PYTHON,
            "-c",
            "import sys; sys.path.insert(0, 'code/figures'); "
            "import response; from plot_style import Assets, style; "
            "style(); response.render(Assets())",
        ],
    ),
    "fig4": (
        "Main Fig. 4 — Ordinary-time divides & tract prediction gain",
        [PYTHON, "code/tract_acs/draw_fig3.py", "--main-only"],
    ),
    "fig5": (
        "Main Fig. 5 — Socioeconomic divides across disruption intensities",
        [
            PYTHON,
            "-c",
            "import sys; sys.path.insert(0, 'code/figures'); "
            "import community_response; from plot_style import Assets, style; "
            "style(); community_response.render(Assets())",
        ],
    ),
    "ed1": (
        "Extended Data Fig. 1 — Disaster catalogue overview & daily timelines",
        [
            PYTHON,
            "-c",
            "import sys; sys.path.insert(0, 'code/figures'); "
            "import extended_catalogue_overview; from plot_style import Assets, style; "
            "style(); extended_catalogue_overview.render(Assets())",
        ],
    ),
    "ed2": (
        "Extended Data Fig. 2 — Response shape, sample support & cross-window calibration",
        [
            PYTHON,
            "-c",
            "import sys; sys.path.insert(0, 'code/figures'); "
            "import response; from plot_style import Assets, style; "
            "style(); response.sensitivity(Assets())",
        ],
    ),
    "atlas": (
        "Extended Data Fig. 3 & Supplementary Figs. S1-S2 — Multi-hazard spatial & daily atlas",
        [PYTHON, "code/tract_acs/draw_multi_case_atlas.py"],
    ),
    "ed4": (
        "Extended Data Fig. 4 — Pooled correlations & continuous slopes across six traits",
        [
            PYTHON,
            "-c",
            "import sys; sys.path.insert(0, 'code/figures'); "
            "import extended_continuous_all6; from plot_style import Assets, style; "
            "style(); extended_continuous_all6.render(Assets())",
        ],
    ),
    "ed5": (
        "Extended Data Fig. 5 — Sign reversal, profile alignment & equal-disaster weights",
        [
            PYTHON,
            "-c",
            "import sys; sys.path.insert(0, 'code/figures'); "
            "import extended_rule_alignment; from plot_style import Assets, style; "
            "style(); extended_rule_alignment.render(Assets())",
        ],
    ),
    "ed6": (
        "Extended Data Fig. 6 — Original activity strata, centred error & spatial bandwidths",
        [
            PYTHON,
            "-c",
            "import sys; sys.path.insert(0, 'code/figures'); "
            "import extended; from plot_style import Assets, style; "
            "style(); extended.shape(Assets())",
        ],
    ),
}

FIGURE_ALIASES = {
    "ed3": "atlas",
    "supp": "atlas",
    "supp1": "atlas",
    "supp2": "atlas",
}


def run_figures(selected: list[str] | None = None) -> None:
    if not selected:
        keys = list(FIGURE_TARGETS.keys())
    else:
        keys = []
        for item in selected:
            k = FIGURE_ALIASES.get(item.lower(), item.lower())
            if k not in FIGURE_TARGETS:
                valid = ", ".join(list(FIGURE_TARGETS.keys()) + list(FIGURE_ALIASES.keys()))
                raise SystemExit(f"Unknown figure target '{item}'. Valid options: {valid}")
            if k not in keys:
                keys.append(k)
    for key in keys:
        label, cmd = FIGURE_TARGETS[key]
        run_step(label, cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true", help="Verify data checksums and identities")
    parser.add_argument("--models", action="store_true", help="Refit statistical and gradient models")
    parser.add_argument("--tables", action="store_true", help="Build Supplementary Tables S1-S9")
    parser.add_argument("--figures", action="store_true", help="Render all 13 manuscript figures")
    parser.add_argument(
        "--figure",
        nargs="+",
        metavar="ID",
        help="Render specific figure(s): fig1..fig5, ed1..ed6, supp1, supp2, atlas",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    run_all = not (args.verify or args.models or args.tables or args.figures or args.figure)

    if run_all or args.verify:
        run_verify()
    if run_all or args.models:
        run_models()
    if run_all or args.tables:
        run_tables()
    if run_all or args.figures:
        run_figures()
    elif args.figure:
        run_figures(args.figure)

    elapsed = time.perf_counter() - t_start
    print(f"\nAll requested steps completed successfully in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
