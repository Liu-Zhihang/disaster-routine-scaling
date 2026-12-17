"""Generate Supplementary Tables S1-S9 from the aggregate source tables.

Table numbering, column headers, and terminology match the published manuscript
1:1. Outputs are written as individual CSV files (table_s1.csv .. table_s9.csv),
a combined Markdown summary (supplementary_tables.md), and structured JSON
(supplementary_tables.json).
"""

import argparse
import csv
import json
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "data/results"
RESULT = RESULTS / "elasticity_four_tests_20261203"
WITHIN_TRACT = RESULTS / "within_tract_acs_20261205"
CONTINUOUS = RESULTS / "continuous_event_strength_20261205"
GRADIENT_BRIDGE = RESULTS / "gradient_bridge_20261212"
CURRENT = REPO / "data/source_tables/continuous_118_figures_20261203"


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def unique(rows, **query):
    matches = [r for r in rows if all(r[k] == v for k, v in query.items())]
    if len(matches) != 1:
        raise ValueError((query, len(matches)))
    return matches[0]


def num(value, digits=2):
    val = float(value)
    if digits == 2 and -0.005 < val < 0:
        return "-0.001"
    return f"{val:.{digits}f}"


def ci(row, estimate="estimate_pp", low="low_pp", high="high_pp", digits=2):
    return f"{num(row[estimate], digits)} [{num(row[low], digits)}, {num(row[high], digits)}]"


def make_table(table_id, title, columns, rows, note):
    if any(len(r) != len(columns) for r in rows):
        raise ValueError(f"Column count mismatch in {table_id}: {title}")
    return dict(
        id=table_id,
        title=title,
        columns=columns,
        rows=rows,
        note=note,
    )


def build_bridge_tables():
    """Build Supplementary Tables S5, S6, and S9 from aggregate county-unit moments."""
    baseline = read(GRADIENT_BRIDGE / "baseline.csv")
    scores = read(GRADIENT_BRIDGE / "transfer.csv")
    folds = read(GRADIENT_BRIDGE / "folds.csv")
    gradients = read(GRADIENT_BRIDGE / "gradients.csv")
    trends = read(GRADIENT_BRIDGE / "trends.csv")
    features = [
        ("household_income", "Household income"),
        ("home_work", "Share working from home"),
        ("service_trades_production", "Service, trades and production"),
        ("no_vehicle", "No household vehicle"),
        ("age_65", "Residents aged 65+"),
        ("density", "Population density"),
        ("outage_pp", "Observed decline"),
    ]
    plain, gains = [], []
    for name, label in features:
        query = dict(feature=name, weighting="county")
        values = [
            num(unique(baseline, **query, stat="r", model=model)["estimate"], 3)
            for model in ("mu", "quadratic", "mean_reference", "E", "chi")
        ]
        partial = unique(baseline, **query, stat="partial_r", model="V")
        limits = ("low", "high") if name == "outage_pp" else ("sim_low", "sim_high")
        values.append(ci(partial, "estimate", *limits, 3))
        plain.append([label, *values])

        gain = []
        for model in ("E", "chi", "add_V", "add_chi"):
            row = unique(scores, **query, metric="MSE_gain_pct", model=model)
            gain.append(ci(row, "estimate", *limits, 3))
        tests = [
            r
            for r in folds
            if r["weighting"] == "county"
            and r["model"] == "add_V"
            and r["feature"] == name
        ]
        assert len(tests) == 18
        gain.append(f"{sum(float(r['gain_pct']) > 0 for r in tests)}/18")
        gains.append([label, *gain])

    table_s5 = make_table(
        "S5",
        "Nonlinear aggregate benchmarks and variation across residents",
        ["Variable", "mu", "Q", "D", "E", "chi", "Partial r with V"],
        plain,
        "Within-county correlations give equal weight to each of 118 county units. "
        "Q = mu(1 - mu) and D = mu - g(mu; 1) use the tract mean alone. "
        "E and chi average the corresponding individual functions. "
        "The final column adjusts both variables for mu and Q. "
        "Intervals are simultaneous across the six census characteristics and pointwise for observed decline, "
        "using 1,999 whole-disaster resamples.",
    )

    table_s6 = make_table(
        "S6",
        "Transfer of within-county differences to omitted disasters",
        ["Target", "E vs Q", "chi vs D", "Add V", "Add chi", "Wins with V"],
        gains,
        "Percentage reduction in mean squared error for centred tract differences in the omitted disaster. "
        "The first two comparisons fit one predictor at a time. The next two add a predictor to the model "
        "containing mu and Q. Positive values indicate lower error. Each of 18 folds holds out one physical "
        "disaster. All fits are repeated in 1,999 paired disaster resamples with equal county weights. "
        "Each column uses simultaneous 95% intervals for the six census characteristics and a pointwise "
        "interval for measured decline. Wins count folds where adding V reduces error.",
    )

    rows = []
    for label, scope in [
        ("All", "all"),
        ("Severe", "county_strong"),
        ("Trend", "trend"),
    ]:
        for name, english in features[:-1]:
            if scope == "trend":
                data = trends
                query = dict(feature=name, weighting="event_equal")
            else:
                data = gradients
                query = dict(feature=name, weighting="county", metric="slope", scope=scope)
            values = []
            for model in ("observed", "individual", "mean_odds"):
                value = float(unique(data, **query, model=model)["estimate"])
                values.append(num(value, 4 if 0 < abs(value) < 0.0005 else 3))
            for contrast in ("observed_minus_individual", "individual_minus_mean"):
                result = unique(data, **query, model=contrast)
                values.append(ci(result, "estimate", "sim_low", "sim_high", 3))
            rows.append([label, english, *values])

    table_s9 = make_table(
        "S9",
        "Observed and predicted socioeconomic gradients in local activity decline",
        ["Sample", "Characteristic", "Obs.", "Ind.", "Mean", "Obs. minus ind.", "Ind. minus mean"],
        rows,
        "Slopes give percentage points of decline per US$10,000 of median income, 10 percentage points of each "
        "share or 1,000 residents per square kilometre. Individual and mean predictions use the same fitted "
        "county odds change. All covers 118 units and severe covers 72 validation passes in the highest tertile "
        "of positive county declines. Both use equal county weights. Trend gives the change in each slope per "
        "additional 10 percentage points of overall decline across 18 equally weighted disasters. Brackets give "
        "paired 95% intervals simultaneous across six characteristics within each contrast and sample.",
    )
    return table_s5, table_s6, table_s9


def build():
    """Return Supplementary Tables S1-S9 in exact manuscript order."""
    # ------------------------------------------------------------------
    # Table S1: Eligibility screening flow
    # ------------------------------------------------------------------
    flow = read(RESULT / "screening_flow.csv")
    names = [
        ("full_physical_registry", "Catalogued"),
        ("half_sizes", "Both half sizes pass"),
        ("inside_support_candidate", "Local activity support"),
        ("five_scored_bands_in_both_halves", "Five activity groups in both halves"),
        ("all_constituent_bins_ess20_common_dates", "All strata meet effective count rule"),
    ]
    s1_rows = []
    for k, label in names:
        v = [unique(flow, minimum_half=n, stage=k) for n in ("200", "400")]
        s1_rows.append([label, *(f"{item['county_events']} / {item['events']}" for item in v)])
    table_s1 = make_table(
        "S1",
        "Eligibility for the local activity resident samples",
        ["Screen", ">=200 residents per half", ">=400 residents per half"],
        s1_rows,
        "Entries give county units / physical disasters. The 200-resident-record column gives the primary "
        "118-county-unit sample. The final requirement is a Kish effective count of at least 20 in every "
        "constituent validation stratum on common outage and reference dates.",
    )

    # ------------------------------------------------------------------
    # Table S2: Contrasts in oriented validation local activity
    # ------------------------------------------------------------------
    roles = [
        ("expansion_200", "county", "Primary, county"),
        ("expansion_200", "event", "Primary, disaster"),
        ("expansion_400", "county", ">=400, county"),
        ("expansion_400", "event", ">=400, disaster"),
        ("manuscript", "county", "Earlier 113, county"),
        ("manuscript", "event", "Earlier 113, disaster"),
        ("broad", "county", "Earlier wide area"),
        ("local", "county", "Earlier localised"),
        ("new_counties_five_bands", "county", "Additional counties"),
    ]
    curve = read(RESULT / "curvature_contrasts.csv")
    s2_rows = []
    for role, w, label in roles:
        vals = [
            unique(curve, sample_role=role, weighting=w, series="observed", statistic=k)
            for k in ("middle_minus_low", "middle_minus_high", "curvature")
        ]
        s2_rows.append([label, vals[0]["units"], *(ci(v) for v in vals)])

    contrasts = read(CURRENT / "conditional_and_marginal_contrasts.csv")
    for idx, (weight, label) in enumerate(
        [("county", "Local or home, county"), ("event", "Local or home, disaster")],
        start=2,
    ):
        vals = [
            unique(contrasts, roster="118", series="conditional", weighting=weight, statistic=s)
            for s in ("middle_minus_low", "middle_minus_high", "curvature")
        ]
        s2_rows.insert(idx, [label, vals[0]["units"], *(ci(r) for r in vals)])

    within = read(WITHIN_TRACT / "shape_estimates.csv")
    tract_rows = [
        ("marginal", "county", "mid_", "Tract, all days, county"),
        ("marginal", "event", "mid_", "Tract, all days, disaster"),
        ("conditional", "county", "mid_", "Tract, local or home, county"),
        ("conditional", "event", "mid_", "Tract, local or home, disaster"),
        ("marginal", "county", "pair_mid_", "Tract, same-day pairs, county"),
    ]
    for metric, weight, prefix, label in tract_rows:
        low, high = [
            unique(within, metric=metric, weighting=weight, quantity=f"{prefix}{endpoint}")
            for endpoint in ("low", "high")
        ]
        assert low["units"] == high["units"]
        bound_lo, bound_hi = ("sim_low", "sim_high") if prefix == "mid_" else ("low", "high")
        s2_rows.append([
            label,
            low["units"],
            ci(low, "estimate", bound_lo, bound_hi),
            ci(high, "estimate", bound_lo, bound_hi),
            "n.a.",
        ])

    # Excluding February 2021 winter storm (73 county units across 17 disasters, SEED=20261205)
    sd_rows = read(WITHIN_TRACT / "shape_directions.csv")
    winter_code = "february_winter_storm_sequence_20210210"
    nw_events = sorted({r["physical_event"] for r in sd_rows if r["physical_event"] != winter_code})
    n_ev = len(nw_events)
    ev_idx = {ev: i for i, ev in enumerate(nw_events)}
    draws_idx = np.random.default_rng(20261205).integers(n_ev, size=(1999, n_ev))
    counts_mat = np.vstack([np.ones(n_ev), np.stack([np.bincount(v, minlength=n_ev) for v in draws_idx])])

    for metric, weight, label in [
        ("marginal", "county", "Tract, excl. Feb. 2021, county"),
        ("conditional", "event", "Tract, excl. Feb. 2021, local or home"),
    ]:
        pts, b_cols = [], []
        n_units_nw = 0
        for col in ("mid_low", "mid_high"):
            by_unit = {}
            for r in sd_rows:
                if r["metric"] == metric and r["physical_event"] != winter_code and r[col] != "":
                    by_unit.setdefault((r["physical_event"], r["county"]), []).append(float(r[col]))
            ev_lists = [[] for _ in range(n_ev)]
            for (pev, _), vals_u in by_unit.items():
                if len(vals_u) == 2:
                    ev_lists[ev_idx[pev]].append(0.5 * (vals_u[0] + vals_u[1]))
            ev_mean = np.array([np.mean(x) if x else 0.0 for x in ev_lists])
            ev_n = np.array([len(x) for x in ev_lists], dtype=float)
            w_vec = ev_n if weight == "county" else (ev_n > 0).astype(float)
            c_w = counts_mat * w_vec
            b = (c_w @ ev_mean) / c_w.sum(1)
            pts.append(b[0])
            b_cols.append(b[1:])
            n_units_nw = int(ev_n.sum())
        b_mat = np.column_stack(b_cols)
        pt_vec = np.array(pts)
        sd_vec = b_mat.std(0, ddof=1)
        k_sim = float(np.quantile(np.max(np.abs((b_mat - pt_vec) / sd_vec), axis=1), 0.95))
        s2_rows.append([
            label,
            str(n_units_nw),
            f"{num(pts[0])} [{num(pts[0] - k_sim * sd_vec[0])}, {num(pts[0] + k_sim * sd_vec[0])}]",
            f"{num(pts[1])} [{num(pts[1] - k_sim * sd_vec[1])}, {num(pts[1] + k_sim * sd_vec[1])}]",
            "n.a.",
        ])

    table_s2 = make_table(
        "S2",
        "Contrasts in oriented validation local activity",
        ["Sample / weight", "Units", "Middle - low", "Middle - high", "Middle - endpoint mean"],
        s2_rows,
        "Changes in percentage points with 95% intervals from 1,999 whole-disaster resamples. The middle group "
        "is group 3. The additional counties display covers 143 units with complete five-activity-group support. "
        "Earlier and additional samples can overlap the primary sample. Tract fixed-effect rows use simultaneous "
        "intervals across the two endpoint contrasts; same-day pairs use pointwise intervals. The final two rows "
        "omit all 45 units of the February 2021 winter storm across the remaining 73 units in 17 disasters on all "
        "days (equal county weight) and local or home days (equal disaster weight). n.a., not applicable.",
    )

    # ------------------------------------------------------------------
    # Table S3: Centred shape RMSE across response functions
    # ------------------------------------------------------------------
    shapes = read(RESULT / "within_shape_rmse.csv")
    s3_rows = []
    for role, w, label in roles:
        metrics = [
            unique(shapes, sample_role=role, weighting=w, statistic=m)
            for m in ("odds", "level", "proportion", "odds_minus_level", "odds_minus_proportion")
        ]
        s3_rows.append([label, *(num(v["estimate_pp"]) for v in metrics[:3]), *(ci(v) for v in metrics[3:])])

    table_s3 = make_table(
        "S3",
        "Response shape error after centring within counties",
        ["Sample / weight", "Common odds", "Uniform shift", "Proportional", "Odds - uniform", "Odds - proportional"],
        s3_rows,
        "Entries are root mean square errors (RMSEs) or paired differences in RMSE, in percentage points. "
        "Centring removes each model's weighted mean residual separately within each county unit and validation "
        "pass. Intervals use paired whole-disaster resamples.",
    )

    # ------------------------------------------------------------------
    # Table S4: Tract characteristics and ordinary-time activity summaries
    # ------------------------------------------------------------------
    acs = read(CURRENT / "continuous_acs_profiles.csv")
    s4_rows = []
    for key, label in [
        ("household_income", "Median household income"),
        ("home_work", "Share working from home"),
        ("service_trades_production", "Service, trades and production"),
        ("no_vehicle", "No household vehicle"),
        ("age_65", "Residents aged 65+"),
        ("density", "Population density"),
    ]:
        data = [
            ci(
                unique(acs, roster="118", weighting="county", feature=key, outcome=v),
                "r",
                "simultaneous_low",
                "simultaneous_high",
                3,
            )
            for v in ("mu", "E", "chi", "V")
        ]
        s4_rows.append([label, *data])

    table_s4 = make_table(
        "S4",
        "Tract characteristics and ordinary-time activity summaries",
        ["Tract characteristic", "Average mu", "Fluctuation E", "Expected decline chi", "Variance V"],
        s4_rows,
        "Entries give weighted correlations within disaster, county and validation half across the 118-county-unit "
        "sample, with simultaneous 95% intervals over all 24 correlations from 1,999 whole-disaster resamples. "
        "The six tract characteristics span 25,497 to 25,569 paired tract validation observations.",
    )

    # ------------------------------------------------------------------
    # Table S5, S6, S9 from aggregate county-unit moments
    # ------------------------------------------------------------------
    table_s5, table_s6, table_s9 = build_bridge_tables()

    # ------------------------------------------------------------------
    # Table S7: Validation tract prediction error on the 118-county-unit sample
    # ------------------------------------------------------------------
    models = read(CURRENT / "tract_model_rmse.csv")
    paired = read(CURRENT / "tract_paired_rmse.csv")
    s7_rows = []
    for scope, weight, label in [
        ("all", "county", "All, county"),
        ("all", "event", "All, disaster"),
        ("strong_training", "county", "Decline >=15 pp"),
        ("finite_field", "county", "Excluding boundary fits"),
        ("at_least_20", "county", "At least 20 residents"),
    ]:
        for comparator, comp_label in [
            ("mean_odds", "Tract average"),
            ("uniform", "Uniform county change"),
        ]:
            sel = dict(roster="118", scope=scope, weighting=weight)
            a = unique(models, model="individual_odds", **sel)
            b = unique(models, model=comparator, **sel)
            delta = unique(paired, first="individual_odds", second=comparator, **sel)
            s7_rows.append([
                label,
                comp_label,
                f"{int(a['tract_directions']):,}",
                num(a["rmse_pp"]) + " / " + num(b["rmse_pp"]),
                ci(delta, "delta_pp"),
            ])

    table_s7 = make_table(
        "S7",
        "Validation tract prediction error on the 118-county-unit sample",
        ["Sample / weight", "Comparator", "Tract passes", "Individual / comparator", "Paired difference"],
        s7_rows,
        "Root mean square errors (RMSEs) and individual minus comparator paired differences are in percentage "
        "points. Subsets give county units equal weight. Intervals are pointwise 95% paired whole-disaster "
        "bootstrap intervals.",
    )

    # ------------------------------------------------------------------
    # Table S8: Outage activity declines and continuous trends
    # ------------------------------------------------------------------
    out_acs = read(WITHIN_TRACT / "acs_estimates.csv")
    cont_tr = read(CONTINUOUS / "continuous_trends.csv")
    s8_rows = []
    feat_specs = [
        ("household_income", "Median household income (per US$10,000)"),
        ("home_work", "Share working from home (per 10 pp)"),
        ("service_trades_production", "Service, trades and production (per 10 pp)"),
        ("no_vehicle", "No household vehicle (per 10 pp)"),
        ("age_65", "Residents aged 65+ (per 10 pp)"),
        ("density", "Population density (per 1,000/km2)"),
    ]
    for key, label in feat_specs:
        r_all = unique(out_acs, scope="all", panel="all", weighting="county", stat="r", feature=key)
        r_80 = unique(out_acs, scope="all", panel="both80", weighting="county", stat="r", feature=key)
        r_sev = unique(out_acs, scope="county_strong", panel="all", weighting="county", stat="r", feature=key)
        t_eq = unique(cont_tr, panel="all", weighting="event_equal", feature=key)
        t_80 = unique(cont_tr, panel="both80", weighting="event_equal", feature=key)
        t_vw = unique(cont_tr, panel="all", weighting="within_county_variance", feature=key)
        s8_rows.append([
            label,
            ci(r_all, "estimate", "sim_low", "sim_high", 3),
            ci(r_80, "estimate", "sim_low", "sim_high", 3),
            ci(r_sev, "estimate", "sim_low", "sim_high", 3),
            ci(t_eq, "trend", "sim_low", "sim_high", 2),
            ci(t_80, "trend", "sim_low", "sim_high", 2),
            ci(t_vw, "trend", "sim_low", "sim_high", 2),
        ])

    table_s8 = make_table(
        "S8",
        "Outage activity declines and continuous trends across six tract characteristics",
        [
            "Tract characteristic",
            "All residents (r)",
            ">=80% days (r)",
            "Severe tertile (r)",
            "Slope / +10 pp (all)",
            "Slope / +10 pp (>=80%)",
            "Slope / +10 pp (variance wt.)",
        ],
        s8_rows,
        "The first three columns report correlations within counties with measured outage activity declines "
        "across all 118 county units (all residents and consistently observed residents on at least 80% of "
        "eligible days in both periods) and in the severe tertile of positive overall county declines "
        "(72 county validation passes). The final three columns report continuous slope changes in percentage "
        "points per indicated characteristic increment for each additional 10 percentage points of overall "
        "activity decline across all 18 disasters, under equal disaster weighting (all residents and >=80% days) "
        "and weighting by tract characteristic variance within counties. Brackets give simultaneous 95% intervals "
        "across all six characteristics from 1,999 whole-disaster resamples.",
    )

    return [
        table_s1,
        table_s2,
        table_s3,
        table_s4,
        table_s5,
        table_s6,
        table_s7,
        table_s8,
        table_s9,
    ]


def write_outputs(tables, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. JSON
    (out_dir / "supplementary_tables.json").write_text(
        json.dumps(tables, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    # 2. Individual CSVs (table_s1.csv .. table_s9.csv)
    for t in tables:
        csv_path = out_dir / f"table_{t['id'].lower()}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(t["columns"])
            w.writerows(t["rows"])
    # 3. Readable Markdown document
    md_lines = ["# Supplementary Tables S1–S9", ""]
    for t in tables:
        md_lines.append(f"## Supplementary Table {t['id']}: {t['title']}")
        md_lines.append("")
        md_lines.append("| " + " | ".join(t["columns"]) + " |")
        md_lines.append("| " + " | ".join(["---"] * len(t["columns"])) + " |")
        for row in t["rows"]:
            md_lines.append("| " + " | ".join(str(x) for x in row) + " |")
        md_lines.append("")
        md_lines.append(f"*Note:* {t['note']}")
        md_lines.append("")
    (out_dir / "supplementary_tables.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote 9 supplementary tables (S1-S9) to {out_dir} (CSV, Markdown, and JSON)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO / "outputs/tables")
    args = parser.parse_args()
    write_outputs(build(), args.out)


if __name__ == "__main__":
    main()
