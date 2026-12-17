"""Verify and export the sealed 118-unit tract run without writing to it."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

RUN = "continuous_118_20261203"
ATLAS = "multi_case_atlas_20261210"
SCREEN = "multi_case_county_screen.csv"
MAPS = "multi_case_tract_maps.csv.gz"
CORRELATIONS = "county_unit_acs_correlations.csv"
BOUNDARIES = "multi_case_boundaries_2019.geojson.gz"
PROVENANCE = "provenance.json"
KEY = ["physical_event", "event", "county"]
FEATURES = [
    "household_income",
    "home_work",
    "service_trades_production",
    "no_vehicle",
    "age_65",
    "density",
]
BASELINE = ["mu", "E", "chi", "V"]
OUTCOMES = [*BASELINE, "decline"]
MIN_HALF = 20
MIN_MAP_TRACTS = 15
SEVERE_PP = 15
FEBRUARY_STORM = "february_winter_storm_sequence_20210210"
NORTHEAST_CYCLONES = ("Isaias_2020_NYC", "Henri_2021_NYC")
SELECTION = {
    "order": [
        "displayable_tracts descending",
        "paired_tracts descending",
        "county FIPS ascending",
        "event keys ascending if still tied",
    ],
    "minimum_displayable_tracts": MIN_MAP_TRACTS,
    "minimum_validation_residents_per_half": MIN_HALF,
    "severe_decline_pp": SEVERE_PP,
    "ed2": (
        "Retain the highest supported severe Ida county as the original hurricane case. "
        "Add the highest supported severe county from another tropical cyclone and "
        "the second February winter storm county."
    ),
    "supplementary_s1": (
        "The review revision uses the top three February winter storm counties after excluding Dallas, "
        "the top severe tropical cyclone county outside Texas from a cyclone distinct from the two in ED2a, "
        "the top Northeast tropical cyclone county below 15 pp across Isaias and Henri, "
        "and the top county from each of urban flooding and severe wind or fire."
    ),
}
STATE_ABBR = dict(
    zip(
        "01 12 19 20 21 22 26 28 34 36 40 41 45 48 49 51".split(),
        "AL FL IA KS KY LA MI MS NJ NY OK OR SC TX UT VA".split(),
    )
)
SOURCES = {
    "geography_index": "data/source_tables/framework_fig1_20261206/county_event_map.csv",
    "harris": "data/source_tables/continuous_118_figures_20261203/harris_continuous_map.csv",
    "main_case": "data/source_tables/tract_acs_20261203/main_case_map.csv",
    "secondary_case": "data/source_tables/tract_acs_20261203/secondary_case_map.csv",
    "baseline": "data/source_tables/continuous_118_figures_20261203/continuous_acs_profiles.csv",
    "outage": "data/results/within_tract_acs_20261205/acs_estimates.csv",
}
PARQUET_COLUMNS = [
    *KEY,
    "training_half",
    "tract",
    "n",
    "mass",
    *BASELINE,
    "y",
    "train",
    "individual_odds",
    "mean_odds",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path, **kw):
    return pd.read_csv(
        path,
        dtype={"county": str, "state_fips": str, "tract": str},
        float_precision="round_trip",
        **kw,
    )


def pool_maps(rows):
    """Keep both validation passes and apply the display threshold before pooling."""
    by_tract = rows.groupby("tract")
    support = by_tract.n.agg(passes="size", n="sum", min_half="min")
    paired = support[support.passes.eq(2)]
    keep = paired[paired.min_half.ge(MIN_HALF)][["n", "min_half"]]
    estimates = []
    for tract, group in rows[rows.tract.isin(keep.index)].groupby("tract"):
        mass = group.mass.to_numpy()
        mu, fluctuation, expected, variance = np.average(
            group[BASELINE], weights=mass, axis=0
        )
        variance += np.average((group.mu - mu) ** 2, weights=mass)
        observed, individual, mean = (
            100 * group[["y", "individual_odds", "mean_odds"]].mean()
        )
        estimates.append(
            dict(
                tract=tract,
                mu=mu,
                E=fluctuation,
                chi=expected,
                V=variance,
                observed_pp=observed,
                decline_pp=-observed,
                individual_pp=individual,
                mean_pp=mean,
            )
        )
    columns = [
        "tract",
        *BASELINE,
        "observed_pp",
        "decline_pp",
        "individual_pp",
        "mean_pp",
    ]
    pooled = pd.DataFrame.from_records(estimates, columns=columns).join(
        keep, on="tract"
    )
    return pooled, len(paired)


def county_correlations(rows):
    """Mean of the two Pearson correlations, with moments for pooled reproduction."""
    records = []
    for feature in FEATURES:
        directions = []
        for _, group in rows.groupby("training_half", sort=True):
            group = group.dropna(subset=[feature])
            mass = group.mass.to_numpy()
            weights = mass / mass.sum()
            values = group[[feature, *BASELINE, "decline_pp"]].to_numpy()
            centred = values - weights @ values
            x, y = centred[:, 0], centred[:, 1:]
            xx = weights @ (x * x)
            yy = weights @ (y * y)
            xy = weights @ (x[:, None] * y)
            directions.append((len(group), xx, yy, xy))
        assert len(directions) == 2
        ntract, xx, yy, xy = map(np.asarray, zip(*directions))
        denom = np.sqrt(xx[:, None] * yy)
        valid = (ntract[:, None] >= 3) & (xx[:, None] > 0) & (yy > 0)
        correlations = np.divide(xy, denom, out=np.full_like(xy, np.nan), where=valid)
        record = dict(feature=feature, ntract_mean=ntract.mean(), xx=xx.mean())
        for name, b, cov, r in zip(
            OUTCOMES, yy.mean(axis=0), xy.mean(axis=0), correlations.mean(axis=0)
        ):
            record.update({f"yy_{name}": b, f"xy_{name}": cov, f"r_{name}": r})
        records.append(record)
    return pd.DataFrame.from_records(records)


def select_cases(screen):
    """Rank using only coverage, hazard, and the registered training severity screen."""
    screen = screen.sort_values(
        ["displayable_tracts", "paired_tracts", "county", "physical_event", "event"],
        ascending=[False, False, True, True, True],
    ).reset_index(drop=True)
    eligible = screen.loc[screen.displayable_tracts.ge(MIN_MAP_TRACTS)]
    severe = eligible.loc[eligible.mean_decline_pp.ge(SEVERE_PP)]
    winter = eligible.loc[eligible.physical_event.eq(FEBRUARY_STORM)]
    tropical_severe = severe.loc[severe.hazard_group.eq("tropical")]
    ed2 = [
        (
            tropical_severe.loc[tropical_severe.physical_event.eq("Ida_2021")].index[0],
            "Original hurricane case and highest supported severe county in Ida",
        ),
        (
            tropical_severe.loc[tropical_severe.physical_event.ne("Ida_2021")].index[0],
            "Highest supported severe tropical cyclone county outside Hurricane Ida",
        ),
        (winter.index[1], "Second by tract support in the February 2021 winter storm"),
    ]
    assert screen.loc[[i for i, _ in ed2], "mean_decline_pp"].ge(SEVERE_PP).all()
    assert screen.loc[ed2[0][0], "county"] == "22051"
    assert screen.loc[ed2[2][0], "county"] == "48113"
    assert winter.iloc[0].county == "48201"

    # Reserve one atlas row for a third severe cyclone outside Texas.
    atlas_winter = winter.drop(index=ed2[2][0]).head(3)
    assert len(atlas_winter) == 3
    ed2_cyclones = screen.loc[[i for i, _ in ed2[:2]], "physical_event"]
    severe_non_texas = tropical_severe.loc[
        tropical_severe.state_abbr.ne("TX")
        & ~tropical_severe.physical_event.isin(ed2_cyclones)
    ]
    northeast = eligible.loc[
        eligible.physical_event.isin(NORTHEAST_CYCLONES)
        & eligible.hazard_group.eq("tropical")
        & eligible.mean_decline_pp.lt(SEVERE_PP)
    ]
    supp = [
        *(
            (i, "February winter storm support rank among counties not mapped in ED2")
            for i in atlas_winter.index
        ),
        (
            severe_non_texas.index[0],
            "Highest supported severe tropical cyclone county outside Texas from a third cyclone",
        ),
        (
            northeast.index[0],
            "Highest supported Northeast tropical cyclone county below 15 pp",
        ),
        (
            eligible.loc[eligible.hazard_group.eq("urban_flood")].index[0],
            "Highest supported urban flood county",
        ),
        (
            eligible.loc[eligible.hazard_group.eq("wind_fire")].index[0],
            "Highest supported severe wind or fire county",
        ),
    ]
    screen["selected_ed2"] = pd.Series(
        dict((i, rank) for rank, (i, _) in enumerate(ed2, 1)), dtype="Int64"
    )
    screen["selected_supp_s1"] = pd.Series(
        dict((i, rank) for rank, (i, _) in enumerate(supp, 1)), dtype="Int64"
    )
    screen["selection_note"] = pd.Series(dict(ed2 + supp)).fillna("")
    return screen


def verify_replay(maps, county, reference):
    errors = {}
    identity = (maps.E + maps.V - maps.mu * (1 - maps.mu)).abs().max()
    assert identity < 2e-14, identity
    assert maps.min_half.ge(MIN_HALF).all() and maps.n.ge(2 * MIN_HALF).all()
    errors["variance_identity_max_abs"] = float(identity)

    harris = maps.loc[
        maps.county.eq("48201") & maps.event.eq(FEBRUARY_STORM)
    ].set_index("tract")
    jefferson = maps.loc[maps.county.eq("22051") & maps.event.eq("Ida_2021")].set_index(
        "tract"
    )
    case_columns = ["mu", "V", "observed_pp", "individual_pp", "mean_pp"]
    for label, result, count, cols in [
        ("harris", harris, 467, ["n", *BASELINE]),
        ("main_case", harris, 467, case_columns),
        ("secondary_case", jefferson, 46, case_columns),
    ]:
        ref = (
            read_csv(reference / SOURCES[label])
            .set_index("tract")
            .rename(
                columns={
                    "baseline_mean": "mu",
                    "baseline_variance": "V",
                    "residents": "n",
                }
            )
        )
        assert (
            result.index.is_unique
            and len(result) == count
            and set(result.index) == set(ref.index)
        ), label
        for col in ("min_half", "n"):
            if col in ref:
                np.testing.assert_array_equal(
                    result.loc[ref.index, col], ref[col], err_msg=label
                )
        diff = (result.loc[ref.index, cols] - ref[cols]).abs().max()
        assert diff.lt(1e-10).all(), (label, diff)
        errors[label] = {k: float(v) for k, v in diff.items()}

    # A county point averages direction r values. The pooled check first sums
    # the equally weighted centred moments, as in the original S4/S6 analysis.
    totals = (
        county.select_dtypes(include="number")
        .join(county.feature)
        .groupby("feature")
        .sum()
    )
    baseline = read_csv(reference / SOURCES["baseline"]).query(
        "roster == 118 and weighting == 'county'"
    )
    outage = read_csv(reference / SOURCES["outage"]).query(
        "scope == 'all' and panel == 'all' and weighting == 'county' and stat == 'r'"
    )
    for label, outcome, refs in [
        *(
            (f"S4_{y}", y, baseline.loc[baseline.outcome.eq(y)].set_index("feature").r)
            for y in BASELINE
        ),
        ("S6_decline", "decline", outage.set_index("feature").estimate),
    ]:
        assert refs.index.is_unique and set(refs.index) == set(FEATURES), label
        calc = totals[f"xy_{outcome}"] / np.sqrt(totals.xx * totals[f"yy_{outcome}"])
        diff = (calc - refs).abs()
        assert diff.lt(1e-10).all(), (label, diff)
        errors[label] = {k: float(v) for k, v in diff.items()}
    return errors


def analysis_support(correlations):
    """Coverage filters for ED2b/c, independently of the map selection."""
    coverage = correlations.pivot(
        index=KEY, columns="feature", values="ntract_mean"
    ).ge(20)
    income = correlations.loc[correlations.feature.eq("household_income")].set_index(
        KEY
    )
    baseline = income.loc[coverage.household_income]
    trials = correlations.set_index(KEY).loc[
        baseline.loc[baseline.mean_decline_pp.ge(SEVERE_PP)].index
    ]
    traits = ("household_income", "service_trades_production", "no_vehicle")
    severe = trials.loc[trials.feature.isin(traits)].reset_index()
    assert len(baseline) == 91 and severe.groupby("feature").size().eq(36).all()
    for feature in traits:
        assert coverage.loc[
            severe.loc[severe.feature.eq(feature)].set_index(KEY).index, feature
        ].all()
    assert (
        baseline[["r_mu", "r_E"]].notna().all().all() and severe.r_decline.notna().all()
    )
    return baseline.reset_index(), severe


def export(work, reference, out):
    root = work / "outputs/_runs" / RUN
    if out.resolve().is_relative_to(root.resolve()) or out.exists():
        raise ValueError("Use a new export directory outside the sealed run")
    run_summary = json.loads((root / "run_summary.json").read_text())
    roster_file = work / "spine59/roster.csv"
    acs_file = root / "acs_public/acs_2019_manuscript_counties.csv.gz"
    assert run_summary["status"] == "complete"
    assert sha(roster_file) == run_summary["code_sha256"]["spine59/roster.csv"]
    assert sha(acs_file) == run_summary["tract_coverage"]["public_acs_sha256"]
    roster = read_csv(roster_file)
    acs = read_csv(acs_file, usecols=["tract", *FEATURES])
    assert len(roster) == 118 and roster.physical_event.nunique() == 18
    assert not roster.duplicated(KEY).any()
    assert acs.tract.is_unique and acs.tract.str[:5].nunique() == 103
    names = read_csv(reference / SOURCES["geography_index"])
    roster = roster.merge(
        names[[*KEY, "county_name", "state_fips", "hazard_group", "records"]],
        on=KEY,
        how="left",
        validate="one_to_one",
    )
    assert roster.records.eq(roster.n0 + roster.n1).all()
    assert roster.state_fips.eq(roster.county.str[:2]).all()
    assert set(roster.hazard_group) == {
        "tropical",
        "winter",
        "urban_flood",
        "wind_fire",
    }

    screens, pooled_maps, all_rows, receipts = [], [], [], []
    for unit in roster.sort_values(KEY).itertuples(index=False):
        key = {name: getattr(unit, name) for name in KEY}
        stem = root / "private/tracts" / unit.event / unit.county
        parquet, done, training = (
            stem.with_suffix(f".{ext}")
            for ext in ("parquet", "done.json", "training.csv")
        )
        receipt = json.loads(done.read_text())
        assert sha(parquet) == receipt["rows_sha"], parquet
        rows = pd.read_parquet(parquet, columns=PARQUET_COLUMNS)
        fields = read_csv(training).set_index("training_half", verify_integrity=True)
        for column, value in key.items():
            assert rows[column].eq(value).all() and fields[column].eq(value).all(), stem
        assert set(rows.training_half) == set(fields.index) == {0, 1}
        assert (
            rows.tract.str.fullmatch(r"\d{11}").all()
            and rows.tract.str[:5].eq(unit.county).all()
        )
        assert (
            len(rows) == receipt["tract_directions"]
            and not rows.duplicated(["tract", "training_half"]).any()
        )
        assert np.isfinite(rows.select_dtypes("number")).all().all()
        assert rows.mass.gt(0).all() and rows.n.gt(0).all()
        np.testing.assert_allclose(
            rows.train,
            rows.training_half.map(fields.training_net),
            atol=2e-14,
            rtol=0,
            err_msg=str(training),
        )
        maps, paired = pool_maps(rows)
        screens.append(
            key
            | dict(
                county_name=unit.county_name,
                state_fips=unit.state_fips,
                state_abbr=STATE_ABBR[unit.state_fips],
                hazard_group=unit.hazard_group,
                records=int(unit.records),
                paired_tracts=paired,
                displayable_tracts=len(maps),
                mean_decline_pp=-100 * fields.training_net.mean(),
            )
        )
        if len(maps) >= MIN_MAP_TRACTS:
            pooled_maps.append(
                maps.merge(
                    acs[["tract", "household_income"]],
                    on="tract",
                    how="left",
                    validate="one_to_one",
                ).assign(**key)
            )
        all_rows.append(
            rows.drop(columns=["n", "train", "individual_odds", "mean_odds"])
        )
        receipts.append(
            key | {p.name.split(".", 1)[1]: sha(p) for p in (parquet, done, training)}
        )

    screen = select_cases(pd.DataFrame.from_records(screens))
    maps = pd.concat(pooled_maps, ignore_index=True)
    maps = maps[
        [
            *KEY,
            "tract",
            "n",
            "min_half",
            *BASELINE,
            "household_income",
            "observed_pp",
            "decline_pp",
            "individual_pp",
            "mean_pp",
        ]
    ]
    draws = pd.concat(all_rows, ignore_index=True).merge(
        acs, on="tract", how="left", validate="many_to_one", indicator=True
    )
    assert (
        len(draws) == 25577
        and draws.tract.nunique() == 10728
        and draws._merge.eq("both").all()
    )
    draws["decline_pp"] = -100 * draws.y
    correlations = pd.concat(
        [
            county_correlations(rows).assign(**dict(zip(KEY, key)))
            for key, rows in draws.groupby(KEY)
        ],
        ignore_index=True,
    ).merge(
        screen[[*KEY, "mean_decline_pp", "displayable_tracts", "hazard_group"]],
        on=KEY,
        validate="many_to_one",
    )
    correlations = correlations[
        [
            *KEY,
            "feature",
            "hazard_group",
            "displayable_tracts",
            "mean_decline_pp",
            *[
                c
                for c in correlations
                if c.startswith(("r_", "ntract", "xx", "yy_", "xy_"))
            ],
        ]
    ]
    assert len(correlations) == 708
    errors = verify_replay(maps, correlations, reference)
    baseline, severe = analysis_support(correlations)
    paired = baseline.r_E - baseline.r_mu
    sign_counts = {
        f: int((g.r_decline > 0 if f == "household_income" else g.r_decline < 0).sum())
        for f, g in severe.groupby("feature")
    }
    assert sign_counts == {
        "household_income": 30,
        "no_vehicle": 31,
        "service_trades_production": 31,
    }
    summary = {
        "county_units": len(screen),
        "physical_events": screen.physical_event.nunique(),
        "exported_tract_rows": len(maps),
        "exported_county_units": maps.groupby(KEY).ngroups,
        "baseline_units": len(baseline),
        "baseline_higher_E": int(paired.gt(0).sum()),
        "baseline_median_shift": float(paired.median()),
        "severe_units": severe.groupby(KEY).ngroups,
        "severe_sign_counts": sign_counts,
    }
    provenance = {
        "run_path": str(root),
        "source_hashes": {
            str(roster_file): sha(roster_file),
            str(acs_file): sha(acs_file),
            **{p: sha(reference / p) for p in SOURCES.values()},
        },
        "source_unit_receipts": receipts,
        "selection": SELECTION,
        "verification_max_abs_errors": errors,
        "summary": summary,
    }
    out.mkdir(parents=True, exist_ok=False)
    screen.to_csv(out / SCREEN, index=False)
    maps.to_csv(out / MAPS, index=False, compression={"method": "gzip", "mtime": 0})
    correlations.to_csv(out / CORRELATIONS, index=False)
    (out / PROVENANCE).write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    (out / "SHA256SUMS").write_text(
        "".join(
            f"{sha(out / name)}  {name}\n"
            for name in sorted([SCREEN, MAPS, CORRELATIONS, PROVENANCE])
        )
    )
    print(json.dumps(summary, sort_keys=True))
    print(
        screen.loc[
            screen.selected_ed2.notna() | screen.selected_supp_s1.notna(),
            [
                "county",
                "event",
                "displayable_tracts",
                "mean_decline_pp",
                "selected_ed2",
                "selected_supp_s1",
            ],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work",
        type=Path,
        required=True,
        help="Server checkout containing spine59 and the sealed run",
    )
    parser.add_argument(
        "--reference-root",
        type=Path,
        required=True,
        help="Checkout with the frozen manuscript tables",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New directory for verified aggregate data",
    )
    args = parser.parse_args()
    export(args.work.resolve(), args.reference_root.resolve(), args.out.resolve())
