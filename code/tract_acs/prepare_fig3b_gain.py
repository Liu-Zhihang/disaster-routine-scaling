"""Prepare the county-event observations and event-bootstrap trend for Figure 3b."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["physical_event", "county"]
HALF_KEY = KEY + ["training_half"]
DRAWS = 1999
SEED = 20261207


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_release(release, name):
    """Check each input against its deposited release checksum before reading it."""
    data_root = Path(__file__).resolve().parents[2] / "data"
    marks = {}
    if (release / "SHA256SUMS").is_file():
        marks = dict(
            (file, checksum)
            for checksum, file in (
                line.split(maxsplit=1)
                for line in (release / "SHA256SUMS").read_text().splitlines()
            )
        )
    elif (data_root / "SHA256SUMS").is_file():
        rel_prefix = release.resolve().relative_to(data_root.resolve()).as_posix() + "/"
        for line in (data_root / "SHA256SUMS").read_text().splitlines():
            checksum, file = line.split("  ", 1)
            if file.startswith(rel_prefix):
                marks[file[len(rel_prefix):]] = checksum
    path = release / name
    if name not in marks or digest(path) != marks[name]:
        raise ValueError(f"Source checksum differs for {path}")
    return pd.read_csv(path, dtype={"county": str}, float_precision="round_trip")


def county_points(release, tract_dir):
    """Pool the two evaluation directions within each county-event before taking square roots."""
    mse = read_release(release, "spatial_county_mse.csv")
    mse = mse.query("roster == 118 and scope == 'all'")
    fields = read_release(release, "trained_fields.csv")
    halves = mse.merge(
        fields[HALF_KEY + ["training_net", "odds_status"]],
        on=HALF_KEY,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not halves["_merge"].eq("both").all():
        raise ValueError("Scoring and training directions do not match")
    assert set(halves.training_half) == {0, 1}
    assert (
        np.isfinite(halves[["individual_odds", "mean_odds", "training_net"]])
        .all()
        .all()
    )
    assert (halves[["individual_odds", "mean_odds"]] >= 0).all().all()
    halves["boundary"] = halves.odds_status.ne("interior")
    groups = halves.groupby(KEY, sort=True)
    assert groups.size().eq(2).all()
    units = groups.agg(
        county_change=("training_net", "mean"),
        individual_mse=("individual_odds", "mean"),
        tract_mean_mse=("mean_odds", "mean"),
        boundary_directions=("boundary", "sum"),
    ).reset_index()
    units["county_decline_pp"] = -100 * units.pop("county_change")
    units["individual_rmse_pp"] = 100 * np.sqrt(units.pop("individual_mse"))
    units["tract_average_rmse_pp"] = 100 * np.sqrt(units.pop("tract_mean_mse"))
    units["rmse_gain_pp"] = units.tract_average_rmse_pp - units.individual_rmse_pp

    # The halves can cover different tracts. Count their union for bubble area.
    audit = read_release(release, "spatial_validation_by_unit.csv")
    half_counts = halves.set_index(HALF_KEY, verify_integrity=True).tract_directions
    counts = []
    nationwide = set()
    for row in audit.itertuples(index=False):
        source = tract_dir / row.event / f"{row.county}.parquet"
        if digest(source) != row.rows_sha:
            raise ValueError(f"Tract table differs from release: {source}")
        tracts = pd.read_parquet(source, columns=["training_half", "tract"])
        assert len(tracts) == row.tract_directions and not tracts.duplicated().any()
        assert tracts.tract.str.fullmatch(r"\d{11}").all()
        assert tracts.tract.str[:5].eq(row.county).all()
        for half in (0, 1):
            n = int(tracts.training_half.eq(half).sum())
            assert n == half_counts.loc[(row.physical_event, row.county, half)]
        keys = set(tracts.tract)
        nationwide.update(keys)
        counts.append((row.physical_event, row.county, len(keys)))
    assert len(nationwide) == 10728 and half_counts.sum() == 25577
    counts = pd.DataFrame(counts, columns=KEY + ["scored_tracts"])
    units = units.merge(counts, on=KEY, how="outer", validate="one_to_one")
    assert units.notna().all().all() and len(units) == 118
    assert units.physical_event.nunique() == 18 and units.county.nunique() == 103
    return units.sort_values(KEY, ignore_index=True)


def spline_basis(decline_pp, knots_pp):
    """Three-knot natural cubic spline with one nonlinear term and linear tails."""
    x = np.asarray(decline_pp, dtype=float) / 10
    left, middle, right = np.asarray(knots_pp) / 10

    def cube(knot):
        return np.maximum(x - knot, 0) ** 3

    bend = (
        cube(left)
        - (right - left) / (right - middle) * cube(middle)
        + (middle - left) / (right - middle) * cube(right)
    ) / (right - left) ** 2
    return np.column_stack([np.ones_like(x), x, bend])


def smooth_trend(points):
    """Fit equally weighted county-events and resample physical disasters in whole blocks."""
    x = points.county_decline_pp.to_numpy()
    y = points.rmse_gain_pp.to_numpy()
    knots = np.quantile(x, [0.10, 0.50, 0.90])
    if not np.all(np.diff(knots) > 0):
        raise ValueError("The predictor has insufficient variation for the spline")
    basis = spline_basis(x, knots)
    grid = np.unique(np.r_[np.linspace(x.min(), x.max(), 201), 0.0, 5.0, 15.0, 30.0])
    grid = grid[(grid >= x.min()) & (grid <= x.max())]
    prediction = spline_basis(grid, knots)
    beta, _, rank, _ = np.linalg.lstsq(basis, y, rcond=None)
    assert rank == 3

    events, event_index = np.unique(points.physical_event, return_inverse=True)
    sampled = np.random.default_rng(SEED).integers(
        len(events), size=(DRAWS, len(events))
    )
    coefficients, supports, correlations = [], [], []
    for draw in sampled:
        weights = np.bincount(draw, minlength=len(events))[event_index]
        take = weights > 0
        root_w = np.sqrt(weights[take])
        estimate, _, rank, _ = np.linalg.lstsq(
            basis[take] * root_w[:, None], y[take] * root_w, rcond=None
        )
        if rank < 3:
            continue
        coefficients.append(estimate)
        supports.append([x[take].min(), x[take].max()])
        centred_x = x - np.average(x, weights=weights)
        centred_y = y - np.average(y, weights=weights)
        correlations.append(
            np.sum(weights * centred_x * centred_y)
            / np.sqrt(np.sum(weights * centred_x**2) * np.sum(weights * centred_y**2))
        )

    if len(coefficients) < 0.95 * DRAWS:
        raise ValueError("Too few estimable whole-disaster bootstrap samples")
    coefficients = np.asarray(coefficients)
    supports = np.asarray(supports)
    low, high = np.quantile(coefficients @ prediction.T, [0.025, 0.975], axis=0)
    coverage = ((supports[:, :1] <= grid) & (grid <= supports[:, 1:])).mean(axis=0)
    # Whole-event uncertainty over the original observed range. Track the
    # fraction of resamples that have observations on both sides of each x.
    curve = pd.DataFrame(
        dict(
            county_decline_pp=grid,
            fitted_gain_pp=prediction @ beta,
            point_low=low,
            point_high=high,
            bootstrap_range_coverage=coverage,
        )
    )
    # A descriptive check of whether the gain increases faster over 15–30 pp
    # than over the equally wide 0–15 pp interval. Report per 10 pp of decline.
    bend = (
        np.array([1.0, -2.0, 1.0]) @ spline_basis([0.0, 15.0, 30.0], knots) * (10 / 15)
    )
    omitted = {
        event: float(np.corrcoef(x[event_index != i], y[event_index != i])[0, 1])
        for i, event in enumerate(events)
    }
    summary = dict(
        smoother="Unconstrained natural cubic spline, equal weight per county-event",
        knot_percentiles=[10, 50, 90],
        knots_pp=knots.tolist(),
        coefficients=beta.tolist(),
        draws=DRAWS,
        valid_draws=len(coefficients),
        seed=SEED,
        resampling_unit="physical disaster",
        interval="Pointwise whole-event bootstrap percentile 95% over the observed x range",
        range_spanned_by_at_least_95pct_of_resamples_pp=[
            float(grid[coverage >= 0.95].min()),
            float(grid[coverage >= 0.95].max()),
        ],
        pearson_r=float(np.corrcoef(x, y)[0, 1]),
        pearson_95=np.quantile(correlations, [0.025, 0.975]).tolist(),
        increase_in_slope_15_to_30_vs_0_to_15_pp_per_10pp=float(bend @ beta),
        increase_in_slope_95=np.quantile(coefficients @ bend, [0.025, 0.975]).tolist(),
        leave_one_disaster_out_r=omitted,
    )
    return curve, summary


def write_trend(release, out):
    points_path = out / "county_event_points.csv"
    points = pd.read_csv(
        points_path, dtype={"county": str}, float_precision="round_trip"
    )
    assert len(points) == len(points.drop_duplicates(KEY)) == 118
    assert not points.isna().any().any() and points.scored_tracts.gt(0).all()
    # Independently bind both axes to the local release.
    mse = read_release(release, "spatial_county_mse.csv").query(
        "roster==118 and scope=='all'"
    )
    by_unit = mse.groupby(KEY)[["mean_odds", "individual_odds"]].mean().sort_index()
    fields = read_release(release, "trained_fields.csv")
    declines = -100 * fields.groupby(KEY).training_net.mean().reindex(by_unit.index)
    view = points.set_index(KEY, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(view.index, by_unit.index)
    np.testing.assert_allclose(view.county_decline_pp, declines, atol=1e-12, rtol=0)
    gain = 100 * (np.sqrt(by_unit.mean_odds) - np.sqrt(by_unit.individual_odds))
    np.testing.assert_allclose(view.rmse_gain_pp, gain, atol=1e-12, rtol=0)
    paired = (
        read_release(release, "tract_paired_rmse.csv")
        .query(
            "roster==118 and weighting=='county' and first=='individual_odds' and second=='mean_odds'"
        )
        .set_index("scope", verify_integrity=True)
    )
    rmse = (
        read_release(release, "tract_model_rmse.csv")
        .query("roster==118 and weighting=='county' and scope=='finite_field'")
        .set_index("model", verify_integrity=True)
    )
    pooled = 100 * (
        np.sqrt(by_unit.mean_odds.mean()) - np.sqrt(by_unit.individual_odds.mean())
    )
    np.testing.assert_allclose(pooled, -paired.loc["all", "delta_pp"], atol=1e-11)
    moderate = points.county_decline_pp >= 5
    mild = points.loc[~moderate, "rmse_gain_pp"]
    curve, summary = smooth_trend(points)
    summary.update(
        physical_events=int(points.physical_event.nunique()),
        county_events=len(points),
        distinct_counties=int(points.county.nunique()),
        distinct_scored_tracts_in_cohort=10728,
        improved=int(points.rmse_gain_pp.gt(0).sum()),
        improved_ge5=int(points.loc[moderate, "rmse_gain_pp"].gt(0).sum()),
        units_ge5=int(moderate.sum()),
        units_lt5=int((~moderate).sum()),
        median_gain_lt5_pp=float(mild.median()),
        units_with_expansion=int(points.county_decline_pp.lt(0).sum()),
        observed_x_range_pp=[
            float(points.county_decline_pp.min()),
            float(points.county_decline_pp.max()),
        ],
        observed_y_range_pp=[
            float(points.rmse_gain_pp.min()),
            float(points.rmse_gain_pp.max()),
        ],
        mean_of_unit_gains_pp=float(points.rmse_gain_pp.mean()),
        pooled_all_gain_pp=float(pooled),
        pooled_strong_training_gain_pp=float(
            -paired.loc["strong_training", "delta_pp"]
        ),
        finite_directions=int(rmse.loc["individual_odds", "directions"]),
        finite_individual_rmse_pp=float(rmse.loc["individual_odds", "rmse_pp"]),
        finite_tract_average_rmse_pp=float(rmse.loc["mean_odds", "rmse_pp"]),
        finite_county_change_rmse_pp=float(rmse.loc["uniform", "rmse_pp"]),
        points_sha256=digest(points_path),
        release_inputs={
            n: digest(release / n)
            for n in [
                "spatial_county_mse.csv",
                "trained_fields.csv",
                "spatial_validation_by_unit.csv",
                "tract_model_rmse.csv",
                "tract_paired_rmse.csv",
            ]
        },
    )
    curve_file = out / "trend.csv"
    curve.to_csv(curve_file, index=False)
    summary["curve_sha256"] = digest(curve_file)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser(
        "points",
        help="Read frozen tract tables and export county-event aggregates to stdout",
    )
    p.add_argument("--release", required=True, type=Path)
    p.add_argument("--tract-dir", required=True, type=Path)
    s = sub.add_parser(
        "trend",
        help="Fit the curve and bootstrap from the deposited county-event table",
    )
    s.add_argument("--release", required=True, type=Path)
    s.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Directory containing county_event_points.csv",
    )
    args = parser.parse_args()
    if args.command == "points":
        county_points(args.release, args.tract_dir).to_csv(sys.stdout, index=False)
    else:
        write_trend(args.release, args.out)
