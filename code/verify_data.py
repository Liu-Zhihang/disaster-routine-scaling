"""Verify cryptographic checksums and key statistical identities of all aggregate data."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
SOURCE_TABLES = DATA / "source_tables"
RESULTS = DATA / "results"

sys.path.insert(0, str(REPO / "code/figures"))
import framework


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def verify_checksums() -> int:
    manifest = DATA / "SHA256SUMS"
    lines = [l.strip() for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    checked = 0
    for line in lines:
        expected, rel = line.split("  ", 1)
        fp = DATA / rel
        assert fp.is_file(), f"Missing data file: {rel}"
        actual = digest(fp)
        assert actual == expected, f"Checksum mismatch for {rel}: {actual} != {expected}"
        checked += 1
    return checked


def verify_identities() -> None:
    # 1. Cohort footprint & map consistency
    fw_dir = SOURCE_TABLES / "framework_fig1_20261206"
    geography = json.loads((fw_dir / "map_sources.json").read_text(encoding="utf-8"))
    for rel, expected in geography["inputs"].items():
        assert digest(REPO / rel) == expected, rel
    for name, expected in geography["render_inputs"].items():
        assert digest(fw_dir / name) == expected, name

    map_table = pd.read_csv(
        fw_dir / "county_event_map.csv", dtype={"county": str, "state_fips": str}
    )
    key = ["physical_event", "event", "county"]
    mapped = map_table.set_index(key, verify_integrity=True).sort_index()
    roster = pd.read_csv(
        RESULTS / "continuous_118_20261203/amplitude_roster.csv",
        dtype={"county": str},
    ).set_index(key, verify_integrity=True).sort_index()
    pd.testing.assert_series_equal(mapped.records, roster.n0 + roster.n1, check_names=False)
    assert len(mapped) == 118 and map_table.county.nunique() == 103
    assert map_table.physical_event.nunique() == 18 and map_table.state_fips.nunique() == 16
    assert map_table.records.sum() == 975_092 and geography["cohort"]["census_tracts"] == 10_728

    # 2. Exact threshold-choice model identities (Fig. 1 & Fig. 2)
    reference = framework.TYPICAL_RATES[1]
    declines = [rule[0] for rule in framework.response_curves(reference)]
    np.testing.assert_allclose(declines, declines[0], rtol=0, atol=1e-12)
    averages, fluctuations, responses = [], [], []
    for _, _, probabilities, _ in framework.COMMUNITIES:
        averages.append(probabilities.mean())
        fluctuations.append(np.mean(probabilities * (1 - probabilities)))
        responses.append(framework.decline(probabilities).mean() * 100)
    np.testing.assert_allclose(averages, [0.60, 0.60], rtol=0, atol=1e-12)
    np.testing.assert_allclose(fluctuations, [0.240, 0.105], rtol=0, atol=1e-12)
    np.testing.assert_allclose(responses, [24.4, 11.5], rtol=0, atol=0.05)

    # 3. Five-group & within-tract fixed-effect inverted-U contrasts (Fig. 3, Table S2)
    cur = SOURCE_TABLES / "continuous_118_figures_20261203"
    curves = pd.read_csv(cur / "five_band_curves.csv", float_precision="round_trip").query(
        "roster==118 and weighting=='county'"
    )
    contrast = pd.read_csv(
        cur / "conditional_and_marginal_contrasts.csv", float_precision="round_trip"
    ).query("roster==118 and statistic=='middle_minus_high'")
    actual = curves.pivot(index="series", columns="statistic", values="estimate_pp")
    refs = contrast.query("weighting=='county'").set_index("series").loc[actual.index]
    np.testing.assert_allclose(actual.band3 - actual.band5, refs.estimate_pp, atol=1e-12)
    observed = contrast.query("series in ['observed','conditional']")
    assert len(observed) == 4 and min(observed.low_pp) > 0
    event_dir = pd.read_csv(cur / "event_directions.csv", float_precision="round_trip").query(
        "roster==118"
    )
    assert len(event_dir) == 18 and event_dir.units.sum() == 118
    assert event_dir.middle_minus_high_pp.gt(0).sum() == 13

    within = RESULTS / "within_tract_acs_20261205"
    shapes = pd.read_csv(within / "shape_estimates.csv", float_precision="round_trip")
    h = shapes.query("metric=='marginal' and weighting=='county'").set_index("quantity")
    assert h.events.eq(18).all() and h.units.eq(118).all()
    np.testing.assert_allclose(
        h.loc[["mid_high", "mid_low", "pair_mid_high", "pair_mid_low"], "estimate"],
        [4.28, 7.90, 4.22, 7.92],
        atol=0.005,
        rtol=0,
    )
    np.testing.assert_allclose(
        h.loc["b3", "estimate"] - h.loc["b1", "estimate"], h.loc["mid_low", "estimate"]
    )
    events_wt = pd.read_csv(within / "shape_events.csv", float_precision="round_trip").query(
        "metric=='marginal' and quantity=='mid_high'"
    )
    assert events_wt.physical_event.nunique() == 18 and (events_wt.estimate > 0).sum() == 14

    # 4. Tract prediction error & decomposition identities (Fig. 4, Tables S4 & S7)
    model = pd.read_csv(cur / "tract_model_rmse.csv", float_precision="round_trip").query(
        "roster==118 and weighting=='county'"
    )
    pairs = pd.read_csv(cur / "tract_paired_rmse.csv", float_precision="round_trip").query(
        "roster==118 and weighting=='county' and first=='individual_odds'"
    )
    for scope, g in model.groupby("scope"):
        errs = g.set_index("model").rmse_pp
        for v in pairs[pairs.scope.eq(scope)].itertuples():
            np.testing.assert_allclose(errs[v.first] - errs[v.second], v.delta_pp, atol=1e-12)
    assert model.query("scope=='all'").tracts.eq(10728).all()
    assert model.query("scope=='all'").tract_directions.eq(25577).all()
    assert model.query("scope=='finite_field'").directions.eq(228).all()

    acs = pd.read_csv(cur / "continuous_acs_profiles.csv", float_precision="round_trip").query(
        "roster==118 and weighting=='county'"
    )
    assert len(acs) == 24 and not acs.duplicated(["feature", "outcome"]).any()
    assert (acs.simultaneous_low * acs.simultaneous_high < 0).sum() == 10

    harris = pd.read_csv(cur / "harris_continuous_map.csv", dtype={"tract": str})
    baseline = pd.read_csv(
        SOURCE_TABLES / "tract_acs_20261203/main_case_map.csv", dtype={"tract": str}
    )
    assert len(set(harris.tract)) == 467 and set(harris.tract) == set(baseline.tract)
    np.testing.assert_allclose(harris.E + harris.V, harris.mu * (1 - harris.mu), rtol=0, atol=1e-12)

    # 5. Socioeconomic divides & continuous event-strength trend identities (Fig. 5, ED Fig. 4, Table S8)
    cross = pd.read_csv(within / "acs_estimates.csv", float_precision="round_trip").query(
        "scope=='all' and weighting=='county' and stat=='r'"
    )
    for panel in ("all", "both80"):
        q = cross[cross.panel.eq(panel)]
        assert len(q) == 6 and set(q.loc[q.sim_low * q.sim_high > 0, "feature"]) == {
            "household_income",
            "service_trades_production",
            "no_vehicle",
        }

    continuous = RESULTS / "continuous_event_strength_20261205"
    directions = pd.read_csv(
        continuous / "event_direction_slopes.csv", float_precision="round_trip"
    )
    points = pd.read_csv(continuous / "event_points.csv", float_precision="round_trip").set_index(
        ["physical_event", "panel", "feature"], verify_integrity=True
    )
    centroids = directions.groupby(["physical_event", "panel", "feature"])[
        ["contraction_pp", "heldout_slope"]
    ].mean()
    np.testing.assert_allclose(points.loc[centroids.index, centroids.columns], centroids, atol=1e-10)
    fits = pd.read_csv(continuous / "continuous_trends.csv", float_precision="round_trip").query(
        "weighting=='event_equal'"
    ).set_index(["panel", "feature"], verify_integrity=True)
    for key_pf, g in directions[directions.panel.isin(["all", "both80"])].groupby(
        ["panel", "feature"]
    ):
        halves = []
        for _, d in g.groupby("training_half"):
            assert len(d) == d.physical_event.nunique() == 18
            halves.append(np.polyfit(d.contraction_pp / 10, d.heldout_slope, 1))
        np.testing.assert_allclose(
            np.mean(halves, axis=0),
            fits.loc[key_pf, ["trend", "intercept"]].to_numpy(float),
            atol=1e-10,
            rtol=0,
        )


def main():
    n = verify_checksums()
    verify_identities()
    print(f"Verified {n} aggregate data files (SHA-256) and all core statistical identities.")


if __name__ == "__main__":
    main()
