"""Protocol 78. Paired, whole-event inference from aggregate county moments.

Run with the original 59, 72 and 74 releases alongside this directory.
Outputs contain only aggregate results, including one fold per physical event.
"""

from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd

from moments_schema import (
    BASE,
    COLUMNS,
    FEATURES,
    KEY,
    TARGETS,
    cov_name,
    read,
    sha,
    write_json,
)

REPO = Path(__file__).resolve().parents[2]
RELEASES = REPO / "data/results"
HERE = RELEASES / "gradient_bridge_20261212"
OLD = RELEASES / "continuous_118_20261203"
WITHIN = RELEASES / "within_tract_acs_20261205"
TRENDS = RELEASES / "continuous_event_strength_20261205"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from estimate import N_DRAWS, SEED, resamples, fit_directions

ACS = list(FEATURES)[:-1]
OUTCOMES = list(FEATURES)
SPLIT = KEY + ["training_half"]
CONTROL = ["mu", "quadratic"]
DRAW_COLUMNS = [cov_name(a, b) for i, a in enumerate(COLUMNS) for b in COLUMNS[i:]]
MODELS = {
    "mu": ["mu"],
    "quadratic": ["quadratic"],
    "mean_reference": ["mean_reference"],
    "E": ["E"],
    "chi": ["chi"],
    "mean_controls": CONTROL,
    "add_V": CONTROL + ["V"],
    "add_chi": CONTROL + ["chi"],
}
BASELINES = {
    "E": "quadratic",
    "chi": "mean_reference",
    "add_V": "mean_controls",
    "add_chi": "mean_controls",
}


def intervals(values):
    """Estimate and percentile limits, with max-t limits for each six-trait family."""
    valid = values[1:]
    valid = valid[np.isfinite(valid).all(axis=1)]
    assert len(valid) >= N_DRAWS * 0.95 and np.isfinite(values[0]).all()
    low, high = np.quantile(valid, [0.025, 0.975], axis=0)
    result = pd.DataFrame(
        dict(estimate=values[0], low=low, high=high, valid_draws=len(valid))
    )
    if values.shape[1] >= len(ACS):
        sd = valid[:, :6].std(axis=0, ddof=1)
        assert (sd > 0).all()
        critical = np.quantile(
            np.abs((valid[:, :6] - values[0, :6]) / sd).max(axis=1), 0.95
        )
        result.loc[:5, "sim_low"] = values[0, :6] - critical * sd
        result.loc[:5, "sim_high"] = values[0, :6] + critical * sd
    return result


def estimates(values, **metadata):
    return intervals(values).assign(feature=OUTCOMES[: values.shape[1]], **metadata)


def moments(frame, events, weight):
    """Return each event's contributions to centred cross-products."""
    # In a stratum, average the eligible passes within county before weighting.
    units = frame.groupby(KEY + ["feature"])[DRAW_COLUMNS].mean().reset_index()
    event_groups = units.groupby(["physical_event", "feature"])[DRAW_COLUMNS]
    total = event_groups.sum() if weight == "county" else event_groups.mean()
    full = pd.MultiIndex.from_product([events, OUTCOMES])
    array = (
        total.reindex(full, fill_value=0)
        .to_numpy()
        .reshape(len(events), len(OUTCOMES), -1)
    )
    cov_index = [[DRAW_COLUMNS.index(cov_name(i, j)) for j in COLUMNS] for i in COLUMNS]
    return array[:, :, cov_index]


def sum_events(components, count):
    return (count @ components.reshape(len(components), -1)).reshape(
        (len(count),) + components.shape[1:]
    )


def covariance(matrix, a, b):
    return matrix[..., COLUMNS.index(a), COLUMNS.index(b)]


def correlation(matrix, target):
    xy = covariance(matrix, "x", target)
    den = np.sqrt(covariance(matrix, "x", "x") * covariance(matrix, target, target))
    return np.divide(xy, den, out=np.full_like(xy, np.nan), where=den > 0)


def partial(matrix):
    """FWL residual correlation between V and x, adjusting for mu and mu(1-mu)."""
    cols = [COLUMNS.index(k) for k in CONTROL + ["V", "x"]]
    block = matrix[..., cols, :][..., cols]
    cross = block[..., :2, 2:]
    corrected = block[..., 2:, 2:] - cross.swapaxes(-1, -2) @ np.linalg.solve(
        block[..., :2, :2], cross
    )
    return corrected[..., 0, 1] / np.sqrt(corrected[..., 0, 0] * corrected[..., 1, 1])


def compare_baselines(matrix, weight):
    output = []
    for name in BASE:
        output.append(
            estimates(correlation(matrix, name), stat="r", model=name, weighting=weight)
        )
    output.append(
        estimates(partial(matrix), stat="partial_r", model="V", weighting=weight)
    )
    for a, b in (("E", "quadratic"), ("chi", "mean_reference")):
        output.append(
            estimates(
                correlation(matrix, a) - correlation(matrix, b),
                stat="delta_r",
                model=f"{a}_minus_{b}",
                weighting=weight,
            )
        )
    xy = covariance(matrix, "x", "E")
    with np.errstate(divide="ignore", invalid="ignore"):
        share = -covariance(matrix, "x", "V") / xy
    # Ratios are descriptive. A covariance near zero makes a ratio unstable.
    output.append(
        pd.DataFrame(
            dict(
                feature=OUTCOMES,
                stat="covariance_share",
                model="minus_V",
                estimate=share[0],
                weighting=weight,
            )
        )
    )
    return pd.concat(output, ignore_index=True)


def paired(values):
    return {
        **values,
        "observed_minus_individual": values["observed"] - values["individual"],
        "observed_minus_mean": values["observed"] - values["mean_odds"],
        "individual_minus_mean": values["individual"] - values["mean_odds"],
    }


def gradients(matrix, scope, weight):
    rows = []
    xvar = covariance(matrix, "x", "x")
    slopes = {}
    for model in TARGETS:
        xy = covariance(matrix, "x", model)
        slopes[model] = np.divide(
            xy, xvar, out=np.full_like(xy, np.nan), where=xvar > 0
        )
    correlations = {name: correlation(matrix, name) for name in TARGETS}
    for name, values in paired(correlations).items():
        rows.append(estimates(values, metric="r", model=name))
    for name, values in paired(slopes).items():
        rows.append(estimates(values, metric="slope", model=name))
    return pd.concat(rows, ignore_index=True).assign(scope=scope, weighting=weight)


def continuous_trends(frame, events, count):
    ordered = pd.MultiIndex.from_product([events, [0, 1], ACS])
    by = frame[frame.feature.isin(ACS)].groupby(
        ["physical_event", "training_half", "feature"]
    )

    def as_array(series):
        return series.reindex(ordered).to_numpy().reshape(len(events), 2, len(ACS))

    strength = as_array(by.event_pp.first()) / 10
    variance = as_array(by["x__x"].sum())
    output = []
    for weighting, weights in [
        ("event_equal", np.ones_like(variance)),
        ("within_county_variance", variance),
    ]:
        trends = {}
        for model in TARGETS:
            within = as_array(by[cov_name("x", model)].sum()) / variance
            slope, _ = fit_directions(strength, within, weights, count)
            trends[model] = slope.mean(axis=1)
        for model, values in paired(trends).items():
            output.append(estimates(values, model=model, weighting=weighting))
    return pd.concat(output, ignore_index=True)


def transfer(per_event, count, events, weight):
    """Fit on other events, score centred tract variation in the omitted event.

    All bootstrap copies of the omitted event are excluded from fitting.
    The held-out response enters only the evaluation loss.
    """
    totals = sum_events(per_event, count)
    summary, folds = [], []
    errors = {}
    for name, variables in MODELS.items():
        cols = [COLUMNS.index(k) for k in variables]
        xx = totals[..., cols, :][..., cols]
        xy = totals[..., cols, 0]
        heldout = []
        for i, event in enumerate(events):
            matrix = per_event[i]
            test_xx = matrix[:, cols, :][:, :, cols]
            test_xy = matrix[:, cols, 0]
            mass = count[:, i, None, None]
            train_xx = xx - mass[..., None] * test_xx
            train_xy = xy - mass * test_xy
            beta = np.linalg.solve(train_xx, train_xy[..., None])[..., 0]
            error = (
                matrix[:, 0, 0]
                - 2 * np.sum(beta * test_xy, axis=-1)
                + np.einsum("dfi,fij,dfj->df", beta, test_xx, beta)
            )
            assert np.isfinite(error).all() and (error > 0).all()
            heldout.append(error)
            folds.append(
                pd.DataFrame(
                    dict(
                        model=name,
                        weighting=weight,
                        physical_event=event,
                        feature=OUTCOMES,
                        loss_sum=error[0],
                        null_loss_sum=matrix[:, 0, 0],
                    )
                )
            )
        loss = np.einsum("edk,de->dk", np.stack(heldout), count)
        errors[name] = loss
        summary.append(
            estimates(
                1 - loss / totals[..., 0, 0],
                metric="centred_R2",
                model=name,
                weighting=weight,
            )
        )
    for model, baseline in BASELINES.items():
        gain = 100 * (1 - errors[model] / errors[baseline])
        row = estimates(
            gain,
            model=model,
            baseline=baseline,
            weighting=weight,
            metric="MSE_gain_pct",
        )
        summary.append(row)
    folds = pd.concat(folds, ignore_index=True)
    for name, baseline in BASELINES.items():
        a = folds.loc[folds.model.eq(name), "loss_sum"].to_numpy()
        b = folds.loc[folds.model.eq(baseline), "loss_sum"].to_numpy()
        folds.loc[folds.model.eq(name), "gain_pct"] = 100 * (1 - a / b)
    return pd.concat(summary, ignore_index=True), folds


def alignment(profiles, weight):
    """Joint event draws of the full baseline and each measured profile."""
    output = []

    def pair(v):
        return (v * v).sum(axis=1)

    for model in ("mu", "quadratic", "mean_reference", "E", "chi"):
        base = profiles[model]
        xc = base - base.mean(axis=1, keepdims=True)
        slopes = {}
        for scope in ("all", "county_weak", "county_middle", "county_strong"):
            value = profiles[scope]
            yc = value - value.mean(axis=1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                corr = (xc * yc).sum(axis=1) / np.sqrt(pair(xc) * pair(yc))
                slope = (base * value).sum(axis=1) / pair(base)
            slopes[scope] = slope
            row = dict(
                scope=scope,
                model=model,
                weighting=weight,
                signs=int((base[0] * value[0] > 0).sum()),
            )
            for label, z in [("corr", corr), ("slope", slope)]:
                summary = intervals(z[:, None]).iloc[0]
                row.update(
                    {
                        label: z[0],
                        label + "_lo": summary.low,
                        label + "_hi": summary.high,
                        "valid_draws": int(summary.valid_draws),
                    }
                )
            output.append(row)
        contrast = slopes["county_strong"] - slopes["county_weak"]
        limits = intervals(contrast[:, None]).iloc[0]
        output.append(
            dict(
                scope="strong_minus_weak",
                model=model,
                weighting=weight,
                slope=contrast[0],
                slope_lo=limits.low,
                slope_hi=limits.high,
                valid_draws=int(limits.valid_draws),
            )
        )
    return pd.DataFrame(output)


def check_match(left, right, key, pairs):
    assert not left.duplicated(key).any() and not right.duplicated(key).any()
    a, b = left.set_index(key), right.set_index(key)
    assert set(a.index) == set(b.index)
    errors = []
    for x, y in pairs:
        vals = a[x].to_numpy()
        ref = b.loc[a.index, y].to_numpy()
        np.testing.assert_allclose(vals, ref, atol=1e-10, rtol=0)
        errors.append(np.abs(vals - ref).max())
    return float(max(errors))


def verify(frame, tables):
    errors = {}
    ref = read(WITHIN / "acs_direction_moments.csv.gz").query("panel=='all'")
    errors["acs_moments"] = check_match(
        frame[frame.feature.isin(ACS)],
        ref,
        SPLIT + ["feature"],
        [
            ("x__x", "xx"),
            ("x__observed", "xy"),
            ("observed__observed", "yy"),
            ("ntract", "ntract"),
        ],
    )
    base = tables["baseline"].query(
        "stat=='r' and feature!='outage_pp' and model in ['mu','E','V','chi']"
    )
    ref = (
        read(OLD / "continuous_acs_profiles.csv")
        .query("roster==118")
        .rename(columns={"outcome": "model"})
    )
    errors["baseline_r"] = check_match(
        base, ref, ["weighting", "feature", "model"], [("estimate", "r")]
    )
    bridge = tables["gradients"].query(
        "model=='observed' and scope in ['all','decline','county_weak','county_middle','county_strong']"
    )
    ref = (
        read(WITHIN / "acs_estimates.csv")
        .query("panel=='all' and stat in ['r','slope']")
        .rename(columns={"stat": "metric"})
    )
    ref = ref[ref.scope.isin(bridge.scope)]
    errors["observed_gradients"] = check_match(
        bridge,
        ref,
        ["weighting", "feature", "scope", "metric"],
        [(k, k) for k in ("estimate", "sim_low", "sim_high")],
    )
    trends = tables["trends"].query("model=='observed'")
    ref = read(TRENDS / "continuous_trends.csv").query("panel=='all'")
    errors["event_trends"] = check_match(
        trends,
        ref,
        ["weighting", "feature"],
        [("estimate", "trend"), ("sim_low", "sim_low"), ("sim_high", "sim_high")],
    )
    hold = frame[frame.feature.eq("outage_pp")]
    ref = (
        read(OLD / "tract_model_rmse.csv")
        .query("roster==118 and scope=='all' and weighting=='county'")
        .set_index("model")
    )
    for model in ("individual", "mean_odds", "uniform"):
        gold = ref.loc["individual_odds" if model == "individual" else model, "rmse_pp"]
        error = abs(np.sqrt(hold[model + "_mse"].mean()) - gold)
        assert error < 1e-10, (model, error)
        errors[model + "_rmse"] = float(error)
    return errors


def analyse(out):
    data = read(HERE / "moments.csv.gz")
    inventory = read(HERE / "inventory.csv")
    assert len(inventory) == 118 and len(data) == 236 * 7
    assert not data.duplicated(SPLIT + ["feature"]).any()
    events = sorted(data.physical_event.unique())
    assert len(events) == 18
    count = resamples(len(events))
    strength = read(WITHIN / "strength_assignment.csv")
    frame = data.merge(
        strength[SPLIT + ["decline_pp", "event_pp", "county_tier", "odds_status"]],
        on=SPLIT,
        validate="many_to_one",
    )
    assert len(frame) == len(data)
    support = (
        frame[frame.feature.eq("household_income")]
        .groupby(KEY)
        .agg(avg=("decline_pp", "mean"), scored=("ntract", "mean"))
    )
    ids = support.loc[support.avg.ge(15) & support.scored.ge(20)].index
    assert len(ids) == 36
    scopes = {
        "all": frame,
        "decline": frame[frame.decline_pp.gt(0)],
        **{
            "county_" + level: frame[frame.county_tier.eq(level)]
            for level in ("weak", "middle", "strong")
        },
        "interior": frame[frame.odds_status.eq("interior")],
        "supported_15pp": frame.set_index(KEY).loc[ids].reset_index(),
    }
    coverage = []
    for name, subset in scopes.items():
        obs = subset[subset.feature.eq("outage_pp")]
        coverage.append(
            dict(
                scope=name,
                events=obs.physical_event.nunique(),
                units=obs.groupby(KEY).ngroups,
                passes=len(obs),
                tract_passes=obs.ntract.sum(),
            )
        )
    result = {
        "support": [pd.DataFrame(coverage)],
        "trends": [continuous_trends(frame, events, count)],
        "baseline": [],
        "gradients": [],
        "transfer": [],
        "folds": [],
        "alignment": [],
    }
    for weight in ("county", "event"):
        components = moments(frame, events, weight)
        total = sum_events(components, count)
        result["baseline"].append(compare_baselines(total, weight))
        tests, folds = transfer(components, count, events, weight)
        result["transfer"].append(tests)
        result["folds"].append(folds)
        profiles = {method: correlation(total[:, :6], method) for method in BASE}
        for name, subset in scopes.items():
            matrix = (
                total
                if name == "all"
                else sum_events(moments(subset, events, weight), count)
            )
            result["gradients"].append(gradients(matrix[:, :6], name, weight))
            profiles[name] = correlation(matrix[:, :6], "observed")
        result["alignment"].append(alignment(profiles, weight))
    tables = {k: pd.concat(v, ignore_index=True) for k, v in result.items()}
    errors = verify(frame, tables)
    out.mkdir(exist_ok=True, parents=True)
    (out / "metrics").mkdir(exist_ok=True)
    for k, v in tables.items():
        v.to_csv(out / (k + ".csv"), index=False)
    write_json(out / "validation.json", errors)
    selected = tables["gradients"].query(
        "scope=='all' and metric=='slope' and weighting=='county'"
    )
    write_json(
        out / "metrics/primary.json",
        dict(
            natural_gradients=json.loads(
                selected.to_json(orient="records", double_precision=14)
            ),
            partial=json.loads(
                tables["baseline"]
                .query("stat=='partial_r' and weighting=='county'")
                .to_json(orient="records", double_precision=14)
            ),
            transfer=json.loads(
                tables["transfer"]
                .query(
                    "model=='add_V' and metric=='MSE_gain_pct' and weighting=='county'"
                )
                .to_json(orient="records", double_precision=14)
            ),
        ),
    )
    inputs = [
        OLD / "continuous_acs_profiles.csv",
        OLD / "tract_model_rmse.csv",
        WITHIN / "strength_assignment.csv",
        WITHIN / "acs_direction_moments.csv.gz",
        WITHIN / "acs_estimates.csv",
        TRENDS / "continuous_trends.csv",
        HERE / "moments.csv.gz",
        HERE / "inventory.csv",
    ]
    write_json(
        out / "run_summary.json",
        dict(
            status="complete",
            protocol=78,
            seed=SEED,
            draws=N_DRAWS,
            unit="118 county events, 236 held-out splits, 25577 tract passes, 10728 tracts",
            analysis="Within-county split-centred moments. Folds exclude one physical event. Entire events resampled jointly including refits.",
            inputs={str(p.relative_to(RELEASES)): sha(p) for p in inputs},
            tables={name: len(frame) for name, frame in tables.items()},
        ),
    )
    print("Replayed observed estimates with max error", max(errors.values()))
    print(tables["support"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO / "outputs/models/gradient_bridge")
    analyse(parser.parse_args().out)
