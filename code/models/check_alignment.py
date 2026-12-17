"""Direct event-index check using the original atlas and outage moments."""

from pathlib import Path

import numpy as np
import pandas as pd

import argparse
repo = Path(__file__).resolve().parents[2]
root = repo / "data/results"
_parser = argparse.ArgumentParser(description=__doc__)
_parser.add_argument("--bundle", type=Path, default=repo / "outputs/models/gradient_bridge")
_args, _ = _parser.parse_known_args()
bundle = _args.bundle if (_args.bundle / "alignment.csv").exists() else (root / "gradient_bridge_20261212")
output = pd.read_csv(bundle / "alignment.csv").query('model=="chi"')
primary = pd.read_csv(
    repo / "data/source_tables/multi_case_atlas_20261210/county_unit_acs_correlations.csv",
    dtype={"county": str},
    float_precision="round_trip",
)
mom = pd.read_csv(
    root / "within_tract_acs_20261205/acs_direction_moments.csv.gz",
    dtype={"county": str},
    float_precision="round_trip",
).query('panel=="all"')
events = sorted(primary.physical_event.unique())
indices = np.arange(18)
ids = np.vstack(
    (indices, np.random.default_rng(20261205).integers(18, size=(1999, 18)))
)


def matrix(tbl, cols, wt):
    group = tbl.groupby(["physical_event", "feature"])[cols]
    pooled = group.sum() if wt == "county" else group.mean()
    arr = pooled.reindex(
        pd.MultiIndex.from_product([events, sorted(primary.feature.unique())]),
        fill_value=0,
    ).to_numpy()
    draw = arr.reshape(18, 6, 3)[ids].sum(axis=1)
    with np.errstate(invalid="ignore"):
        return draw[:, :, 2] / np.sqrt(draw[:, :, 0] * draw[:, :, 1])


worst = 0.0
for wt in ("county", "event"):
    x = matrix(primary, ["xx", "yy_chi", "xy_chi"], wt)
    slopes = {}
    for key in (
        "all",
        "county_weak",
        "county_middle",
        "county_strong",
        "strong_minus_weak",
    ):
        ref = output[(output.weighting == wt) & (output.scope == key)].iloc[0]
        if key == "strong_minus_weak":
            samples = {"slope": slopes["county_strong"] - slopes["county_weak"]}
        else:
            sel = mom if key == "all" else mom[mom.county_tier == key.split("_")[-1]]
            sub = sel.groupby(["physical_event", "county", "feature"], as_index=False)[
                ["xx", "yy", "xy"]
            ].mean()
            y = matrix(sub, ["xx", "yy", "xy"], wt)
            slopes[key] = np.array(
                [
                    (
                        np.linalg.lstsq(v[:, None], a, rcond=None)[0][0]
                        if np.isfinite(a).all()
                        else np.nan
                    )
                    for v, a in zip(x, y)
                ]
            )
            cor = np.array(
                [
                    np.corrcoef(a, b)[0, 1] if np.isfinite(b).all() else np.nan
                    for a, b in zip(x, y)
                ]
            )
            samples = {"slope": slopes[key], "corr": cor}
        for label, z in samples.items():
            actual = np.r_[z[0], np.nanpercentile(z[1:], [2.5, 97.5])]
            oracle = ref[[label, label + "_lo", label + "_hi"]].to_numpy(float)
            assert np.sum(np.isfinite(z[1:])) == ref.valid_draws
            worst = max(worst, np.max(abs(actual - oracle)))
assert worst < 1e-10
print("Independent joint bootstrap validation", worst)
