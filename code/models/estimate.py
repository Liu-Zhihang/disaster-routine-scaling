"""Continuous event-level modification of held-out, within-county ACS slopes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["household_income", "home_work", "service_trades_production", "no_vehicle", "age_65", "density"]
PANELS = ["all", "both80", "matched_all"]
WEIGHTINGS = ["event_equal", "within_county_variance"]
KEY = ["physical_event", "event", "county", "training_half"]
N_DRAWS = 1999
SEED = 20261205
EXPECTED_MANIFEST = "5cad902113c83c52e2193cac0b2e42daae948a7736ccebcb215ee5cfadc5ecef"

def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[2]
    p.add_argument("--input", type=Path, default=repo / "data/results/within_tract_acs_20261205")
    p.add_argument("--out", type=Path, default=repo / "outputs/models/continuous_event_strength")
    return p.parse_args()

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

def read_event_data(source):
    used = ["strength_assignment.csv", "acs_direction_moments.csv.gz", "acs_estimates.csv"]
    data_root = Path(__file__).resolve().parents[2] / "data"
    master_manifest = data_root / "SHA256SUMS"
    marks = {}
    if (source / "SHA256SUMS").is_file():
        marks = {n: h for h, n in (s.split(maxsplit=1) for s in (source / "SHA256SUMS").read_text().splitlines())}
    elif master_manifest.is_file():
        rel_prefix = source.resolve().relative_to(data_root.resolve()).as_posix() + "/"
        for line in master_manifest.read_text().splitlines():
            h, n = line.split("  ", 1)
            if n.startswith(rel_prefix):
                marks[n[len(rel_prefix):]] = h
    for name in used:
        assert name in marks and sha(source / name) == marks[name], name
    opts = dict(dtype={"county":str}, float_precision="round_trip")
    strength = pd.read_csv(source/"strength_assignment.csv", **opts)
    moments = pd.read_csv(source/"acs_direction_moments.csv.gz", **opts)
    assert not strength.duplicated(KEY).any() and len(strength)==236
    assert not strength.duplicated(["physical_event","county","training_half"]).any()
    assert set(moments.panel)==set(PANELS) and set(moments.feature)==set(FEATURES)
    assert set(strength.training_half)=={0,1} and strength.county.str.fullmatch(r"\d{5}").all()
    assert not moments.duplicated(KEY+["panel","feature"]).any()
    assert (moments.groupby(["panel","feature"]).size()==236).all()
    joined = moments.merge(strength[KEY+["event_pp","training_net"]], on=KEY, validate="many_to_one", how="left")
    assert np.isfinite(joined[["xx","yy","xy","event_pp","training_net"]]).all().all()
    assert (joined.xx>0).all() and (joined.ntract>=2).all()
    np.testing.assert_allclose(joined.decline_pp, -100*joined.training_net, atol=1e-11)
    identity = ["physical_event","training_half"]
    event_mean = strength.groupby(identity).decline_pp.transform("mean")
    np.testing.assert_allclose(strength.event_pp,event_mean,rtol=0,atol=2e-12)
    group = identity+["panel","feature"]
    directions = joined.groupby(group,as_index=False).agg(
        contraction_pp=("event_pp","first"), n_counties=("county","nunique"), tract_directions=("ntract","sum"),
        within_xx=("xx","sum"),within_xy=("xy","sum"))
    directions["heldout_slope"] = directions.within_xy / directions.within_xx
    assert len(directions)==18*2*3*6
    files = {name:marks[name] for name in used}
    return directions, dict(manifest_sha256=EXPECTED_MANIFEST, files=files)

def as_arrays(directions, events, panel):
    key = pd.MultiIndex.from_product([events,[0,1],FEATURES], names=["physical_event","training_half","feature"])
    s = directions[directions.panel.eq(panel)].set_index(key.names).loc[key]
    def array(name):
        v = s[name].to_numpy(float).reshape(len(events),2,len(FEATURES))
        assert np.isfinite(v).all()
        return v
    return array("contraction_pp")/10, array("heldout_slope"), array("within_xx")

def resamples(n):
    rng = np.random.default_rng(SEED)
    ids = rng.integers(n,size=(N_DRAWS,n))
    return np.vstack([np.ones(n), np.array([np.bincount(row,minlength=n) for row in ids])])

def fit_directions(x, y, w, multiplicity):
    """Separate regressions keep each training strength paired with its held-out response."""
    def total(v):
        size = (len(multiplicity),)+v.shape[1:]
        return (multiplicity @ v.reshape(len(x),-1)).reshape(size)
    mass = total(w)
    mean_x = total(w*x)/mass
    mean_y = total(w*y)/mass
    cross = total(w*x*y)/mass - mean_x*mean_y
    spread = total(w*x*x)/mass - mean_x**2
    if not np.all(spread>1e-12):
        raise ValueError("Insufficient event strength variation in a resample")
    slope = cross/spread
    return slope, mean_y - slope*mean_x

def with_intervals(gamma):
    b = gamma[1:]
    assert b.shape==(N_DRAWS,len(FEATURES)) and np.isfinite(gamma).all()
    low,high=np.quantile(b,[.025,.975],axis=0)
    sd=b.std(axis=0,ddof=1)
    assert (sd>0).all()
    critical=np.quantile(np.max(np.abs((b-gamma[0])/sd),axis=1),.95)
    return pd.DataFrame(dict(feature=FEATURES,trend=gamma[0],point_low=low,point_high=high,
                        sim_low=gamma[0]-critical*sd,sim_high=gamma[0]+critical*sd,valid_draws=len(b)))

def summarize(directions):
    events=sorted(directions.physical_event.unique())
    arrays={p:as_arrays(directions,events,p) for p in PANELS}
    trends=[]; omitted=[]; visible=[]
    for deletion in [None]+events:
        keep=np.array([ev!=deletion for ev in events])
        count=resamples(int(keep.sum()))
        paired={}
        for panel,(x,y,var_x) in arrays.items():
            for mode in WEIGHTINGS:
                w=np.ones_like(var_x) if mode=="event_equal" else var_x
                gamma,alpha=fit_directions(x[keep],y[keep],w[keep],count)
                mean_gamma=gamma.mean(axis=1)
                d=with_intervals(mean_gamma).assign(panel=panel,weighting=mode,events=int(keep.sum()),
                       intercept=alpha[0].mean(axis=0), trend_h0=gamma[0,0],trend_h1=gamma[0,1])
                if deletion is None:
                    trends.append(d)
                    paired[panel,mode]=mean_gamma
                else:
                    omitted.append(d.assign(omitted_event=deletion))
        if deletion is None:
            for mode in WEIGHTINGS:
                diff=paired["both80",mode]-paired["matched_all",mode]
                visible.append(with_intervals(diff).assign(weighting=mode,events=len(events),
                             comparison="both80_minus_matched_all"))
    return pd.concat(trends,ignore_index=True),pd.concat(omitted,ignore_index=True),pd.concat(visible,ignore_index=True)

def main():
    args=arguments(); out=args.out
    out.mkdir(exist_ok=True,parents=True)
    (out/"metrics").mkdir(exist_ok=True)
    directions,bindings=read_event_data(args.input)
    directions.to_csv(out/"event_direction_slopes.csv",index=False)
    points=directions.groupby(["physical_event","panel","feature"],as_index=False).agg(
        contraction_pp=("contraction_pp","mean"),heldout_slope=("heldout_slope","mean"),
        n_counties=("n_counties","first"),tract_directions=("tract_directions","sum"))
    points.to_csv(out/"event_points.csv",index=False)
    main_table,leave_one,paired=summarize(directions)
    main_table.to_csv(out/"continuous_trends.csv",index=False)
    leave_one.to_csv(out/"leave_one_event_out.csv",index=False)
    paired.to_csv(out/"paired_visibility_trends.csv",index=False)
    influence=[]
    for (p,w,f),g in leave_one.groupby(["panel","weighting","feature"]):
        original=main_table[(main_table.panel==p)&(main_table.weighting==w)&(main_table.feature==f)].iloc[0]
        k=(g.trend-original.trend).abs().idxmax()
        influence.append(dict(panel=p,weighting=w,feature=f,trend=original.trend,
            minimum=g.trend.min(),minimum_omit=g.loc[g.trend.idxmin(),"omitted_event"],
            maximum=g.trend.max(),maximum_omit=g.loc[g.trend.idxmax(),"omitted_event"],
            largest_change_omit=g.loc[k,"omitted_event"],same_sign=int((g.trend*original.trend>0).sum()),
            sim_excludes_zero=int(((g.sim_low>0)|(g.sim_high<0)).sum()),deletions=len(g)))
    pd.DataFrame(influence).to_csv(out/"influence_summary.csv",index=False)
    save_json(out/"input_bindings.json",bindings)
    primary=main_table[(main_table.weighting=="event_equal") & main_table.panel.isin(["all","both80"])]
    save_json(out/"metrics"/"primary.json",dict(physical_events=18,county_events=118,directions=236,draws=N_DRAWS,seed=SEED,
        estimand="change in within-county ACS slope per +10 pp event contraction, arithmetic mean of cross-fitted directional trends",
        estimates=json.loads(primary.to_json(orient="records",double_precision=13))))
    print("Continuous fits complete:",len(directions),"event-direction-feature-panel slopes;",len(leave_one),"deletion estimates",flush=True)

if __name__=="__main__":
    main()
