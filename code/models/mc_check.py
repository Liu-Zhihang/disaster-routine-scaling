"""Check Monte Carlo precision of the six-feature simultaneous intervals."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from estimate import arguments, as_arrays, FEATURES, fit_directions, sha

def limits(point, draws):
    se=draws.std(axis=0,ddof=1)
    crit=np.quantile(np.max(np.abs((draws-point)/se),axis=1),.95)
    return np.column_stack((point-crit*se,point+crit*se))

def main():
    args=arguments(); out=args.out
    reg_path = out / "mc_check_registration.json"
    if not reg_path.exists():
        reg_path = Path(__file__).resolve().parents[2] / "data/results/continuous_event_strength_20261205/mc_check_registration.json"
    registration=json.loads(reg_path.read_text())
    assert sha(out/"continuous_trends.csv")==registration["primary_table_sha256"]
    nblocks, nper=registration["blocks"],registration["draws_per_block"]
    assert (nblocks,nper)==(50,1999)
    data=pd.read_csv(out/"event_direction_slopes.csv",float_precision="round_trip")
    events=sorted(data.physical_event.unique()); n=len(events)
    panels=["all","both80"]
    rng=np.random.default_rng(registration["seed"])
    tables={p:as_arrays(data,events,p) for p in panels}
    raw={p:[] for p in panels}; blocks={p:[] for p in panels}
    registered=pd.read_csv(out/"continuous_trends.csv",float_precision="round_trip").set_index(["panel","weighting","feature"])
    for _ in range(nblocks):
        ids=rng.integers(n,size=(nper,n))
        count=np.vstack([np.ones(n),np.stack([np.bincount(row,minlength=n) for row in ids])])
        for panel in panels:
            x,y,_=tables[panel]
            g=fit_directions(x,y,np.ones_like(y),count)[0].mean(1)
            raw[panel].append(g[1:]);blocks[panel].append(limits(g[0],g[1:]))
    records=[]
    for panel in panels:
        ref=registered.loc[[(panel,"event_equal",f) for f in FEATURES]]
        point=ref.trend.to_numpy()
        b=np.array(blocks[panel])
        all_ci=limits(point,np.vstack(raw[panel]))
        for j,f in enumerate(FEATURES):
            z=b[:,j,:]
            records.append(dict(panel=panel,feature=f,trend=point[j],registered_low=ref.iloc[j].sim_low,
                registered_high=ref.iloc[j].sim_high,pooled_low=all_ci[j,0],pooled_high=all_ci[j,1],
                block_lower_min=z[:,0].min(),block_lower_max=z[:,0].max(),
                block_upper_min=z[:,1].min(),block_upper_max=z[:,1].max(),
                blocks_excluding_zero=int(((z[:,0]>0)|(z[:,1]<0)).sum()),blocks=nblocks,
                pooled_draws=nblocks*nper,seed=registration["seed"]))
    pd.DataFrame(records).to_csv(out/"mc_check.csv",index=False)
    print("Monte Carlo diagnostic complete:",nblocks*nper,"paired draws.",flush=True)

if __name__=="__main__":
    main()
