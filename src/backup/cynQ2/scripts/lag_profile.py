"""Independent, unconstrained signed-lag scan for main-segment gas fluctuations.

The response rows are identical at every candidate lag. A source-rate group's
deviations are tested on their own; effects from different groups need not add.
The optional lag range [-60,90] s brackets a negative-time placebo and the
practically relevant range of rapid fluctuations, not all possible lags.
"""
import numpy as np
import pandas as pd

from lag import DT, FLOW_EDGES, GASES, OUT, ROOT, filtered


def make_moments(frames, gas, lo, hi, lags):
    """Sufficient statistics for no-intercept regression by oxygen stage.

    Statistics are divided by the number of response times in each heat so that
    no heat dominates simply because its recording is longer.
    """
    items = []
    for number, f in frames.items():
        t = f.t.to_numpy()
        rec = np.flatnonzero((t >= t[0]+80+lags.max()) & (t <= t[-1]-80+lags.min()))
        q = f.q.to_numpy()
        mask = (q >= lo) & (q < hi) & (q > 0)
        x = filtered(q)*mask
        receiver = filtered(f[gas].to_numpy())[rec]
        stage = np.digitize(f.oxygen.to_numpy()[rec],[700,2100])
        lag_indices = rec[:,None]-(lags/DT).astype(int)[None,:]
        X = x[lag_indices]
        n = len(rec)
        power = np.array([np.sum(X[stage==s]**2,axis=0)/n for s in (0,1,2)]).T
        cross = np.array([np.sum(X[stage==s]*receiver[stage==s,None],axis=0)/n for s in (0,1,2)]).T
        items.append(dict(number=number, power=power, cross=cross, y2=np.mean(receiver**2),
                          n=n, active=(mask[lag_indices]).sum(axis=0)))
    return items


def scan(items,lags,k,gas):
    rows = []
    profile = []
    for cohort in ("all","exclude_5"):
        heats = [d for d in items if cohort == "all" or d["number"] != 5]
        for heldout in heats:
            train = [d for d in heats if d["number"]!=heldout["number"]]
            p = sum(d["power"] for d in train)
            c = sum(d["cross"] for d in train)
            b = np.divide(c,p,out=np.zeros_like(c),where=p>1e-8)
            pred_err = np.array([d["y2"]+np.sum(d["power"]*b*b-2*d["cross"]*b,axis=1)
                                 for d in train])
            loss = pred_err.mean(axis=0)
            err = heldout["y2"]+np.sum(heldout["power"]*b*b-2*heldout["cross"]*b,axis=1)
            for domain, eligible in (("positive_or_zero",lags>=0),("negative_control",lags<0)):
                where = np.flatnonzero(eligible)
                optimal = where[np.argmin(loss[where])]
                identified = np.ptp(loss[where]) > 1e-10
                rows.append(dict(gas=gas,cohort=cohort,source_bin=k+1,heldout=heldout["number"],
                                 search=domain,best_training_lag_s=lags[optimal] if identified else np.nan,
                                 test_mse=err[optimal],test_null_mse=heldout["y2"],
                                 test_fraction_mse_saved=1-err[optimal]/heldout["y2"],
                                 test_source_active_rows=heldout["active"][optimal],
                                 test_receiver_rows=heldout["n"]))
            for j,lag in enumerate(lags):
                profile.append(dict(gas=gas,cohort=cohort,source_bin=k+1,heldout=heldout["number"],
                                    candidate_lag_s=lag,n_active=heldout["active"][j],
                                    test_fraction_mse_saved=1-err[j]/heldout["y2"]))
    return rows,profile


def main():
    data = pd.read_csv(ROOT/"results"/"signals"/"series.csv")
    frames = {i:f[f.segment==1].copy() for i,f in data.groupby("attachment")}
    lags = np.arange(-60,91,5)
    rows, profiles = [],[]
    for k,(lo,hi) in enumerate(zip(FLOW_EDGES[:-1],FLOW_EDGES[1:])):
        for gas in GASES:
            outcomes, points = scan(make_moments(frames,gas,lo,hi,lags),lags,k,gas)
            rows.extend(outcomes)
            profiles.extend(points)
    folds=pd.DataFrame(rows)
    folds.to_csv(OUT/"signed_lag_folds.csv",index=False)
    fields=["gas","cohort","source_bin","search"]
    (folds.groupby(fields).agg(
        min_fit_lag_s=("best_training_lag_s","min"),
        median_fit_lag_s=("best_training_lag_s","median"),
        max_fit_lag_s=("best_training_lag_s","max"),
        mean_heat_test_mse_fraction_saved=("test_fraction_mse_saved","mean"),
        heats_with_20_or_more_active_rows=("test_source_active_rows",lambda a: int((a>=20).sum())),
        active_rows=("test_source_active_rows","sum")
    ).reset_index().to_csv(OUT/"signed_lag_summary.csv",index=False))
    pd.DataFrame(profiles).groupby(["gas","cohort","source_bin","candidate_lag_s"]).agg(
        heldout_mse_fraction_saved=("test_fraction_mse_saved","mean"),
        total_active_rows=("n_active","sum")
    ).reset_index().to_csv(OUT/"signed_lag_profile.csv",index=False)


if __name__ == "__main__":
    main()
