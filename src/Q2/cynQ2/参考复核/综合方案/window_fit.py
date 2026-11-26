"""Estimate flow-conditioned apparent delays. All windows are from a known single segment."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from window_lag_check import DT, scan

BINS = [0, 4, 4.5, 5, 5.5, 6, np.inf]
MODELS = ("constant", "K/q", "a+b/q_nonnegative", "a+b/q_free_slope")


def window_data(series):
    records = []
    for heat, frame in series[series.segment == 1].groupby("attachment"):
        q = frame.q.to_numpy()
        for seconds in (150, 250):
            n = round(seconds/DT) + 1
            for gas in ("co2", "co"):
                for time, lag, peak_r in scan(q, frame[gas].to_numpy(), seconds):
                    i = round(time/DT)
                    records.append(dict(attachment=heat, species=gas, width_s=seconds,
                                        start_s=time, mean_q=q[i:i+n].mean(),
                                        lag_s=lag, max_signed_r=peak_r))
    return pd.DataFrame(records)


def heat_weights(frame):
    return (1 / frame.groupby("attachment")["attachment"].transform("size")).to_numpy()


def fit(frame, model):
    q = frame.mean_q.to_numpy()
    y = frame.lag_s.to_numpy()
    x = np.column_stack([np.ones(len(y)), 1/q])
    eye = np.eye(len(y))
    constraints = np.vstack([np.column_stack([x, -eye]), np.column_stack([-x, -eye])])
    bounds = {"constant": [(0,90),(0,0)], "K/q": [(0,0),(0,None)],
              "a+b/q_nonnegative": [(0,None),(0,None)],
              "a+b/q_free_slope": [(None,None),(None,None)]}[model]
    result = linprog(np.r_[0., 0., heat_weights(frame)], A_ub=constraints,
                     b_ub=np.r_[y,-y], bounds=bounds+[(0,None)]*len(y),method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x[:2]


def summarize(frame):
    rows = []
    for i, j in zip(BINS[:-1],BINS[1:]):
        group = frame[frame.mean_q.between(i,j, inclusive="left")]
        med = group.groupby("attachment").agg(q=("mean_q","median"), lag=("lag_s","median"),
                                               r=("max_signed_r","median"))
        rows.append(dict(q_lower=i,q_upper=j,windows=len(group),heats=len(med),
                         typical_q=med.q.median(),min_q=group.mean_q.min(),max_q=group.mean_q.max(),
                         heat_median_lag_s=med.lag.median(),heat_medians_p25_s=med.lag.quantile(.25),
                         heat_medians_p75_s=med.lag.quantile(.75),typical_peak_r=med.r.median(),
                         attachment_ids=" ".join(str(int(a)) for a in med.index)))
    return rows


def main():
    windows = window_data(pd.read_csv(HERE.parents[1]/"results/signals/series.csv"))
    windows.to_csv(HERE/"window_events.csv",index=False)
    bybin, folds, models = [], [], []
    for (gas,width), f in windows.groupby(["species","width_s"]):
        for cohort, df in [("all",f),("without_heat5",f[f.attachment!=5]),
                            ("interior_peak",f[f.lag_s.between(.5,89.5)])]:
            key = dict(species=gas,width_s=width,cohort=cohort)
            bybin.extend(({**key,**rec} for rec in summarize(df)))
            for model in MODELS:
                a, b = fit(df, model)
                fold_errors = []
                fold_medians = []
                for heat in df.attachment.unique():
                    train = df[df.attachment!=heat]
                    test = df[df.attachment==heat]
                    aa, bb = fit(train, model)
                    # Candidate peak search lies in [0,90]. Outside-domain model
                    # predictions use the closest admissible search endpoint.
                    predicted = np.clip(aa+bb/test.mean_q,0,90)
                    err = (predicted-test.lag_s).abs()
                    folds.append(dict(**key,model=model,heldout=heat,a_fit=aa,b_fit=bb,
                                      windows=len(test),mae_s=err.mean(),median_ae_s=err.median()))
                    fold_errors.append(err.mean())
                    fold_medians.append(err.median())
                models.append(dict(**key,model=model,a_fit_all=a,b_fit_all=b,
                                   loho_mean_heat_mae_s=np.mean(fold_errors),
                                   loho_median_heat_mae_s=np.median(fold_errors),
                                   loho_median_heat_median_ae_s=np.median(fold_medians),
                                   heats=df.attachment.nunique(),windows=len(df)))
    for name, data in [("bins",bybin),("folds",folds),("models",models)]:
        pd.DataFrame(data).to_csv(HERE/f"window_{name}.csv",index=False)
    table = pd.DataFrame(models)
    primary = table[(table.width_s == 150) & (table.cohort == "all") & (table.model == "K/q")]
    flow = np.array([4.0, 4.8, 5.5])
    scenarios = pd.DataFrame({"window_mean_oxygen_m3_s": flow})
    for row in primary.itertuples():
        scenarios[row.species + "_conditional_delay_s"] = row.b_fit_all / flow
    scenarios.to_csv(HERE / "window_flow_answer.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
