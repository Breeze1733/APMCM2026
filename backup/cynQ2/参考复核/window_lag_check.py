"""Independent check of 38 s using local, signed, linearly detrended correlation.

Run: python window_lag_check.py. Input: ../results/signals/series.csv.
Source windows span W seconds (both endpoints included), and start every 30 s.
The same source samples enter every nonnegative lag from 0 to 90 s (step .5 s).
The target window shifts in full. Both signals are locally linearly detrended,
then Pearson correlation is maximized, keeping its sign; ties use the first lag.
"""
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DT = .5
LAGS = np.arange(181)*DT


def scan(q, y, seconds):
    n = round(seconds/DT)+1
    axis = np.arange(n)-(n-1)/2
    axis_ss = axis@axis
    windows = []
    for start in range(0, len(q)-n-len(LAGS)+2, round(30/DT)):
        x = q[start:start+n]
        x = x-x.mean()-(x@axis)/axis_ss*axis
        block = y[start:start+n+len(LAGS)-1]
        # OLS residual power for each receiver window, removing mean and slope.
        sums = np.correlate(block, np.ones(n))
        sums_sq = np.correlate(block*block, np.ones(n))
        power = sums_sq-sums*sums/n-np.correlate(block,axis)**2/axis_ss
        denominator = np.sqrt(np.maximum(0,power)*(x@x))
        scores = np.divide(np.correlate(block,x),denominator,
                           out=np.full(len(LAGS),np.nan),where=denominator>1e-9)
        if np.isfinite(scores).any():
            k=np.nanargmax(scores)
            windows.append((start*DT,LAGS[k],scores[k]))
    return windows


def summarize(events, group):
    h = events.groupby("attachment")
    # Percentiles of equally-weighted heat medians describe across-heat spread.
    heat_medians = h.lag.median()
    return dict(
        group=group,heats=len(heat_medians),windows=len(events),
        median_of_heat_medians_s=heat_medians.median(),
        heat_medians_q25_s=heat_medians.quantile(.25),
        heat_medians_q75_s=heat_medians.quantile(.75),
        heat_medians_min_s=heat_medians.min(),heat_medians_max_s=heat_medians.max(),
        median_within_heat_q25_s=h.lag.quantile(.25).median(),
        median_within_heat_q75_s=h.lag.quantile(.75).median(),
        mean_heat_fraction_lag_0=h.lag.apply(lambda v: (v==0).mean()).mean(),
        mean_heat_fraction_lag_90=h.lag.apply(lambda v: (v==90).mean()).mean(),
        mean_heat_fraction_either_boundary=h.lag.apply(lambda v: v.isin((0,90)).mean()).mean(),
        mean_heat_fraction_34_5_to_39_5=h.lag.apply(lambda v: v.between(34.5,39.5).mean()).mean(),
        median_heat_median_peak_r=h.r.median().median(),
    )


def main():
    table = pd.read_csv(HERE.parent/"results"/"signals"/"series.csv")
    events = []
    for a,frame in table[table.segment==1].groupby("attachment"):
        for width in (150,250,400):
            for gas in ("co2","co"):
                events.extend((gas,width,a,t,lag,r) for t,lag,r in
                              scan(frame.q.to_numpy(),frame[gas].to_numpy(),width))
    windows = pd.DataFrame(events,columns=["gas","window_s","attachment","t","lag","r"])
    out = []
    for (gas,width),w in windows.groupby(["gas","window_s"]):
        groups = [("all_available",w),("exclude_5",w[w.attachment!=5])]
        groups.extend((f"heat_{a:02}",h) for a,h in w.groupby("attachment"))
        for group,view in groups:
            out.append(dict(gas=gas,window_s=width,**summarize(view,group)))
    pd.DataFrame(out).to_csv(HERE/"window_lag_check.csv",index=False,float_format="%.6f")


if __name__ == "__main__":
    main()
