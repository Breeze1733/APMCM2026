"""Estimate the initial CO2 rise with a one-knot hinge on the supplied nominal time axis."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SERIES = HERE.parent / "results/signals/series.csv"


def estimate(frame, xmax):
    x = frame.oxygen.to_numpy() - frame.oxygen.iloc[0]
    subset = frame[x <= xmax]
    t = subset.t.to_numpy()
    y = subset.co2.to_numpy()
    # At least 5 s on either side of the change point; timestamps are in seconds.
    best = None
    for k in t[(t >= 5) & (t <= t[-1] - 5)]:
        ramp = np.maximum(t-k, 0.)
        design = np.column_stack([np.ones(len(t)), ramp])
        base, slope = np.linalg.lstsq(design, y, rcond=None)[0]
        if base < 0:
            base, slope = 0., np.dot(ramp, y) / np.dot(ramp, ramp)
        if slope <= 0:
            continue
        mse = np.mean((y - base - slope*ramp)**2)
        if best is None or mse < best[0]:
            best = mse, k, base, slope
    mse, k, base, slope = best
    return dict(attachment=int(frame.attachment.iloc[0]), heat=frame.heat.iloc[0],
                max_oxygen_m3=xmax, end_s=t[-1], co2_break_s=k,
                baseline_m3_s=base, rise_m3_s2=slope, fit_rmse_m3_s=np.sqrt(mse))


def main():
    data = pd.read_csv(SERIES)
    result = pd.DataFrame([estimate(g, x) for _, g in data[data.segment==1].groupby("attachment")
                           for x in [200,250,300]])
    result.to_csv(HERE / "co2_onset_hinge.csv", index=False)
    print(result.pivot(index="attachment", columns="max_oxygen_m3", values="co2_break_s"))
    print(result[result.attachment!=5].groupby("max_oxygen_m3").co2_break_s.agg(["min","median","mean","max"]))


if __name__ == "__main__":
    main()
