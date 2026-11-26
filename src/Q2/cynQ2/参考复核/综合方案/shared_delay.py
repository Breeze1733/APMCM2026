"""Heat-balanced shared-delay models for two gas channels on the same sampling path.

Each heat has unit total weight and divides it equally across gas channels.
The labels are local CCF peak positions; no tracer timing is available.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def weighted_median_interval(values, weights):
    order = np.argsort(values)
    x, mass = np.array(values)[order], np.array(weights)[order]
    cdf = np.cumsum(mass) / mass.sum()
    # Use the midpoint if the absolute-deviation objective has multiple minimizers.
    lo = np.searchsorted(cdf, 0.5 - 1e-12)
    hi = np.searchsorted(cdf, 0.5 + 1e-12)
    return (x[lo] + x[hi]) / 2


def estimate(rows, inverse):
    weights = 1 / rows.groupby(["attachment", "species"]).lag_s.transform("size")
    if inverse:
        return weighted_median_interval(rows.mean_q * rows.lag_s, weights / rows.mean_q)
    return weighted_median_interval(rows.lag_s, weights)


def fit_prediction(train, test, inverse, shared):
    pred = pd.Series(index=test.index, dtype=float)
    subgroups = [("both", train)] if shared else list(train.groupby("species"))
    for gas, sub in subgroups:
        group = test if shared else test[test.species == gas]
        coef = estimate(sub, inverse)
        pred.loc[group.index] = coef / group.mean_q if inverse else coef
    return pred.clip(0,90)


def main():
    data = pd.read_csv(HERE / "window_events.csv")
    metrics, estimates = [], []
    for width, sub in data.groupby("width_s"):
        for cohort, group in (("all", sub), ("exclude5", sub[sub.attachment != 5])):
            for shared in (True, False):
                for inverse in (False, True):
                    model = ("shared" if shared else "separate") + ("_inverse" if inverse else "_constant")
                    for gas, subset in ([("both",group)] if shared else list(group.groupby("species"))):
                        estimates.append(dict(width_s=width, cohort=cohort, model=model, gas=gas,
                                              coefficient=estimate(subset, inverse)))
                    for heat, held in group.groupby("attachment"):
                        pred = fit_prediction(group[group.attachment != heat], held, inverse, shared)
                        errors = (pred - held.lag_s).abs()
                        for gas, values in errors.groupby(held.species):
                            metrics.append(dict(width_s=width, cohort=cohort, model=model,
                                                holdout=heat, gas=gas, mae_s=values.mean(), windows=len(values)))
    params = pd.DataFrame(estimates)
    scores = pd.DataFrame(metrics)
    summary = scores.groupby(["width_s","cohort","model","gas"], as_index=False).agg(mean_heat_mae_s=("mae_s","mean"))
    params.to_csv(HERE / "shared_parameters.csv", index=False)
    summary.to_csv(HERE / "shared_validation.csv", index=False)
    scores.to_csv(HERE / "shared_folds.csv", index=False)
    k = params.query("width_s==150 and cohort=='all' and model=='shared_inverse'").coefficient.item()
    q = np.array([4.,4.8,5.5])
    pd.DataFrame({"window_mean_flow_m3_s": q, "shared_conditional_delay_s": k/q}).to_csv(HERE / "shared_flow_answer.csv",index=False)
    print(params.query("width_s==150 and cohort=='all'").round(3).to_string(index=False))
    print(summary.query("width_s==150 and cohort=='all'").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
