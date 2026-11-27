"""Estimate nominal gas response delays from measured onset markers; test transfer.

Run after signals.py. All timing refers to the problem's nominal 0.5-second clock.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "lag"
DT = 0.5
GASES = ("co2", "co")
FLOW_EDGES = np.array([0, 3.0, 4.2, 5.6, np.inf])
FLOW_EXAMPLES = (2.4, 3.6, 4.8, 6.4)
RNG_SEED = 20261126


def inverse_counter(oxygen, time, targets):
    """First passage, piecewise linear across observed half-second samples.

    For a target between different counter levels, interpolate across only their
    immediate bracketing samples, preserving the elapsed duration of plateaus.
    """
    y = np.asarray(oxygen, dtype=float)
    if np.any(np.diff(y) < -1e-7):
        raise ValueError("Cleaned cumulative oxygen must be non-decreasing inside a segment.")
    y = np.maximum.accumulate(y)
    targets = np.atleast_1d(targets).astype(float)
    right = np.searchsorted(y, targets, side="left")
    valid = (targets >= y[0]) & (right < len(y))
    right = np.clip(right, 0, len(y) - 1)
    left = np.maximum(right - 1, 0)
    den = y[right] - y[left]
    weight = np.divide(targets - y[left], den, out=np.zeros_like(targets), where=den > 0)
    result = time[left] + weight * (time[right] - time[left])
    return np.where(valid, result, np.nan)


def first_marker(frame, gas, threshold, persistence, raw=False):
    time = frame.t.to_numpy()
    y = frame[gas + ("_raw" if raw else "")].to_numpy()
    oxygen = frame["oxygen_raw" if raw else "oxygen"].to_numpy()
    local_base = np.median(y[time < 5])
    level = local_base + threshold
    above = y >= level
    n = round(persistence / DT) + 1
    eligible = np.flatnonzero(np.convolve(above, np.ones(n, dtype=int), mode="valid") == n)
    if not len(eligible):
        raise ValueError(f"No crossing for {frame.heat.iloc[0]} {gas} {level}")
    k = eligible[0]
    # Interpolate the upward crossing after the final subthreshold sample.
    start = time[k] if k == 0 else np.interp(level, y[k-1:k+1], time[k-1:k+1])
    dose = np.interp(start, time, oxygen) - oxygen[0]
    return dict(
        attachment=int(frame.attachment.iloc[0]), heat=frame.heat.iloc[0], gas=gas,
        threshold_m3_per_s=threshold, persistence_s=persistence, raw=raw,
        initial_level=local_base, observed_marker_s=start, oxygen_to_marker_m3=dose,
        average_q_to_marker=dose/start,
        q_first_10s=(np.interp(10, time, oxygen) - oxygen[0])/10,
        q_first_20s=(np.interp(20, time, oxygen) - oxygen[0])/20,
    )


def leave_heat_out(markers, main):
    rows = []
    for config, group in markers.groupby(["gas", "threshold_m3_per_s", "persistence_s", "raw"]):
        gas, level, length, raw = config
        for cohort, use in (("all", group), ("exclude_5", group[group.attachment != 5])):
            for rec in use.itertuples(index=False):
                train = use[use.attachment != rec.attachment]
                dose = train.oxygen_to_marker_m3.median()
                constant = train.observed_marker_s.median()
                frame = main[rec.attachment]
                oxygen = frame["oxygen_raw" if raw else "oxygen"].to_numpy()
                # Raw cumulative oxygen at some late records can contain acquisition faults;
                # marker inversion only uses initial segment, conservatively through 180 s.
                keep = frame.t.to_numpy() <= 180
                predicted = inverse_counter(oxygen[keep], frame.t.to_numpy()[keep], oxygen[0]+dose)[0]
                rows.append(dict(attachment=rec.attachment, heat=rec.heat, cohort=cohort, gas=gas,
                                 threshold=level, persistence_s=length, raw=raw,
                                 observed_s=rec.observed_marker_s, training_dose_m3=dose,
                                 training_constant_s=constant, dose_prediction_s=predicted,
                                 ae_dose_s=abs(predicted-rec.observed_marker_s),
                                 ae_constant_s=abs(constant-rec.observed_marker_s)))
    return pd.DataFrame(rows)


def primary_markers(all_markers):
    return all_markers[(all_markers.threshold_m3_per_s == 1)
                       & (all_markers.persistence_s == 3) & (~all_markers.raw)]


def flow_tables(data, markers):
    rows = []
    random = np.random.default_rng(RNG_SEED)
    for gas, one in markers.groupby("gas"):
        dose_obs = one.oxygen_to_marker_m3.to_numpy()
        median_dose = np.median(dose_obs)
        bootstrap = np.median(random.choice(dose_obs, size=(10000,len(dose_obs))), axis=1)
        bound = np.quantile(bootstrap,[.05,.95])
        for k, flow in enumerate(FLOW_EXAMPLES):
            lo, hi = FLOW_EDGES[k:k+2]
            in_group = (one.average_q_to_marker >= lo) & (one.average_q_to_marker < hi)
            in_first = (one.q_first_10s >= lo) & (one.q_first_10s < hi)
            frames = data[(data.q >= lo) & (data.q < hi) & (data.q > 0)]
            rows.append(dict(
                gas=gas, flow_m3s=flow, bin_left=lo, bin_right=hi, dose_m3=median_dose,
                nominal_delay_s=median_dose/flow,
                median_delay_bootstrap90_lower=bound[0]/flow,
                median_delay_bootstrap90_upper=bound[1]/flow,
                observed_dose_min_to_delay_s=dose_obs.min()/flow,
                observed_dose_max_to_delay_s=dose_obs.max()/flow,
                early_effective_q_anchor_heats=int(in_group.sum()),
                anchor_q_min=one.loc[in_group,"average_q_to_marker"].min(),
                anchor_q_mean=one.loc[in_group,"average_q_to_marker"].mean(),
                anchor_q_max=one.loc[in_group,"average_q_to_marker"].max(),
                observed_anchor_delay_median_s=one.loc[in_group,"observed_marker_s"].median(),
                initial_10s_q_heats=int(in_first.sum()),
                observed_q_rows=len(frames), observed_q_heats=frames.attachment.nunique(),
                anchor_heat_ids="|".join(one.loc[in_group,"heat"].astype(str)),
            ))
    return pd.DataFrame(rows)


def alignment(data, markers):
    rows = []
    for (_, segment), f in data.groupby(["attachment", "segment"], sort=False):
        t, o = f.t.to_numpy(), f.oxygen.to_numpy()
        item = f[["attachment","heat","segment","t","q"]].copy()
        for gas in GASES:
            dose = markers[markers.gas == gas].oxygen_to_marker_m3.median()
            arrival = inverse_counter(o,t,o+dose)
            item[gas+"_arrival_s"] = arrival
            item[gas+"_nominal_delay_s"] = arrival-t
        rows.append(item)
    return pd.concat(rows, ignore_index=True)


def filtered(series):
    # Both centered scales describe offline fluctuations; exclude 4 sigma at the
    # boundaries. An interior diagnostic is not used as a real-time predictor.
    return (gaussian_filter1d(series,3/DT,mode="nearest")
            - gaussian_filter1d(series,20/DT,mode="nearest"))


def interior_observations(main, marker, gas, holdout, cohort):
    """Construct identical receiver support for all retrospective lag candidates."""
    train = marker[marker.attachment != holdout]
    dose = train.oxygen_to_marker_m3.median()
    constant = train.observed_marker_s.median()
    out = []
    for number, frame in main.items():
        if cohort == "exclude_5" and number == 5:
            continue
        t, o = frame.t.to_numpy(), frame.oxygen.to_numpy()
        source_times = {
            "zero": t, "constant": t-constant,
            "dose": inverse_counter(o,t,o-dose), "advance_15s": t+15,
        }
        # Common support for positive lags and an acausal control. The
        # interior compares only observed samples, with four-sigma edge guards.
        use = (t >= t[0]+80) & (t <= t[-1]-80)
        for v in source_times.values():
            use &= (v >= t[0]+80) & (v <= t[-1]-80) & np.isfinite(v)
        if not np.any(use):
            continue
        residual_q = filtered(frame.q.to_numpy())
        y = filtered(frame[gas].to_numpy())[use]
        rec = pd.DataFrame({
            "attachment": number, "y": y, "t": t[use],
            "stage": np.digitize(o[use], [700,2100]),
        })
        for name, v in source_times.items():
            rec[name] = np.interp(v[use],t,residual_q)
        out.append(rec)
    return pd.concat(out,ignore_index=True)


def interior_validation(main, markers):
    rows = []
    for gas, m in markers.groupby("gas"):
        for cohort, use in (("all",m),("exclude_5",m[m.attachment!=5])):
            for holdout in use.attachment:
                frame = interior_observations(main,use,gas,holdout,cohort)
                train, test = frame[frame.attachment!=holdout], frame[frame.attachment==holdout]
                # Each training heat has unit total weight; slopes may reverse
                # between early, middle and late phases of a converter heat.
                train_w = (1/train.groupby("attachment").attachment.transform("size")).to_numpy()
                target = train.y.to_numpy()
                for alignment_name in ("none","zero","constant","dose","advance_15s"):
                    pred = np.zeros(len(test))
                    for stage in (0,1,2):
                        if alignment_name == "none":
                            continue
                        sel = train.stage.to_numpy() == stage
                        x = train[alignment_name].to_numpy()[sel]
                        weight = train_w[sel]
                        power = np.sum(weight*x*x)
                        b = np.sum(weight*x*target[sel])/power if power > 1e-10 else 0
                        tag = test.stage.to_numpy() == stage
                        pred[tag] = b*test.loc[tag,alignment_name].to_numpy()
                    err = np.mean((test.y.to_numpy()-pred)**2)
                    zero = np.mean(test.y.to_numpy()**2)
                    rows.append(dict(gas=gas,cohort=cohort,test_heat=holdout,
                                     model=alignment_name,rows=len(test),
                                     mse=err,null_mse=zero,rmse=np.sqrt(err),
                                     reduction_vs_null=1-err/zero))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    data = pd.read_csv(ROOT/"results"/"signals"/"series.csv")
    main = {k:v[v.segment==1].copy() for k,v in data.groupby("attachment")}
    markers = pd.DataFrame([
        first_marker(f,gas,threshold,persistence,raw)
        for f in main.values() for gas in GASES
        for threshold,persistence,raw in [(1,3,False),(.5,3,False),(2,3,False),
                                           (1,1,False),(1,5,False),(1,3,True)]
    ])
    markers.to_csv(OUT/"onset_markers.csv",index=False)
    events = primary_markers(markers)
    folds = leave_heat_out(markers,main)
    folds.to_csv(OUT/"onset_loho.csv",index=False)
    fields = ["cohort","gas","threshold","persistence_s","raw"]
    folds.groupby(fields).agg(
        heats=("heat","size"),mae_dose_s=("ae_dose_s","mean"),
        mae_constant_s=("ae_constant_s","mean"),
        median_ae_dose_s=("ae_dose_s","median"), max_ae_dose_s=("ae_dose_s","max")
    ).reset_index().to_csv(OUT/"onset_validation.csv",index=False)
    flow_tables(data,events).to_csv(OUT/"flow_delay.csv",index=False)
    alignment(data,events).to_csv(OUT/"nominal_alignment.csv",index=False,float_format="%.6f")
    stat = []
    for gas, m in events.groupby("gas"):
        for cohort, use in (("all",m),("exclude_5",m[m.attachment!=5])):
            stat.append(dict(gas=gas,cohort=cohort,total_heats=len(use),
                             median_delay_s=use.observed_marker_s.median(),
                             median_dose_m3=use.oxygen_to_marker_m3.median(),
                             rho_early10_flow_marker=spearmanr(use.q_first_10s,use.observed_marker_s).statistic,
                             rho_early20_flow_marker=spearmanr(use.q_first_20s,use.observed_marker_s).statistic))
    pd.DataFrame(stat).to_csv(OUT/"onset_summary.csv",index=False)
    interior = interior_validation(main,events)
    interior.to_csv(OUT/"interior_loho.csv",index=False)
    interior.groupby(["gas","cohort","model"]).agg(
        n_heats=("test_heat","size"),heldout_rows=("rows","sum"),
        mean_heat_rmse=("rmse","mean"),
        mean_heat_mse_fraction_saved=("reduction_vs_null","mean"),
        mean_heat_mse=("mse","mean"),mean_heat_null_mse=("null_mse","mean")
    ).reset_index().to_csv(OUT/"interior_validation.csv",index=False)
    print("Saved ten-heat startup response, constant-flow scenarios, and independent interior test.")


if __name__ == "__main__":
    main()
