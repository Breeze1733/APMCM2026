"""Run C1 validation and export the Q2 tables used by the report and figures."""
from collections import Counter
from itertools import combinations
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import os
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits

import sys
sys.dont_write_bytecode = True
import delay_q2 as delay
from data_io_q2 import offline_lineage
from mechanisms_q2 import oxygen_relations, classic_relations, onset_response
from causal_q3_contract import INDEX, build_handoff, causal_rows
from data_io_q2 import CACHE, PACKAGE, ROOT, blind_deletion, extract_segments, load_heats, physical_clock, row_clock
from mechanisms_q2 import _stage, analyze_heats, gas_quantities
from reconstruct_q2 import R1_main, R2_baseline, gas_fit, oxygen_fit, plateau_samples, reconstruction_checks


RESULTS = PACKAGE / "results"
SCENARIOS = ("primary", "short_wash", "long_wash", "legacy_t115")
METRICS = ("rmse", "mae", "shape_rmse", "excitation_rmse")
LOOKUP_FLOWS = np.array([1.85, 2.35, 2.80, 3.50, 4.00, 4.35, 4.55, 4.74, 4.85])
CURVE_COLUMNS = (
    "att", "heat_no", "group", "segment_id", "t_phys", "V_O2", "q_O2",
    "q_CO2", "q_CO", "Q_CO2", "Q_CO", "q_C_gas", "q_O_gas", "PCR",
    "pcr_valid", "observed_mask",
)
TABLE_NAMES = (
    "q2_reconstruction_metrics.csv", "q2_continuous_curves_all_heats.csv",
    "q2_mechanisms_summary.csv", "q2_mechanisms_summary.json", "q2_delay_table.csv",
    "q2_delay_models_loho.csv", "q2_validation_summary.json", "q2_q3_handoff.json",
    "q2_relations_loho_summary.csv", "q2_delay_unconstrained_bins.csv", "q2_onset_response.csv",
)


@dataclass
class ValidationRun:
    segments: list
    fits: dict
    trajectories: dict
    reconstruction: dict
    mechanisms: list
    calculus: dict
    delay_fit: dict
    bootstrap: np.ndarray
    loho: pd.DataFrame
    summary: dict
    spectral_curves: dict


def json_ready(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_ready(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_file(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with open(temp, "w", encoding="utf-8", newline="") as stream:
            writer(stream)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value):
    write_file(path, lambda stream: json.dump(json_ready(value), stream, indent=2, allow_nan=False))


def write_csv(name, frame):
    write_file(RESULTS / name, lambda stream: frame.to_csv(stream, index=False, float_format="%.12g"))


def flatten(row, prefix=""):
    """Preserve numeric leaves as columns and encode variable-length leaves as JSON."""
    out = {}
    for key, value in row.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, name + "_"))
        elif isinstance(value, (list, tuple, np.ndarray)):
            out[name] = json.dumps(json_ready(value), separators=(",", ":"))
        else:
            out[name] = value
    return out


def keys(s):
    return dict(att=s.att, heat_no=s.heat_no, group=s.heat_no[:2], segment_id=s.segment_id)


def rmse(error):
    return float(np.sqrt(np.mean(np.square(error)))) if len(error) else None


def stats(values):
    return dict(n=len(values), mean=float(np.mean(values)), p99=float(np.quantile(values, .99)),
                max=float(np.max(values))) if len(values) else dict(n=0, mean=None, p99=None, max=None)


def relative(a, b):
    return float(abs(a - b) / abs(b)) if b else None


def paired_holdouts(s, refinement, c1, *, tail_center=.5, clock_diagnostic=None):
    """Reproduce the main C1 masks and adapt R2 to the same hidden observations."""
    t, u = s.t_phys, s.clock.updates
    dv, duration = np.diff(s.cum_o2[u]), np.diff(t[u])
    a = t[u[:-1]]
    hold = ((a // 60) % 2 == 1) & ((a % 60) < 12)
    if s.segment_id:
        # A central contiguous 12 s block fits within both short tails.
        hold = abs(a + duration / 2 - t[-1] * tail_center) <= 6
    surviving = physical_clock(np.r_[0., np.cumsum(dv[~hold])])
    row_spans = np.diff(u)
    midrow = (u[:-1] + u[1:]) / 2
    elapsed = np.empty(len(dv))
    elapsed[~hold] = surviving.dt
    elapsed[hold] = row_spans[hold] * np.interp(
        midrow[hold], midrow[~hold], surviving.dt / row_spans[~hold])
    axis = row_clock(len(t), u, elapsed)
    if clock_diagnostic is not None:
        clock_diagnostic.update(scale_status=surviving.scale_status,
                                scale_ambiguous=surviving.scale_ambiguous,
                                surviving_intervals=int((~hold).sum()),
                                reconstructed_duration_s=axis[-1])
    a, b = axis[u[:-1]][hold], axis[u[1:]][hold]
    target = dv[hold] / duration[hold]
    if c1:
        oxygen_r1 = c1["oxygen_holdout"][int(refinement[0])]
    else:
        f = oxygen_fit(s, refinement[0], hold, axis=axis)
        oxygen_r1 = rmse((f.volume(b) - f.volume(a)) / (b - a) - target)
    # Re-anchor surviving increments across the hidden blocks using their
    # neighboring training rates. No hidden cumulative endpoint enters R2.
    mids = (axis[u[:-1]] + axis[u[1:]]) / 2
    increments = dv.copy()
    increments[hold] = elapsed[hold] * np.interp(
        mids[hold], mids[~hold], dv[~hold] / elapsed[~hold])
    keep_knots = np.r_[True, ~hold] | np.r_[~hold, True]
    knot_volumes = s.cum_o2[0] + np.r_[0., np.cumsum(increments)]
    t_train = axis[u[keep_knots]]
    empty = np.zeros(len(t_train))
    clock = replace(s.clock, time=t_train)
    o2_segment = replace(s, clock=clock, cum_o2=knot_volumes[keep_knots], t_nominal=t_train,
                         co2=empty, co=empty)
    baseline = R2_baseline(o2_segment)
    integrated = cumulative_trapezoid(baseline["o2"], baseline["t"], initial=0.)
    prediction = (np.interp(b, baseline["t"], integrated) -
                  np.interp(a, baseline["t"], integrated)) / (b - a)
    result = dict(o2_holdout_n=int(hold.sum()), o2_holdout_rmse_R1=oxygen_r1,
                  o2_holdout_rmse_R2=rmse(prediction - target))
    for gas in ("co2", "co"):
        samples = plateau_samples(t, getattr(s, gas))
        x, y, starts, ends = samples
        hold = np.arange(len(y)) % 7 == 4
        r1 = (c1[gas]["holdout"][int(refinement[1])] if c1 else
              rmse(gas_fit(t, samples, refinement[1], hold)(x[hold]) - y[hold]))
        # Retain both endpoints of each observed plateau so R2 uses its native
        # plateau midpoints and Hampel/PCHIP implementation.
        t_train = np.column_stack([starts[~hold], ends[~hold]]).ravel()
        t_train, idx = np.unique(t_train, return_index=True)
        y_train = np.repeat(y[~hold], 2)[idx]
        training = replace(s, clock=replace(s.clock, time=t_train), t_nominal=t_train,
                           cum_o2=np.zeros_like(t_train), co2=y_train, co=y_train)
        baseline = R2_baseline(training)
        prediction = np.interp(x[hold], baseline["t"], baseline[gas])
        result.update({f"{gas}_holdout_n": int(hold.sum()), f"{gas}_holdout_rmse_R1": r1,
                       f"{gas}_holdout_rmse_R2": rmse(prediction - y[hold])})
    return result


def replay_bursts(s, baseline, report):
    """Score the original C1 interventions through the unmodified R2 baseline."""
    result = []
    for gas in ("co2", "co"):
        x, y, starts, _ = plateau_samples(s.t_phys, getattr(s, gas))
        plateau = np.searchsorted(starts, s.t_phys, side="right") - 1
        for case in report[gas]["bursts"]:
            indices = (np.asarray(case["sites"])[:, None] + np.arange(case["length"])).ravel()
            injured = y.copy()
            injured[indices] = injured[indices] + 12 if case["kind"] == "spike" else 0.
            damaged = R2_baseline(replace(s, **{gas: injured[plateau]}), baseline["t"])
            error = np.interp(x[indices], baseline["t"], damaged[gas] - baseline[gas])
            result.append(dict(case, att=s.att, channel=gas, R2_replay_rmse=rmse(error)))
    return result


def burst_summary(cases):
    summary = {}
    for channel in ("co2", "co"):
        for kind in ("spike", "dropout"):
            for width in (1, 2, 3):
                selected = [r for r in cases if (r["channel"], r["kind"], r["length"]) ==
                            (channel, kind, width)]
                if not selected:
                    continue
                counts = [r["count"] for r in selected]
                detected = sum(r["detected"] for r in selected)
                summary[f"{channel}_{kind}_{width}"] = dict(
                    n=sum(counts), detected=detected, detection_rate=detected / sum(counts),
                    replay_rmse_R1=float(np.sqrt(np.average(
                        [r["replay_rmse"] ** 2 for r in selected], weights=counts))),
                    replay_rmse_R2=float(np.sqrt(np.average(
                        [r["R2_replay_rmse"] ** 2 for r in selected], weights=counts))))
    return summary


def segment_metrics(s, f, refinement, c1):
    t = s.t_phys
    baseline = R2_baseline(s)
    row = dict(**keys(s), n_raw=len(t), duration_s=t[-1], break_increment_m3=s.break_increment,
               oxygen_refined=refinement[0], gas_refined=refinement[1])
    row.update(paired_holdouts(s, refinement, c1))
    dense = np.linspace(t[0], t[-1], 2 * len(t))
    for name, flow, raw in (("o2", f.o2, s.cum_o2), ("co2", f.co2, s.co2), ("co", f.co, s.co)):
        change = flow.volume(t[-1]) - flow.volume(t[0])
        quad = np.trapezoid(flow(dense), dense)
        row[f"{name}_quadrature_abs_m3"] = abs(quad - change)
        row[f"{name}_quadrature_relative"] = relative(quad, change)
        if name == "o2":
            u = s.clock.updates
            error = flow.volume(t) - raw
            row.update(o2_reintegration_rmse_m3=rmse(error),
                       o2_reintegration_max_abs_m3=np.max(abs(error)),
                       o2_reintegration_end_bias_m3=error[-1],
                       o2_update_interval_rmse_m3=rmse(np.diff(error[u])),
                       o2_reintegration_R2_rmse_m3=rmse(
                           np.interp(t, baseline["t"], baseline["V"]) - raw),
                       o2_R2_flow_to_volume_relative=relative(
                           np.trapezoid(baseline["o2"], baseline["t"]),
                           baseline["V"][-1] - baseline["V"][0]))
            continue
        discrete = np.trapezoid(raw, t)
        row.update({f"{name}_discrete_integral_m3": discrete,
                    f"{name}_R1_integral_m3": change,
                    f"{name}_R2_integral_m3": baseline["Q_" + name][-1],
                    f"{name}_R1_discrete_integral_relative_diff": relative(change, discrete),
                    f"{name}_R2_discrete_integral_relative_diff": relative(
                        baseline["Q_" + name][-1], discrete)})
        near = raw <= .01
        if np.any(~near):
            near[np.flatnonzero(~near)[0]:] = False
        at_raw = flow(t)
        row.update({f"{name}_initial_floor_rows": int(near.sum()),
                    f"{name}_initial_floor_raw_max": np.max(raw[near]) if near.any() else None,
                    f"{name}_initial_floor_fit_max": np.max(at_raw[near]) if near.any() else None,
                    f"{name}_initial_floor_fit_le_0p1_fraction": np.mean(at_raw[near] <= .1)
                    if near.any() else None})
    onset = np.flatnonzero(s.co > .1)
    if len(onset) and onset[0]:
        first = t[onset[0]]
        pre = t < first
        values = f.co(t[pre])
        pre_dense = np.linspace(0, t[onset[0] - 1], max(2, int(first * 20)))
        row.update(co_onset_s=first, co_pre_onset_peak=np.max(values),
                   co_pre_onset_dense_peak_through_last_pre_row=np.max(f.co(pre_dense)),
                   co_early_crossings=int(np.count_nonzero(np.diff(np.r_[False, values > .1].astype(int)) > 0)),
                   co_pre_onset_near_floor_max=np.max(values[s.co[pre] <= .01], initial=0.))
    else:
        row.update(co_onset_s=0. if len(onset) else None, co_early_crossings=0)
    valid = baseline["valid"] & s.observed(t)
    proxy_error = baseline["q_backward"][valid] - f.o2(t[valid])
    row.update(proxy_6s_N=int(valid.sum()), proxy_6s_coverage=valid.mean(),
               proxy_6s_rmse=rmse(proxy_error), proxy_6s_bias=np.mean(proxy_error) if valid.any() else None)
    if c1:
        row["proxy_6s_transition_bias"] = c1["proxy"]["transition_bias"]
        row.update(flatten(c1["co2"].get("step_1402", {}), "co2_step_1401_1402_"))
        if s.att == 1:
            row["co2_step_1401_1402_raw_delta"] = s.co2[1402] - s.co2[1401]
    cases = replay_bursts(s, baseline, c1) if c1 else []
    row.update(flatten(burst_summary(cases), "burst_"))
    return row, cases


def trajectory(s, f):
    t = np.arange(0, s.t_phys[-1] + 1e-10, .5)
    q_co2, q_co = f.co2(t), f.co(t)
    carbon, pcr, oxygen = gas_quantities(q_co2, q_co)
    frame = pd.DataFrame(dict(**keys(s), t_phys=t, V_O2=f.o2.volume(t), q_O2=f.o2(t),
                              q_CO2=q_co2, q_CO=q_co, Q_CO2=f.co2.volume(t),
                              Q_CO=f.co.volume(t), q_C_gas=carbon, q_O_gas=oxygen,
                              PCR=pcr, pcr_valid=np.isfinite(pcr), observed_mask=s.observed(t)))
    return frame.loc[:, list(CURVE_COLUMNS)]


def mechanism_exports(segments, fits, mechanisms, folds):
    rows, reports, detail = [], [], {}
    for s, m in zip(segments, mechanisms, strict=True):
        key = s.att, s.segment_id
        base = dict(**keys(s), status=m["status"])
        if m["status"] != "estimated":
            reports.append(dict(base, n=m["n"], stages={}))
            rows.append(dict(base, stage="all", n=m["n"]))
            continue
        f = fits[key]
        p = delay.Plug(**folds[s.att]["models"]["D1_plug"]["parameters"])
        trans, src, v = delay.Transport(f.o2), m["source_seconds"], m["V_src"]
        lo, hi = src - .025, src + .025
        dl, dh = trans.forward(lo, p), trans.forward(hi, p)
        valid = ((f.o2(src) > .5) & s.observed(lo) & s.observed(hi) &
                 s.observed(dl) & s.observed(dh))
        numerical_jac = (dh[valid] - dl[valid]) / .05
        jac = m["jacobian"][valid]
        jac_stats = stats(abs(numerical_jac - jac))
        def total_carbon(t):
            return f.co2.volume(t) + f.co.volume(t)
        numerical = (total_carbon(dh[valid]) - total_carbon(dl[valid])) / (
            f.o2.volume(hi[valid]) - f.o2.volume(lo[valid]))
        analytic = m["q_C_gas"][valid] * jac / f.o2(src[valid])
        np.testing.assert_allclose(stats(abs(numerical - analytic))["max"], m["calculus"]["max"])
        detail[key] = dict(V_src=v[valid], numerical=numerical, analytic=analytic)
        origin, end = f.o2.volume(s.t_phys[[0, -1]])
        stage = _stage(v, origin, end - origin)
        stages = {}
        for i, record in m["stages"].items():
            eta = m["eta_fit"][stage == i]
            fitted = dict(n=len(eta), mean=float(np.mean(eta)), median=float(np.median(eta)),
                          min=float(np.min(eta)), max=float(np.max(eta))) if len(eta) else dict(n=0)
            stages[i] = dict(record, eta_O_fitted=fitted)
            rows.append(dict(base, stage=str(i), **flatten(stages[i])))
        report = dict(base, n=len(src), stages=stages, correlations=m["correlations"],
                      calculus=m["calculus"], time_warp_jacobian=jac_stats,
                      eta_O_model=m["eta_coeff"],
                      carbon_source_model=m["decomposition"]["carbon_model"],
                      PCR_model=m["decomposition"]["PCR_model"], source_oxygen_origin_m3=origin,
                      segment_oxygen_span_m3=end - origin, delay_parameters=asdict(p))
        reports.append(report)
        rows.append(dict(base, stage="all", n=len(src), **flatten(m["correlations"], "correlations_"),
                         **flatten(m["calculus"], "calculus_"),
                         **flatten(jac_stats, "time_warp_jacobian_")))
    return pd.DataFrame(rows), reports, detail


def all_heat_delay_fit(data, folds, lookup):
    """Add all-training event quantiles to the jointly computed delay profiles."""
    counts = Counter(fold["models"]["Quantile-PWL"]["penalty"] for fold in folds.values())
    penalty = min(counts, key=lambda p: (-counts[p], p))
    curves = delay._pwl_fit(data, range(len(data)), [delay.event_windows(d) for d in data], penalty)
    return dict(lookup, quantile_knots=delay.Q_KNOTS, quantile_curves=curves, quantile_penalty=penalty,
                calibration="all-heat primary frozen-support profiled training RMSE; PWL uses "
                            "all resolved training events and the modal primary fold penalty")


def delay_lookup(q, fit, bootstrap):
    p = delay.Plug(**fit["D1_plug"])
    ss = p.tau(q)
    draws = bootstrap[:, 0, None] + bootstrap[:, 1, None] / (q + bootstrap[:, 2, None])
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    quantiles = [np.interp(q, fit["quantile_knots"], row) for row in fit["quantile_curves"]]
    return pd.DataFrame(dict(
        q_O2=q, flow_support=delay.flow_label(q), D1_plug_tau_ss_s=ss,
        D1_plug_FOPDT_half_step_s=ss + np.log(2) * p.T_lag,
        D1_plug_bootstrap_95_low_s=low, D1_plug_bootstrap_95_high_s=high,
        bootstrap_draws=len(bootstrap), D2_lin_s=delay.D2_lin(q, *fit["D2_lin"][:-1]),
        C2_exp_s=delay.C2_exp(q, *fit["C2_exp"][:-1]), quantile_PWL_p10_s=quantiles[0],
        quantile_PWL_p50_s=quantiles[1], quantile_PWL_p90_s=quantiles[2]))


def loho_table(validation, mains):
    rows = []
    for scenario in SCENARIOS:
        for att, fold in validation[scenario].items():
            base = fold["models"]["D0_const"]["metrics"]
            for model, result in fold["models"].items():
                score = result["metrics"]
                assert score["n"] == len(fold["detector_grid_indices"])
                assert set(fold["train_ids"]) == set(mains) - {att}
                gains_ids = fold["train_ids"]
                if model in ("D3_fallback_group", "shared_delay_group_gain"):
                    gains_ids = [i for i in gains_ids if (i <= 4) == (att <= 4)]
                parameter_values = {k: v for k, v in result.items() if k not in ("metrics", "gains")}
                status = (validation["group_check"]["status"] if model == "D3_fallback_group"
                          else "evaluated")
                rows.append(dict(scenario=scenario, **keys(mains[att]), model=model, status=status,
                                 training_heat_ids=json.dumps(fold["train_ids"]),
                                 gain_training_heat_ids=json.dumps(gains_ids),
                                 timing_training_heat_ids=json.dumps(gains_ids if model ==
                                     "D3_fallback_group" else fold["train_ids"]),
                                 **score, **{f"delta_{name}_vs_D0": score[name] - base[name]
                                             if score[name] is not None and base[name] is not None else None
                                             for name in METRICS},
                                 fit_json=json.dumps(json_ready(parameter_values))))
    return pd.DataFrame(rows)


def window_summary(clocks):
    out = []
    for row in clocks["matched_excluding_up1"]:
        selected = [r for r in clocks["windows"] if r["window"] == row["window"] and
                    r["clock"] == row["clock"] and r["status"] == "resolved" and r["event"] != "up1"]
        pairs = {tuple(pair) for pair in row["matched_pairs"]}
        unmatched = [r for r in selected if (r["att"], r["event"]) not in pairs]
        by_heat = {}
        for r in unmatched:
            by_heat.setdefault(r["att"], []).append(r["lag_s"])
        out.append(dict(row, matched_n=len(pairs), resolved_n=len(selected),
                        unmatched_n=len(unmatched), unmatched_pairs=[[r["att"], r["event"]] for r in unmatched],
                        unmatched_equal_heat_mean_s=float(np.mean([np.mean(v) for v in by_heat.values()]))
                        if by_heat else None))
    return out


def spectral_curves(mains, fits, spectral):
    """Recover the full C1 NCC curve and verify its peak before plotting it."""
    curves = {}
    with threadpool_limits(limits=1, user_api="blas"):
        for att, s in mains.items():
            asset = ROOT / f".cache/q1-hyx/models/att{att:02}_{s.heat_no}_routeA.npz"
            with np.load(asset, allow_pickle=False) as z:
                band = (z["wavelengths"] >= 600) & (z["wavelengths"] <= 800)
                spec = z["reconstructed"][s.row_id][:, band].mean(axis=1)
            t = np.arange(int(s.t_phys[-1]) + 1.)
            f = fits[att, 0]
            x = delay._innov(np.interp(t, s.t_phys, spec))
            y = delay._innov(f.co2(t) + .5 * f.co(t))
            lags = np.arange(66)
            idx = np.arange(100, len(t) - 66)
            idx = idx[s.observed(idx) & s.observed(idx[:, None] + lags).all(axis=1)]
            z = y[idx[:, None] + lags]
            ncc = delay._standard(x[idx]) @ (z - z.mean(axis=0)) / (len(idx) * np.maximum(z.std(axis=0), 1e-12))
            k = int(np.argmax(abs(ncc)))
            assert k == spectral[att]["lag_s"]
            np.testing.assert_allclose(ncc[k], spectral[att]["r"], atol=1e-12)
            curves[att] = ncc
    return curves


def reconstruction_sensitivities(segments, fits, c1, refinement):
    tails, rows = [], []
    for s in segments:
        if s.segment_id:
            for center in (.35, .5, .65):
                info = dict(att=s.att, segment_id=s.segment_id, center_fraction=center)
                scores = paired_holdouts(s, refinement[s.att], None, tail_center=center, clock_diagnostic=info)
                info.update({k:v for k,v in scores.items() if k.startswith("o2_")})
                tails.append(info)
            continue
        for channel in ("co2", "co"):
            t = s.t_phys
            samples = plateau_samples(t, getattr(s, channel))
            x, y, starts, _ = samples
            hold = np.arange(len(x)) % 7 == 4
            refine = refinement[s.att][1]
            cases = [c for c in c1[s.att][channel]["bursts"] if c["length"] == 3]
            for lam in (.3, .15):
                row = dict(att=s.att, channel=channel, lam_gas=lam)
                if lam == .3:
                    row["clean_holdout_rmse"] = c1[s.att][channel]["holdout"][int(refine)]
                    row.update({c["kind"]+"_3_rmse":c["replay_rmse"] for c in cases})
                    clean = getattr(fits[s.att, 0], channel)
                else:
                    clean = gas_fit(t, samples, refine, lam_gas=lam)
                    hidden = gas_fit(t, samples, refine, hold, lam_gas=lam)
                    row["clean_holdout_rmse"] = rmse(hidden(x[hold])-y[hold])
                    for case in cases:
                        sites = (np.asarray(case["sites"])[:, None] + np.arange(3)).ravel()
                        injured = y.copy()
                        injured[sites] = injured[sites]+12 if case["kind"] == "spike" else 0.
                        replay = plateau_samples(t, injured[np.searchsorted(starts, t, side="right")-1])
                        damaged = gas_fit(t, replay, refine, lam_gas=lam)
                        row[case["kind"]+"_3_rmse"] = rmse(damaged(x[sites])-clean(x[sites]))
                if s.att == 1 and channel == "co2":
                    row["step_delta"] = float(np.diff(clean(t[1401:1403]))[0])
                rows.append(row)
    table = []
    for (channel, lam), frame in pd.DataFrame(rows).groupby(["channel", "lam_gas"]):
        table.append(dict(channel=channel, lam_gas=lam, clean_holdout_rmse=frame.clean_holdout_rmse.mean(),
                          spike_3_rmse=rmse(frame.spike_3_rmse), dropout_3_rmse=rmse(frame.dropout_3_rmse)))
    return dict(tail_blocks=tails, gas_lambda=dict(by_heat=rows, equal_heat_clean_and_pooled_burst=table))


def causal_spectral_sensitivity(heats, mains, offline):
    """Select band, sign and lag on other heats. Labels are later raw detector frames."""
    bands = [(600,800),(500,600),(600,700),(700,800),(585,593),(762,770)]
    mixtures = list(combinations(range(1, len(bands)), 2))
    candidates = [[b] for b in bands] + [[bands[i], bands[j]] for i,j in mixtures]
    lags = np.arange(66)
    correlations, samples, counts = {}, {}, {}
    for h in heats:
        s = mains[h.att_idx]
        n = len(s.row_id)
        spectra = h.intensity[:n]
        rows = causal_rows(h.sequence[:n], spectra, h.wavelengths, s.cum_o2, s.co2, s.co,
                           delay.Plug(2,0,0,4), np.zeros((6,2)))
        clock = rows[:, INDEX["clock"]]
        t = np.arange(int(clock[-1])+1.)
        idx = np.searchsorted(clock, t, side="right")-1
        raw = np.stack([spectra[:, (h.wavelengths>=a)&(h.wavelengths<=b)].mean(axis=1)
                        for a,b in bands])
        def innovations(x):
            low = lfilter(np.ones(5)/5, [1.], x, axis=-1)
            return np.diff(low-lfilter(np.ones(35)/35, [1.], low, axis=-1), axis=-1, prepend=0.)
        single = innovations(raw[:,idx])
        X = np.vstack([single, *[(single[i]+single[j])/2 for i,j in mixtures]])
        y = innovations((s.co2+.5*s.co)[idx])
        good = ((t-clock[idx])<=2) & (rows[idx, INDEX["uncertain_window"]]==0)
        good = np.convolve((~good).astype(int), np.ones(41), mode="full")[:len(t)]==0
        issue = np.arange(100,len(t)-66)
        issue = issue[good[issue]&good[issue[:,None]+lags].all(axis=1)]
        counts[s.att] = len(issue)
        if len(issue) < len(lags):
            continue
        x = X[:,issue]
        x = (x-x.mean(axis=1,keepdims=True))/np.maximum(x.std(axis=1,keepdims=True),1e-8)
        Y = y[issue[:,None]+lags]
        correlations[s.att] = x @ (Y-Y.mean(axis=0))/(len(issue)*np.maximum(Y.std(axis=0),1e-8))
        samples[s.att] = x, y, issue
    result = dict(bands_nm=candidates, common_issue_counts=counts, min_issue_count=len(lags),
                  offline_nominal_detections=sum(r["block_shift_p"]<=.05 for r in offline.values()),
                  offline_heats=len(offline), null="999 directional within-run circular shifts, excluding 60 s at either end")
    for label in ("broadband", "training_selected"):
        records = []
        for att, scores in correlations.items():
            train = [j for j in correlations if j != att]
            mean = np.mean([correlations[j] for j in train],axis=0)
            if label == "broadband":
                mean = mean[:1]
            band, lag = np.unravel_index(np.argmax(abs(mean)), mean.shape)
            sign = float(np.sign(mean[band,lag]))
            x,y,issue = samples[att]
            indices = np.arange(len(issue))
            runs = [r for r in np.split(indices,np.flatnonzero(np.diff(issue)!=1)+1) if len(r)>=160]
            p = None
            if runs:
                xx = np.concatenate([x[band,r] for r in runs])
                ys = [y[issue[r]+lag] for r in runs]
                # All circular shifts preserve the moments of the same response vector.
                xx = (xx-xx.mean()) / max(xx.std(),1e-8)
                yy = np.concatenate(ys)
                scale = len(xx)*max(yy.std(),1e-8)
                observed = sign*(xx@yy)/scale
                rng = np.random.default_rng(2046)
                null = [sign*(xx@np.concatenate([np.roll(z,rng.integers(60,len(z)-59)) for z in ys]))/scale
                        for _ in range(999)]
                p = (1+np.sum(np.asarray(null)>=observed))/1000
            records.append(dict(att=att, train_ids=train, band=int(band), lag_s=int(lag),
                                signed_r=sign*scores[band,lag], block_shift_p=p))
        result[label] = dict(folds=records, mean_signed_r=np.mean([r["signed_r"] for r in records]),
                             nominal_detections=sum(r["block_shift_p"]<=.05 for r in records
                                                    if r["block_shift_p"] is not None))
    return result


def run_validation():
    start = perf_counter()
    phases = {}
    heats = load_heats()
    segments = [s for h in heats for s in extract_segments(h)]
    mains = {s.att: s for s in segments if s.segment_id == 0}
    assert set(mains) == set(range(1, 11)) and len(segments) == 12
    lineage = offline_lineage(mains)
    phases["ingestion"] = perf_counter() - start
    print("Q2: verified 10 source workbooks and 12 segments", flush=True)

    tick = perf_counter()
    c1, refinement = reconstruction_checks(segments)
    rows, burst_cases = [], []
    fits, trajectories = {}, {}
    with threadpool_limits(limits=1, user_api="blas"):
        for s in segments:
            segment_start = perf_counter()
            key = s.att, s.segment_id
            fits[key] = R1_main(s, *refinement[s.att])
            trajectories[key] = trajectory(s, fits[key])
            row, cases = segment_metrics(s, fits[key], refinement[s.att], c1[s.att] if not s.segment_id else None)
            row["runtime_segment_s"] = perf_counter() - segment_start
            rows.append(row)
            burst_cases.extend(cases)
        refinements = reconstruction_sensitivities(segments, fits, c1, refinement)
    reconstruction = pd.DataFrame(rows)
    reconstruction["runtime_heat_s"] = reconstruction.groupby("att")["runtime_segment_s"].transform("sum")
    max_quadrature = reconstruction[
        [f"{gas}_quadrature_relative" for gas in ("o2", "co2", "co")]].max().max()
    assert max_quadrature < 1e-3
    all_curves = pd.concat(trajectories.values(), ignore_index=True)
    for frame in trajectories.values():
        assert np.all(np.diff(frame["t_phys"]) == .5)
        assert (frame[["q_O2", "q_CO2", "q_CO"]] >= 0).all().all()
        assert (frame[["V_O2", "Q_CO2", "Q_CO"]].diff().iloc[1:] >= -1e-10).all().all()
        np.testing.assert_array_equal(frame["PCR"].notna(), frame["pcr_valid"])
    phases["reconstruction"] = perf_counter() - tick
    print("Q2: reconstructed all segments and scored paired holdouts", flush=True)

    tick = perf_counter()
    data = [delay.series(s, fits[att, 0]) for att, s in mains.items()]
    validation = delay.delay_validation(data, B=500, seed=2026, sensitivity=True)
    folds = validation["primary"]
    fit = all_heat_delay_fit(data, folds, validation["lookup"])
    with np.load(ROOT / validation["bootstrap"]["path"], allow_pickle=False) as z:
        bootstrap = z["parameters"].copy()
        assert bootstrap.shape == (500, 4) and z["sampled_heat_ids"].shape == (500, 10)
    lookup = delay_lookup(LOOKUP_FLOWS, fit, bootstrap)
    loho = loho_table(validation, mains)
    assert len(loho) == 320
    phases["delay_and_bootstrap"] = perf_counter() - tick
    print("Q2: completed four nested LOHO scenarios and 500 whole-heat draws", flush=True)

    tick = perf_counter()
    mechanisms = analyze_heats(segments, fits, folds)
    mech_csv, mech_json, calculus = mechanism_exports(segments, fits, mechanisms, folds)
    with threadpool_limits(limits=1, user_api="blas"):
        deletion = blind_deletion(segments)
        clocks = delay.clock_sensitivity(segments, fits)
        gaps = delay.gap_sensitivity(mains[5], delay.Plug(**folds[5]["models"]["D1_plug"]["parameters"]))
        channels = {att: delay.relative_channel_delay(s, fits[att, 0]) for att, s in mains.items()}
        spectral = {att: delay.spectral_check(s, fits[att, 0]) for att, s in mains.items()}
        causal_spectral = causal_spectral_sensitivity(heats, mains, spectral)
        synthetic = delay.synthetic_recovery()
    ncc = spectral_curves(mains, fits, spectral)
    phases["mechanisms_and_diagnostics"] = perf_counter() - tick
    print("Q2: completed clock, channel, spectral, synthetic and mechanism diagnostics", flush=True)

    tick = perf_counter()
    frames = {i: trajectories[i,0] for i in mains}
    with threadpool_limits(limits=1):
        relations, relation_folds, curve = oxygen_relations(frames)
        classic, classic_summary = classic_relations(frames)
        onset, onset_scores = onset_response(mains, fits, refinement)
        bins, trends = delay.unconstrained_windows(frames)
        alignment = delay.frozen_alignment(data, fits, folds)
        optical = delay.optical_validation(heats, mains, frames, folds)
    extra_columns = []
    for report in mech_json:
        if report["segment_id"] == 0:
            i = report["att"]
            report["classic"] = classic[i]
            extra_columns.append(dict(att=i, segment_id=0, stage="all", **flatten(classic[i],"classic_")))
    mech_csv = mech_csv.merge(pd.DataFrame(extra_columns),on=["att","segment_id","stage"],how="left",
                              validate="many_to_one")
    evidence = dict(relations=dict(summary=relations.to_dict("records"), folds=relation_folds,
                                   primary_curve=curve, classic=classic_summary),
                    unconstrained_lag=dict(bins=bins.to_dict("records"), trends=trends),
                    frozen_alignment=alignment, optical_delay=optical, onset=dict(summary=onset_scores,
                        folds=onset.loc[onset.record_type=="fold"].dropna(axis=1,how="all").to_dict("records")))
    print("Q2: completed transfer, onset, window, alignment and nested optical validation", flush=True)
    contract = build_handoff(heats, segments, fits, folds, lineage)
    contract["offline_training_assets"]["validation"] = json_ready(evidence)
    replay = contract["causality_checks"]
    cutoffs = sum(r["cutoffs"] for r in replay)
    mismatches = sum(r["bit_mismatches"] for r in replay)
    assert (cutoffs, mismatches, len(deletion)) == (13589, 0, 126)
    assert sum(mains[5].clock.jump) == 15
    for record in replay:
        record["passed"] = record["bit_mismatches"] == 0
    write_json(RESULTS / TABLE_NAMES[7], contract)
    phases["causal_replay"] = perf_counter() - tick
    print(f"Q2: replayed {cutoffs:,} causal cutoffs with {mismatches} mismatches", flush=True)

    summary = dict(
        schema_version=2, upstream_lineage=lineage, **evidence,
        heats=10, segments=len(segments), grid_step_s=.5, curve_rows=len(all_curves),
        source_sha256=contract["provenance"]["source_sha256"], elapsed_seconds=phases,
        reconstruction=dict(refinement=refinement, holdout_diagnostics=c1,
                            all_heat_bursts=burst_summary(burst_cases),
                            att10_bursts=burst_summary([case for case in burst_cases if case["att"] == 10]),
                            maximum_quadrature_relative=max_quadrature),
        delay_configuration=validation["configuration"], lookup_fit=fit, bootstrap=validation["bootstrap"],
        optimization_sensitivities=dict(validation["optimization_sensitivities"], **refinements,
            stage_II_HAC=dict(response="5 s aligned total-carbon increments", spline_knots=[.25,.40,.55,.70],
                by_heat={m["att"]:m["stage_II_sensitivity"] for m in mechanisms if m["segment_id"]==0}),
            spectral=causal_spectral),
        group_check=validation["group_check"],
        loho_support={name: {att: {key: fold[key] for key in
                                   ("train_ids", "detector_grid_indices", "event_samples")}
                             for att, fold in validation[name].items()} for name in SCENARIOS},
        loho_equal_heat_means=loho.groupby(["scenario", "model"], sort=False)[
            [*METRICS, *(f"delta_{name}_vs_D0" for name in METRICS)]].mean().reset_index().to_dict("records"),
        clock_deletion=dict(runs=len(deletion), reference=deletion[0]["reference"],
                            tick_accuracy=stats([r["tick_accuracy"] for r in deletion]),
                            tick_mae_s=stats([r["tick_mae"] for r in deletion]),
                            event_abs_error_s={name: stats([abs(r["event_error_s"][name]) for r in deletion
                                if r["event_error_s"].get(name) is not None])
                                for name in ("up1", "dn1", "up2", "dn2")}, by_run=deletion),
        dual_clock_window_ncc=dict(matched_and_unmatched_excluding_up1=window_summary(clocks),
                                   anchored_windows=clocks["windows"],
                                   sliding_detail=str((CACHE / "c2_clock_sliding.json").relative_to(ROOT))),
        gap_sensitivity=dict(att=5, large_jumps=int(mains[5].clock.jump.sum()), cases=gaps),
        channel_delay=channels, spectral_corroboration=spectral, synthetic_recovery=synthetic,
        causal_q3_contract=dict(path="results/q2_q3_handoff.json", cutoffs=cutoffs,
                                bit_mismatches=mismatches, passed=True, folds=replay))
    write_json(CACHE / "c2_clock_sliding.json", clocks["sliding"])
    write_csv(TABLE_NAMES[0], reconstruction)
    write_csv(TABLE_NAMES[1], all_curves)
    write_csv(TABLE_NAMES[2], mech_csv)
    write_json(RESULTS / TABLE_NAMES[3], dict(schema_version=2, segments=mech_json,
        classic_summary=classic_summary, relations=relations.to_dict("records")))
    write_csv(TABLE_NAMES[4], lookup)
    write_csv(TABLE_NAMES[5], loho)
    write_csv(TABLE_NAMES[8], relations)
    write_csv(TABLE_NAMES[9], bins)
    write_csv(TABLE_NAMES[10], onset)
    write_json(RESULTS / TABLE_NAMES[6], summary)
    return ValidationRun(segments, fits, trajectories, c1, mechanisms, calculus, fit, bootstrap,
                         loho, summary, ncc)


if __name__ == "__main__":
    run_validation()
