"""Fused oxygen-flue-gas relationships: cross-heat LOHO, peak order & Stage I/II/III mechanisms."""
from dataclasses import asdict
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.stats import linregress, spearmanr

from delay_q2 import Plug, Transport
from data_io_q2 import TICK_SECONDS


TARGETS = ["q_CO2", "q_CO", "Q_CO2", "Q_CO"]
OXYGEN_MAX = 3300.0
INCREMENT_SECONDS = 20.0


def gas_quantities(co2, co):
    carbon = co2 + co
    pcr = np.divide(co2, carbon, where=carbon > 0.5, out=np.full_like(carbon, np.nan))
    return carbon, pcr, co2 + 0.5 * co


def blow_stage(v, origin, span):
    """Operational metallurgical stage boundaries in segment-relative oxygen volume."""
    return np.where(v - origin < 450.0, 1, np.where(v - origin < 0.85 * span, 2, 3))


def _relation_nodes(frame, axis, step):
    progress = frame[axis].to_numpy()
    gas = frame[TARGETS].to_numpy()
    observed = frame.observed.to_numpy()
    nodes = {}
    for center in np.arange(0.0, progress[-1] + 1e-9, step):
        use = (np.abs(progress - center) <= step / 2.0) & observed
        if use.any():
            nodes[center] = gas[0] if center == 0 else np.median(gas[use], axis=0)
    return pd.DataFrame.from_dict(nodes, orient="index", columns=TARGETS)


def _curve_predictions(nodes, training_ids, axis):
    groups = pd.concat([nodes[i] for i in training_ids]).groupby(level=0)
    curve = groups.median().loc[groups.size() >= 3].copy()
    curve[TARGETS[2:]] = curve[TARGETS[2:]].cummax()
    return np.column_stack([
        np.interp(axis, curve.index, curve[target], left=np.nan, right=np.nan)
        for target in TARGETS
    ])


def _affine_predictions(frames, training_ids, oxygen):
    design, response = [], []
    for i in training_ids:
        supported = frames[i].query("oxygen <= @OXYGEN_MAX and observed")
        weight = 1.0 / np.sqrt(len(supported))
        design.append(np.column_stack([np.ones(len(supported)), supported.oxygen]) * weight)
        response.append(supported[TARGETS].to_numpy() * weight)
    x, y = np.vstack(design), np.vstack(response)
    coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
    coefficients[0, 2:] = 0.0
    coefficients[1, 2:] = x[:, 1] @ y[:, 2:] / (x[:, 1] @ x[:, 1])
    return np.maximum(0.0, np.column_stack([np.ones(len(oxygen)), oxygen]) @ coefficients)


def analyze_cross_heat_relations(curves):
    """Return observed peak/increment stats, LOHO summary table, and median reference curve."""
    frames = {
        int(i): frame.assign(oxygen=frame.V_O2 - frame.V_O2.iloc[0]).reset_index(drop=True)
        for i, frame in curves.loc[curves.segment_id.eq(0)].groupby("att")
    }
    # Peak order and 20 s increment Spearman rho + cumulative OLS
    peak_rows = []
    width = round(INCREMENT_SECONDS / TICK_SECONDS)
    for i, frame in frames.items():
        oxygen = frame.oxygen.to_numpy()
        observed = frame.observed.to_numpy()
        use_lvl = observed & (oxygen <= OXYGEN_MAX)
        ends = np.arange(width, len(frame), width)
        ends = ends[observed[ends] & observed[ends - width] & (oxygen[ends] <= OXYGEN_MAX)]
        delta_oxygen = oxygen[ends] - oxygen[ends - width]
        for target in TARGETS:
            gas = frame[target].to_numpy()
            lvl_rho = spearmanr(oxygen[use_lvl], gas[use_lvl]).statistic if use_lvl.sum() > 2 else np.nan
            peak_share = np.nan
            ols_slope = ols_r2 = np.nan
            if target.startswith("q_") and oxygen[-1] > 0:
                peak = np.flatnonzero(observed)[np.argmax(gas[observed])]
                peak_share = float(oxygen[peak] / oxygen[-1])
            elif target.startswith("Q_") and use_lvl.sum() > 2:
                lr = linregress(oxygen[use_lvl], gas[use_lvl])
                ols_slope, ols_r2 = float(lr.slope), float(lr.rvalue ** 2)
            delta_gas = gas[ends] - gas[ends - width]
            rho20 = np.nan
            if len(ends) > 1 and np.ptp(delta_oxygen) and np.ptp(delta_gas):
                rho20 = float(spearmanr(delta_oxygen, delta_gas).statistic)
            peak_rows.append(dict(
                att=i, target=target, level_rho=float(lvl_rho), rho_20s=rho20,
                n_windows=len(ends), peak_oxygen_share=peak_share,
                ols_slope=ols_slope, ols_r2=ols_r2,
            ))

    # 10-fold LOHO across three grids
    common = {i: (f.oxygen <= OXYGEN_MAX).to_numpy() & f.observed.to_numpy()
              for i, f in frames.items()}
    predictions = {}
    primary_curve = None
    for dx, dt in ((50, 10), (100, 20), (200, 40)):
        oxygen_nodes = {i: _relation_nodes(f, "oxygen", dx) for i, f in frames.items()}
        time_nodes = {i: _relation_nodes(f, "t_s", dt) for i, f in frames.items()}
        if dx == 100:
            groups = pd.concat(oxygen_nodes.values()).groupby(level=0)
            pc = groups.median().loc[groups.size() >= 3].copy()
            pc[TARGETS[2:]] = pc[TARGETS[2:]].cummax()
            primary_curve = pc.rename_axis("oxygen").reset_index()
        for i, frame in frames.items():
            training_ids = sorted(frames.keys() - {i})
            oxygen, time = frame.oxygen.to_numpy(), frame.t_s.to_numpy()
            by_oxygen = _curve_predictions(oxygen_nodes, training_ids, oxygen)
            by_time = _curve_predictions(time_nodes, training_ids, time)
            integrated = cumulative_trapezoid(by_oxygen[:, :2], time, axis=0, initial=0.0)
            models = dict(
                oxygen_curve=by_oxygen, time_curve=by_time,
                oxygen_affine=_affine_predictions(frames, training_ids, oxygen),
                integrated_oxygen_curve=np.column_stack([by_oxygen[:, :2], integrated]),
            )
            predictions[dx, dt, i] = models
            for pred in models.values():
                common[i] &= np.isfinite(pred).all(axis=1)

    folds = []
    for (dx, dt, i), models in predictions.items():
        frame, mask = frames[i], common[i]
        for model, pred in models.items():
            for j, target in enumerate(TARGETS):
                actual = frame[target].to_numpy()[mask]
                error = pred[mask, j] - actual
                sse = float(error @ error)
                folds.append(dict(
                    dx=dx, dt=dt, model=model, target=target,
                    n_scored=len(actual), n_x_range=int((frame.oxygen <= OXYGEN_MAX).sum()),
                    mae=float(np.abs(error).mean()), rmse=float(np.sqrt(sse / len(actual))),
                    r2=float(1.0 - sse / np.sum((actual - actual.mean()) ** 2)),
                    sse=sse, sum_y=float(actual.sum()), sum_y2=float(actual @ actual),
                ))
    groups = pd.DataFrame(folds).groupby(["dx", "dt", "model", "target"])
    summary = groups.agg(
        macro_mae=("mae", "mean"), median_heat_mae=("mae", "median"),
        worst_heat_mae=("mae", "max"), macro_rmse=("rmse", "mean"),
        macro_r2=("r2", "mean"), n_scored=("n_scored", "sum"), n_x_range=("n_x_range", "sum"),
    )
    summary["pooled_r2"] = 1.0 - groups.sse.sum() / (
        groups.sum_y2.sum() - groups.sum_y.sum() ** 2 / summary.n_scored
    )
    return pd.DataFrame(peak_rows), summary.reset_index(), primary_curve


def _smooth_profile(x, y, use):
    def sigmoid(p):
        return p[0] + p[1] * expit((x - p[2]) / p[3])

    p = least_squares(
        lambda z: (sigmoid(z) - y)[use], [0.0, 1.0, 0.16, 0.05],
        bounds=([-np.inf, -np.inf, 0.0, 0.008], [np.inf, np.inf, 1.0, 0.4]),
    ).x
    knots = np.linspace(0.1, 0.9, 9)
    X = np.column_stack([np.ones(len(x)), x, x * x, *[np.maximum(x - k, 0.0) ** 3 for k in knots]])
    ridge = np.diag([1e-8] * 3 + [0.002] * len(knots))
    beta = np.linalg.solve(X[use].T @ X[use] + ridge, X[use].T @ (y[use] - sigmoid(p)[use]))
    return sigmoid(p) + X @ beta


def _corr(x, y):
    if len(x) < 3 or min(np.std(x), np.std(y)) < 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def analyze_stage_mechanisms(segments, fits, delay_params_by_att):
    """Delay-aligned Stage I/II/III decomposition, PCR, eta_O, Jacobian & calculus identity."""
    rows = []
    details = {}
    for s in segments:
        if s.segment_id != 0:
            continue
        f = fits[s.att, 0]
        p_raw = delay_params_by_att[s.att] if isinstance(delay_params_by_att, dict) and s.att in delay_params_by_att else delay_params_by_att
        p = Plug(**p_raw) if isinstance(p_raw, dict) else p_raw
        trans = Transport(f.o2)
        t = s.t
        det = trans.forward(t, p)
        valid = s.supported(t) & s.supported(det)
        if valid.sum() < 20:
            continue
        src = t[valid]
        det_v = det[valid]
        v = f.o2.volume(src)
        origin = float(f.o2.volume(t[0]))
        span = float(f.o2.volume(t[-1]) - origin)
        progress = (v - origin) / max(span, 1e-9)
        stage = blow_stage(v, origin, span)

        before = {
            "q_CO2": f.co2(src), "q_CO": f.co(src),
            "Q_CO2": f.co2.volume(src), "Q_CO": f.co.volume(src),
        }
        after = {
            "q_CO2": f.co2(det_v), "q_CO": f.co(det_v),
            "Q_CO2": f.co2.volume(det_v), "Q_CO": f.co.volume(det_v),
        }
        jac = ((f.o2(src) + p.q0) / np.maximum(f.o2(det_v - p.tau0) + p.q0, 1e-12)
               if p.V_eff > 0 else np.ones(len(src)))
        carbon, pcr, oxygen = gas_quantities(after["q_CO2"], after["q_CO"])
        good = f.o2(src) > 0.5
        eta = np.divide(oxygen * jac, f.o2(src), where=good, out=np.full_like(src, np.nan))
        eta_fit = _smooth_profile(progress, eta, good)
        c_fit = _smooth_profile(progress, carbon * jac, np.ones(len(src), bool))
        pcr_fit = (np.clip(_smooth_profile(progress, pcr, np.isfinite(pcr)), 0.0, 1.0)
                   if np.isfinite(pcr).sum() >= 12 else np.full_like(pcr, np.nan))

        # Independent central-difference verification of Jacobian & dQ_C/dV identity
        h = 0.025
        lo, hi = src - h, src + h
        dl, dh = trans.forward(lo, p), trans.forward(hi, p)
        calc = good & s.supported(lo) & s.supported(hi) & s.supported(dl) & s.supported(dh)
        num_jac = (dh[calc] - dl[calc]) / (2.0 * h)
        jac_err = np.abs(num_jac - jac[calc])
        num_dqdv = ((f.co2.volume(dh[calc]) + f.co.volume(dh[calc])) -
                    (f.co2.volume(dl[calc]) + f.co.volume(dl[calc]))) / (
                    f.o2.volume(hi[calc]) - f.o2.volume(lo[calc]))
        ana_dqdv = carbon[calc] * jac[calc] / f.o2(src[calc])
        calc_err = np.abs(num_dqdv - ana_dqdv)

        pairs = np.diff(np.flatnonzero(valid)) == 1
        for st_idx in (1, 2, 3):
            m = stage == st_idx
            keep = pairs & m[1:] & m[:-1]
            for j in np.flatnonzero(s.gap_after):
                for ax in (src, det_v):
                    keep &= ~((ax[:-1] < t[j + 1]) & (ax[1:] > t[j]))
            dv = float(np.diff(v)[keep].sum())
            dq_co2 = float(np.diff(after["Q_CO2"])[keep].sum())
            dq_co = float(np.diff(after["Q_CO"])[keep].sum())
            r_co2 = dq_co2 / dv if dv > 0 else np.nan
            r_co = dq_co / dv if dv > 0 else np.nan
            r_o_eq = r_co2 + 0.5 * r_co if dv > 0 else np.nan
            r_c = r_co2 + r_co if dv > 0 else np.nan
            pcr_st = pcr[m & np.isfinite(pcr)]
            rows.append(dict(
                att=s.att, heat_no=s.heat_no, group=s.group, stage=f"Stage_{st_idx}",
                n_obs=int(m.sum()), source_oxygen_m3=dv,
                ratio_Q_CO2_per_O2=r_co2, ratio_Q_CO_per_O2=r_co,
                ratio_apparent_O_eq=r_o_eq, ratio_carbon_per_O2=r_c,
                median_PCR=float(np.median(pcr_st)) if len(pcr_st) else np.nan,
                corr_q_CO2_unaligned=_corr(v[m], before["q_CO2"][m]),
                corr_q_CO2_aligned=_corr(v[m], after["q_CO2"][m]),
                corr_q_CO_unaligned=_corr(v[m], before["q_CO"][m]),
                corr_q_CO_aligned=_corr(v[m], after["q_CO"][m]),
                calculus_p99_err=np.nan, jacobian_p99_err=np.nan,
            ))

        rows.append(dict(
            att=s.att, heat_no=s.heat_no, group=s.group, stage="All",
            n_obs=int(len(src)), source_oxygen_m3=span,
            ratio_Q_CO2_per_O2=float((after["Q_CO2"][-1] - after["Q_CO2"][0]) / max(span, 1e-9)),
            ratio_Q_CO_per_O2=float((after["Q_CO"][-1] - after["Q_CO"][0]) / max(span, 1e-9)),
            ratio_apparent_O_eq=float(((after["Q_CO2"][-1] - after["Q_CO2"][0]) + 0.5 * (after["Q_CO"][-1] - after["Q_CO"][0])) / max(span, 1e-9)),
            ratio_carbon_per_O2=float(((after["Q_CO2"][-1] - after["Q_CO2"][0]) + (after["Q_CO"][-1] - after["Q_CO"][0])) / max(span, 1e-9)),
            median_PCR=float(np.nanmedian(pcr)),
            corr_q_CO2_unaligned=_corr(v, before["q_CO2"]),
            corr_q_CO2_aligned=_corr(v, after["q_CO2"]),
            corr_q_CO_unaligned=_corr(v, before["q_CO"]),
            corr_q_CO_aligned=_corr(v, after["q_CO"]),
            calculus_p99_err=float(np.quantile(calc_err, 0.99)) if len(calc_err) else np.nan,
            jacobian_p99_err=float(np.quantile(jac_err, 0.99)) if len(jac_err) else np.nan,
        ))
        details[s.att] = dict(
            V_src=v, origin=origin, span=span, stage=stage,
            q_C_source=carbon * jac, c_fit=c_fit,
            PCR=pcr, pcr_fit=pcr_fit,
            eta=eta, eta_fit=eta_fit,
            V_calc=v[calc], calc_err=calc_err, calc_p99=float(np.quantile(calc_err, 0.99)) if len(calc_err) else np.nan,
            jac_p99=float(np.quantile(jac_err, 0.99)) if len(jac_err) else np.nan,
            delay_params=asdict(p),
        )
    return pd.DataFrame(rows), details
