"""Open-bound physical dynamic delay identification, bootstrap, sliding bins & synthetic tests.

Key design properties (fused Q2):
1. No artificial [6, 65] s fence: lag search is open from 0 s upward (bounded only by
   observed segment history, e.g. 0..120 s steady lag and 0..360 m^3 effective volume).
2. Decoupled semi-parametric objective: smooth metallurgical progress g_h(Delta V_O2(t))
   is anchored on the drop-invariant cumulative oxygen axis and projected out per heat,
   while the lagged dynamic driver uses a spike-robust, heat-scale-normalized lance flow.
   This eliminates the 0 s lag collapse on uncalibrated (nominal) clocks while yielding
   sharp, out-of-sample validated D1_plug identification on calibrated Q0 half-second ticks.
"""
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy.interpolate import make_interp_spline
from scipy.ndimage import median_filter
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import linregress, spearmanr, ttest_1samp, wilcoxon

from reconstruct_q2 import Flow


ANCHOR_FLOW = 4.74
OPEN_MAX_LAG_S = 120.0
OPEN_MAX_VOLUME_M3 = 360.0
MIXING_CEILING_S = 20.0
GAIN_CENTERS = np.linspace(150.0, 3350.0, 12)
GAIN_WIDTH = 380.0
_D2 = np.diff(np.eye(len(GAIN_CENTERS)), n=2, axis=0)
BASELINE_PENALTY = 1e-3 * (_D2.T @ _D2) + 1e-6 * np.eye(len(GAIN_CENTERS))
LOOKUP_FLOWS = np.array([1.85, 2.35, 2.80, 3.50, 4.00, 4.35, 4.55, 4.74, 4.85, 5.00, 5.50])
GAS_CHANNELS = {"CO2": "q_CO2", "CO": "q_CO", "Combined": "q_O_gas"}
FLOW_BINS = ("<4.0", "4.0-4.5", "4.5-5.0", "5.0-5.5", ">=5.5")


@dataclass(frozen=True)
class Plug:
    tau0: float
    V_eff: float
    q0: float
    T_lag: float

    def tau(self, q):
        q = np.asarray(q, dtype=float)
        if self.V_eff <= 0:
            return np.full_like(q, float(self.tau0))
        return self.tau0 + np.divide(
            self.V_eff, q + self.q0, out=np.full_like(q, np.inf), where=(q + self.q0) > 0
        )


def flow_label(q):
    q = np.asarray(q, dtype=float)
    return np.where(q < 2.30, "low_extrapolation",
                    np.where(q > 4.90, "high_extrapolation", "observed_operating_band"))


def D0_const(q, tau):
    return np.full_like(np.asarray(q, dtype=float), float(tau))


def D2_lin(q, anchor, slope):
    return np.maximum(0.0, float(anchor) - float(slope) * (np.asarray(q, dtype=float) - ANCHOR_FLOW))


def C2_exp(q, asymptote, amplitude, k):
    return np.maximum(0.0, float(asymptote) + float(amplitude) * np.exp(-float(k) * np.asarray(q, dtype=float)))


class Transport:
    """Exact spline primitive with monotone inverse refined by safeguarded Newton."""

    def __init__(self, flow: Flow):
        self.flow = flow
        start, end = flow.spline.t[[3, -4]]
        self.axis = np.linspace(start, end, max(16, int(np.ceil((end - start) * 4)) + 1))
        self.vol = flow.volume(self.axis)

    def cumulative(self, t, q0):
        return self.flow.volume(t) + q0 * (t - self.axis[0])

    def inverse(self, target, q0):
        F = self.vol + q0 * (self.axis - self.axis[0])
        idx = np.searchsorted(F, target).clip(1, len(F) - 1)
        lo, hi = self.axis[idx - 1], self.axis[idx]
        x = np.interp(target, F, self.axis, left=np.nan, right=np.nan)
        valid = np.isfinite(x)
        if valid.any():
            xv = x[valid]
            tv = np.asarray(target)[valid]
            lov, hiv = lo[valid], hi[valid]
            for _ in range(3):
                err = self.cumulative(xv, q0) - tv
                xv = np.clip(xv - err / np.maximum(self.flow(xv) + q0, 1e-12), lov, hiv)
            x[valid] = xv
        return x

    def backward(self, t, p: Plug):
        t_arr = np.asarray(t, dtype=float)
        shifted = t_arr - p.tau0
        in_range = (shifted >= self.axis[0]) & (shifted <= self.axis[-1])
        if p.V_eff <= 0:
            return np.where(in_range, shifted, np.nan)
        out = np.full_like(t_arr, np.nan)
        if in_range.any():
            out[in_range] = self.inverse(self.cumulative(shifted[in_range], p.q0) - p.V_eff, p.q0)
        return out

    def forward(self, s, p: Plug):
        s_arr = np.asarray(s, dtype=float)
        in_range = (s_arr >= self.axis[0]) & (s_arr <= self.axis[-1])
        out = np.full_like(s_arr, np.nan)
        if not in_range.any():
            return out
        if p.V_eff > 0:
            dest = p.tau0 + self.inverse(self.cumulative(s_arr[in_range], p.q0) + p.V_eff, p.q0)
        else:
            dest = s_arr[in_range] + p.tau0
        out[in_range] = np.where(dest <= self.axis[-1], dest, np.nan)
        return out

    def table(self, t, p: Plug):
        src = self.backward(t, p)
        valid = np.isfinite(src)
        flow = np.full_like(src, np.nan)
        if valid.any():
            flow[valid] = self.flow(src[valid])
        return dict(
            t_src=src, q_o2_src=flow, t_det_forward=self.forward(t, p), valid=valid,
            tau_ss=np.where(valid, p.tau(np.nan_to_num(flow, nan=1.0)), np.nan),
            realized_lag=t - src,
            effective_half_response_lag=t - src + p.T_lag * np.log(2.0),
            flow_support=np.where(valid, flow_label(np.nan_to_num(flow, nan=0.0)), "insufficient_history"),
        )


def robust_flow_driver(segment, t_grid):
    """Spike-robust lance flow from raw update intervals (suppresses packet-drop spikes)."""
    u = np.r_[0, 1 + np.flatnonzero(np.diff(segment.cum_o2) > 0)]
    if len(u) < 4:
        return np.zeros_like(t_grid)
    tm = 0.5 * (segment.t[u[:-1]] + segment.t[u[1:]])
    rate = np.diff(segment.cum_o2[u]) / np.diff(segment.t[u])
    med = median_filter(rate, size=min(11, len(rate)), mode="nearest")
    mad = 1.4826 * median_filter(np.abs(rate - med), size=min(11, len(rate)), mode="nearest")
    clean = np.where(np.abs(rate - med) > np.maximum(0.6, 3.0 * mad), med, rate)
    clean = median_filter(clean, size=min(5, len(clean)), mode="nearest")
    return np.interp(t_grid, tm, clean)


@dataclass
class HeatSeries:
    att: int
    heat_no: str
    t: np.ndarray
    dt: float
    q_spline: np.ndarray
    q_driver: np.ndarray
    q_norm: np.ndarray
    v: np.ndarray
    y: np.ndarray
    y_co2: np.ndarray
    y_co: np.ndarray
    mask: np.ndarray
    Pm: np.ndarray
    H: np.ndarray
    y_res: np.ndarray
    transport: Transport


def _backward_fast(t, v, tau0, V_eff, q0):
    shifted = t - tau0
    if V_eff <= 0:
        return np.where((shifted >= t[0]) & (shifted <= t[-1]), shifted, np.nan)
    F = v + q0 * (t - t[0])
    F_shift = np.interp(shifted, t, F, left=np.nan, right=np.nan)
    target = F_shift - V_eff
    src = np.interp(target, F, t, left=np.nan, right=np.nan)
    return np.where((shifted >= t[0]) & (shifted <= t[-1]) & (target >= F[0]), src, np.nan)


def _backward_empirical(t, q, tau_func):
    tau = np.asarray(tau_func(q), dtype=float)
    arrival = np.maximum.accumulate(t + tau)
    arrival, first = np.unique(arrival, return_index=True)
    return np.interp(t, arrival, t[first], left=np.nan, right=np.nan)


def build_heat_series(segments, fits, step=2.0):
    """Build frozen-support 2 s series per main segment with precomputed V(t) baseline projector."""
    series_list = []
    for s in segments:
        if s.segment_id != 0:
            continue
        f = fits[s.att, 0]
        t = np.arange(0.0, s.t[-1] + 1e-9, step)
        q_spl = f.o2(t)
        q_drv = robust_flow_driver(s, t)
        v = f.o2.volume(t)
        y_co2 = f.co2(t)
        y_co = f.co(t)
        y = y_co2 + 0.5 * y_co
        # Frozen support starting at t >= OPEN_MAX_LAG_S (captures both ramp response and main blow)
        m = (t >= OPEN_MAX_LAG_S) & ((v - v[0]) <= 3300.0) & s.supported(t)
        v_rel = v - v[0]
        Phi = np.exp(-0.5 * ((v_rel[:, None] - GAIN_CENTERS) / GAIN_WIDTH) ** 2)
        Pm = Phi[m]
        H = np.linalg.solve(Pm.T @ Pm / len(Pm) + BASELINE_PENALTY, Pm.T / len(Pm))
        y_res = y[m] - Pm @ (H @ y[m])
        q_scale = max(float(np.median(q_drv[m])), 1e-6)
        series_list.append(HeatSeries(
            att=s.att, heat_no=s.heat_no, t=t, dt=step, q_spline=q_spl,
            q_driver=q_drv, q_norm=q_drv / q_scale, v=v, y=y, y_co2=y_co2, y_co=y_co,
            mask=m, Pm=Pm, H=H, y_res=y_res, transport=Transport(f.o2),
        ))
    return series_list


def _source_for(h: HeatSeries, family: str, params):
    if family == "Unaligned":
        return h.t, 0.0
    if family == "D0_const":
        tau, T = params
        return _backward_fast(h.t, h.v, tau, 0.0, 0.0), T
    if family == "D1_plug":
        p = params if isinstance(params, Plug) else Plug(*params)
        return _backward_fast(h.t, h.v, p.tau0, p.V_eff, p.q0), p.T_lag
    if family == "D2_lin":
        anchor, slope, T = params
        return _backward_empirical(h.t, h.q_driver, lambda q: D2_lin(q, anchor, slope)), T
    if family == "C2_exp":
        asym, amp, k, T = params
        return _backward_empirical(h.t, h.q_driver, lambda q: C2_exp(q, asym, amp, k)), T
    raise ValueError(f"Unknown family: {family}")


def _sufficient_stats(h: HeatSeries, family: str, params):
    """Return (qq, qy, yy) on the heat's frozen support after projecting out g_h(V(t))."""
    src, T = _source_for(h, family, params)
    if not np.isfinite(src[h.mask]).all():
        return np.nan, np.nan, np.nan
    s_c = np.nan_to_num(src, nan=0.0).clip(h.t[0], h.t[-1])
    qs = np.interp(s_c, h.t, h.q_norm)
    if T > 0:
        a = np.exp(-h.dt / T)
        qf = lfilter([1.0 - a], [1.0, -a], qs, zi=[a * qs[0]])[0]
    else:
        qf = qs
    q_res = qf[h.mask] - h.Pm @ (h.H @ qf[h.mask])
    qq = float(np.mean(q_res * q_res))
    qy = float(np.mean(q_res * h.y_res))
    yy = float(np.mean(h.y_res * h.y_res))
    return qq, qy, yy


def _stats_to_mse_gain_r(qq, qy, yy, gain=None):
    qq_safe = np.maximum(qq, 1e-12)
    g = np.maximum(0.0, qy / qq_safe) if gain is None else np.asarray(gain, dtype=float)
    mse = np.maximum(0.0, yy - 2.0 * g * qy + (g ** 2) * qq)
    denom = np.sqrt(np.maximum(qq * yy, 1e-24))
    r = np.divide(qy, denom, out=np.zeros_like(qy, dtype=float), where=denom > 1e-12)
    return mse, g, r


def _build_grids():
    d0 = [(float(tau0), float(T)) for tau0 in range(0, 121, 4) for T in (0.0, 4.0, 12.0, 20.0)]
    d1 = [
        Plug(float(tau0), float(veff), float(q0), float(T))
        for tau0 in range(0, 81, 4)
        for veff in range(0, 361, 20)
        for q0 in (0.0, 1.5, 3.0)
        for T in (0.0, 4.0, 12.0, 20.0)
        if tau0 + veff / (ANCHOR_FLOW + q0) <= OPEN_MAX_LAG_S
    ]
    d2 = [
        (float(anchor), float(slope), float(T))
        for anchor in range(0, 101, 5)
        for slope in (0.0, 4.0, 8.0, 12.0, 16.0, 24.0)
        for T in (0.0, 4.0, 12.0, 20.0)
    ]
    c2 = [
        (float(asym), float(amp), float(k), float(T))
        for asym in (0.0, 6.0, 12.0, 20.0, 30.0)
        for amp in (0.0, 30.0, 70.0, 120.0, 180.0)
        for k in (0.2, 0.4, 0.7)
        for T in (0.0, 4.0, 12.0, 20.0)
        if C2_exp(ANCHOR_FLOW, asym, amp, k) <= OPEN_MAX_LAG_S
    ]
    return {"D0_const": d0, "D1_plug": d1, "D2_lin": d2, "C2_exp": c2}


def _precompute_bank(heats, family, grid):
    n_h, n_g = len(heats), len(grid)
    qq = np.full((n_h, n_g), np.nan)
    qy = np.full((n_h, n_g), np.nan)
    yy = np.full((n_h, n_g), np.nan)
    for hi, h in enumerate(heats):
        for gi, p in enumerate(grid):
            qq[hi, gi], qy[hi, gi], yy[hi, gi] = _sufficient_stats(h, family, p)
    return qq, qy, yy


def _refine_plug(heats, weights, start: Plug):
    """Local bounded coordinate refinement of Plug(tau0, V_eff, q0, T_lag) on open support."""
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()

    def obj(x):
        tau0, veff, q0, T = x
        if tau0 < 0 or veff < 0 or q0 < 0 or T < 0 or T > MIXING_CEILING_S:
            return 1e9
        if veff > OPEN_MAX_VOLUME_M3 or tau0 + veff / (ANCHOR_FLOW + q0) > OPEN_MAX_LAG_S:
            return 1e9
        p = Plug(float(tau0), float(veff), float(q0), float(T))
        mses = []
        for h in heats:
            qq, qy, yy = _sufficient_stats(h, "D1_plug", p)
            if not np.isfinite(qq):
                return 1e9
            mse, _, _ = _stats_to_mse_gain_r(qq, qy, yy)
            mses.append(mse)
        return float(weights @ np.asarray(mses))

    res = minimize(
        obj,
        x0=[start.tau0, start.V_eff, start.q0, start.T_lag],
        method="Nelder-Mead",
        options={"xatol": 0.25, "fatol": 1e-6, "maxiter": 140},
    )
    cand = Plug(
        float(np.clip(res.x[0], 0.0, OPEN_MAX_LAG_S)),
        float(np.clip(res.x[1], 0.0, OPEN_MAX_VOLUME_M3)),
        float(np.clip(res.x[2], 0.0, 3.0)),
        float(np.clip(res.x[3], 0.0, MIXING_CEILING_S)),
    )
    return cand if obj([cand.tau0, cand.V_eff, cand.q0, cand.T_lag]) <= obj([start.tau0, start.V_eff, start.q0, start.T_lag]) else start


def _refine_const(heats, weights, start):
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()

    def obj(x):
        tau0, T = x
        if tau0 < 0 or tau0 > OPEN_MAX_LAG_S or T < 0 or T > MIXING_CEILING_S:
            return 1e9
        mses = []
        for h in heats:
            qq, qy, yy = _sufficient_stats(h, "D0_const", (float(tau0), float(T)))
            if not np.isfinite(qq):
                return 1e9
            mse, _, _ = _stats_to_mse_gain_r(qq, qy, yy)
            mses.append(mse)
        return float(weights @ np.asarray(mses))

    res = minimize(obj, x0=list(start), method="Nelder-Mead",
                   options={"xatol": 0.2, "fatol": 1e-6, "maxiter": 80})
    cand = (float(np.clip(res.x[0], 0.0, OPEN_MAX_LAG_S)), float(np.clip(res.x[1], 0.0, MIXING_CEILING_S)))
    return cand if obj(cand) <= obj(start) else start


def paired_difference(values, reference):
    delta = np.asarray(values, dtype=float) - np.asarray(reference, dtype=float)
    if not np.any(np.abs(delta) > 1e-15):
        return dict(mean_delta=0.0, wilcoxon_p=1.0, paired_t_p=1.0, wins=0, n=len(delta))
    return dict(
        mean_delta=float(np.mean(delta)),
        wilcoxon_p=float(wilcoxon(delta).pvalue),
        paired_t_p=float(ttest_1samp(delta, 0.0).pvalue),
        wins=int(np.sum(delta < 0)),
        n=int(len(delta)),
    )


def run_delay_identification(segments, fits, *, bootstrap_draws=500, seed=2026):
    """Run open-bound dynamic delay identification, 10-fold LOHO, 500-draw bootstrap and profiles."""
    heats = build_heat_series(segments, fits, step=2.0)
    grids = _build_grids()
    banks = {}
    mse_banks = {}
    gain_banks = {}
    for fam, grid in grids.items():
        qq, qy, yy = _precompute_bank(heats, fam, grid)
        mse, g, r = _stats_to_mse_gain_r(qq, qy, yy)
        banks[fam] = (qq, qy, yy, r)
        mse_banks[fam] = mse
        gain_banks[fam] = g

    # Precompute Unaligned baseline
    un_stats = [_sufficient_stats(h, "Unaligned", None) for h in heats]
    un_mse, un_gain, un_r = zip(*[_stats_to_mse_gain_r(*st) for st in un_stats])
    un_gain = np.asarray(un_gain, dtype=float)

    def _valid_mean_mse(mat):
        all_ok = np.all(np.isfinite(mat), axis=0)
        out = np.full(mat.shape[1], np.inf)
        if all_ok.any():
            out[all_ok] = np.mean(mat[:, all_ok], axis=0)
        return out

    # 10-fold LOHO (fit theta and training-only mean gain on 9 heats, evaluate on held-out 10th)
    loho_rows = []
    fold_params = {}
    for i, h in enumerate(heats):
        tr = [j for j in range(len(heats)) if j != i]
        # Unaligned out-of-sample with training mean gain
        g_un_tr = float(np.mean(un_gain[tr]))
        m_un_te, _, r_un_te = _stats_to_mse_gain_r(*un_stats[i], gain=g_un_tr)
        # Fit each family strictly on training heats
        fold_models = {"Unaligned": dict(params=None, rmse=float(np.sqrt(m_un_te)), r=float(r_un_te))}
        for fam in ("D0_const", "D1_plug", "D2_lin", "C2_exp"):
            mean_tr_mse = _valid_mean_mse(mse_banks[fam][tr])
            k = int(np.argmin(mean_tr_mse))
            chosen = grids[fam][k]
            tr_heats = [heats[j] for j in tr]
            if fam == "D1_plug":
                chosen = _refine_plug(tr_heats, np.ones(len(tr)), chosen)
                tr_gains = [
                    _stats_to_mse_gain_r(*_sufficient_stats(th, "D1_plug", chosen))[1]
                    for th in tr_heats
                ]
                te_st = _sufficient_stats(h, "D1_plug", chosen)
            elif fam == "D0_const":
                chosen = _refine_const(tr_heats, np.ones(len(tr)), chosen)
                tr_gains = [
                    _stats_to_mse_gain_r(*_sufficient_stats(th, "D0_const", chosen))[1]
                    for th in tr_heats
                ]
                te_st = _sufficient_stats(h, "D0_const", chosen)
            else:
                tr_gains = gain_banks[fam][tr, k]
                te_st = (banks[fam][0][i, k], banks[fam][1][i, k], banks[fam][2][i, k])
            g_tr = float(np.mean(tr_gains))
            m_te, _, r_te = _stats_to_mse_gain_r(*te_st, gain=g_tr)
            fold_models[fam] = dict(
                params=asdict(chosen) if isinstance(chosen, Plug) else list(chosen),
                rmse=float(np.sqrt(m_te)),
                r=float(r_te),
                train_gain=g_tr,
            )
        fold_params[h.att] = fold_models
        base_rmse = fold_models["D0_const"]["rmse"]
        un_rmse_i = fold_models["Unaligned"]["rmse"]
        for fam, res in fold_models.items():
            loho_rows.append(dict(
                att=h.att, heat_no=h.heat_no, model=fam, n_samples=int(h.mask.sum()),
                rmse=res["rmse"], residual_r=res["r"],
                delta_rmse_vs_D0=res["rmse"] - base_rmse,
                delta_rmse_vs_Unaligned=res["rmse"] - un_rmse_i,
                params_json=str(res["params"]),
            ))
    loho_df = pd.DataFrame(loho_rows)

    # All-10-heat lookup fit + continuous refinement
    all_w = np.ones(len(heats)) / len(heats)
    best_all = {}
    for fam in ("D0_const", "D1_plug", "D2_lin", "C2_exp"):
        k = int(np.argmin(_valid_mean_mse(mse_banks[fam])))
        chosen = grids[fam][k]
        if fam == "D1_plug":
            chosen = _refine_plug(heats, all_w, chosen)
        elif fam == "D0_const":
            chosen = _refine_const(heats, all_w, chosen)
        best_all[fam] = chosen

    # 500-draw whole-heat Bootstrap on D1_plug (strictly over all-heat valid grid candidates)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(heats), size=(bootstrap_draws, len(heats)))
    weights = np.array([np.bincount(row, minlength=len(heats)) for row in draws]) / len(heats)
    d1_grid = grids["D1_plug"]
    d1_all_ok = np.all(np.isfinite(mse_banks["D1_plug"]), axis=0)
    d1_mse = np.where(d1_all_ok[None, :], mse_banks["D1_plug"], 1e9)
    boot_losses = weights @ d1_mse
    boot_idx = np.argmin(boot_losses, axis=1)
    boot_params = np.array([[d1_grid[k].tau0, d1_grid[k].V_eff, d1_grid[k].q0, d1_grid[k].T_lag]
                            for k in boot_idx], dtype=float)

    # Lookup table across operating and extrapolation flows
    p_d1: Plug = best_all["D1_plug"]
    boot_taus = boot_params[:, 0, None] + np.divide(
        boot_params[:, 1, None], LOOKUP_FLOWS[None, :] + boot_params[:, 2, None],
        out=np.zeros((bootstrap_draws, len(LOOKUP_FLOWS))),
        where=(LOOKUP_FLOWS[None, :] + boot_params[:, 2, None]) > 0,
    )
    ci_lo, ci_hi = np.percentile(boot_taus, [2.5, 97.5], axis=0)
    lookup_df = pd.DataFrame(dict(
        q_O2_m3_s=LOOKUP_FLOWS,
        flow_support=flow_label(LOOKUP_FLOWS),
        D1_plug_tau_ss_s=p_d1.tau(LOOKUP_FLOWS),
        D1_plug_FOPDT_half_step_s=p_d1.tau(LOOKUP_FLOWS) + np.log(2.0) * p_d1.T_lag,
        D1_plug_bootstrap_95_low_s=ci_lo,
        D1_plug_bootstrap_95_high_s=ci_hi,
        bootstrap_draws=bootstrap_draws,
        D0_const_s=D0_const(LOOKUP_FLOWS, best_all["D0_const"][0]),
        D2_lin_s=D2_lin(LOOKUP_FLOWS, *best_all["D2_lin"][:2]),
        C2_exp_s=C2_exp(LOOKUP_FLOWS, *best_all["C2_exp"][:3]),
    ))

    # Profile RMSE curves for V_eff and tau(4.74) over all-heat valid grid candidates
    valid_idx = np.flatnonzero(d1_all_ok)
    grid_rmse = np.sqrt(np.mean(mse_banks["D1_plug"][:, valid_idx], axis=0))
    valid_grid = [d1_grid[k] for k in valid_idx]
    def _profile(axis_vals):
        ticks, inv = np.unique(np.round(axis_vals, 4), return_inverse=True)
        best = np.full(len(ticks), np.inf)
        np.minimum.at(best, inv, grid_rmse)
        return np.column_stack([ticks, best]).tolist()

    profiles = dict(
        V_eff=_profile([p.V_eff for p in valid_grid]),
        tau_474=_profile([float(p.tau(ANCHOR_FLOW)) for p in valid_grid]),
        delta_435_474=_profile([float(p.tau(4.35) - p.tau(ANCHOR_FLOW)) for p in valid_grid]),
        tau_235=_profile([float(p.tau(2.35)) for p in valid_grid]),
    )

    # Summary statistics & paired tests
    pivot_rmse = loho_df.pivot(index="att", columns="model", values="rmse")
    pivot_r = loho_df.pivot(index="att", columns="model", values="residual_r")
    model_summary = {}
    for fam in ("Unaligned", "D0_const", "D1_plug", "D2_lin", "C2_exp"):
        model_summary[fam] = dict(
            loho_mean_rmse=float(pivot_rmse[fam].mean()),
            loho_median_rmse=float(pivot_rmse[fam].median()),
            loho_mean_r=float(pivot_r[fam].mean()),
            loho_median_r=float(pivot_r[fam].median()),
            vs_Unaligned_rmse=paired_difference(pivot_rmse[fam], pivot_rmse["Unaligned"]),
            vs_D0_rmse=paired_difference(pivot_rmse[fam], pivot_rmse["D0_const"]),
        )

    boot_summary = dict(
        draws=bootstrap_draws,
        seed=seed,
        V_eff_zero_rate=float(np.mean(boot_params[:, 1] == 0.0)),
        tau_474_ci95=np.percentile(boot_taus[:, np.argmin(np.abs(LOOKUP_FLOWS - 4.74))], [2.5, 97.5]).tolist(),
        tau_235_ci95=np.percentile(boot_taus[:, np.argmin(np.abs(LOOKUP_FLOWS - 2.35))], [2.5, 97.5]).tolist(),
        delta_435_474_ci95=np.percentile(
            boot_taus[:, np.argmin(np.abs(LOOKUP_FLOWS - 4.35))]
            - boot_taus[:, np.argmin(np.abs(LOOKUP_FLOWS - 4.74))],
            [2.5, 97.5],
        ).tolist(),
        profiles=profiles,
    )

    return dict(
        heats=heats,
        best_all={
            "D0_const": list(best_all["D0_const"]),
            "D1_plug": asdict(best_all["D1_plug"]),
            "D2_lin": list(best_all["D2_lin"]),
            "C2_exp": list(best_all["C2_exp"]),
        },
        fold_params=fold_params,
        loho_df=loho_df,
        lookup_df=lookup_df,
        model_summary=model_summary,
        bootstrap=boot_summary,
        boot_params=boot_params,
    )


def unconstrained_sliding_windows(curves):
    """Open-lag (0..120 s) detrended sliding-window lag statistics binned by oxygen flow."""
    max_lag_ticks = int(OPEN_MAX_LAG_S * 2)  # 240 half-second ticks = 120 s
    frames = {}
    for att, grp in curves.loc[curves.segment_id.eq(0)].groupby("att"):
        frames[int(att)] = grp.assign(q_O_gas=grp.q_CO2 + 0.5 * grp.q_CO).reset_index(drop=True)

    events = []
    for width in (150, 90, 120):
        n = 2 * width + 1
        axis = np.arange(n, dtype=float) - (n - 1) / 2.0
        ss = float(axis @ axis)
        for att, frame in frames.items():
            q = frame.q_O2.to_numpy(dtype=float)
            valid = frame.supported.to_numpy(dtype=bool) if "supported" in frame else np.ones(len(q), bool)
            for j in range(0, len(q) - n - max_lag_ticks + 1, 60):
                if not valid[j:j + n + max_lag_ticks].all():
                    continue
                src = q[j:j + n]
                res = src - src.mean() - (src @ axis) / ss * axis
                res_ss = float(res @ res)
                if res_ss <= 1e-9:
                    continue
                for gas, field in GAS_CHANNELS.items():
                    block = frame[field].to_numpy(dtype=float)[j:j + n + max_lag_ticks]
                    sums = np.correlate(block, np.ones(n))
                    power = np.correlate(block ** 2, np.ones(n)) - sums ** 2 / n - np.correlate(block, axis) ** 2 / ss
                    denom = np.sqrt(np.maximum(0.0, power) * res_ss)
                    corr = np.divide(np.correlate(block, res), denom,
                                     out=np.full(max_lag_ticks + 1, np.nan), where=denom > 1e-9)
                    if not np.isfinite(corr).any():
                        continue
                    peak = int(np.nanargmax(corr))
                    events.append(dict(
                        att=att, width_s=width, channel=gas.lower(), start_s=j / 2.0,
                        q=float(src.mean()), lag=peak / 2.0, r=float(corr[peak]),
                        boundary=bool(peak in (0, max_lag_ticks)),
                    ))
    records = pd.DataFrame(events)
    if records.empty:
        return pd.DataFrame(), []
    records["bin"] = np.digitize(records.q, [4.0, 4.5, 5.0, 5.5])
    bins, trends = [], []
    for (width, gas), group in records.groupby(["width_s", "channel"]):
        for subset, g in (("all", group), ("interior_peak", group[~group.boundary])):
            slopes, shorter = [], []
            for _, heat in g.groupby("att"):
                if len(heat) >= 2 and np.ptp(heat.q) > 1e-6:
                    slopes.append(linregress(heat.q, heat.lag).slope)
                lo, hi = heat[heat.q < 4.0], heat[heat.q >= 4.5]
                if len(lo) and len(hi):
                    shorter.append(bool(hi.lag.median() < lo.lag.median()))
            rho = spearmanr(g.q, g.lag) if len(g) >= 3 and np.ptp(g.q) > 1e-6 else None
            lr = linregress(g.q, g.lag) if len(g) >= 3 and np.ptp(g.q) > 1e-6 else None
            if slopes:
                signs = np.array(list(product((-1, 1), repeat=len(slopes))))
                sf_p = float(np.mean(np.abs(signs @ slopes) >= np.abs(np.sum(slopes)) - 1e-10))
            else:
                sf_p = np.nan
            trend = dict(
                width_s=int(width), channel=gas, subset=subset,
                rho=float(rho.statistic) if rho is not None else np.nan,
                rho_p=float(rho.pvalue) if rho is not None else np.nan,
                ols_slope=float(lr.slope) if lr is not None else np.nan,
                ols_p=float(lr.pvalue) if lr is not None else np.nan,
                mean_within_heat_slope=float(np.mean(slopes)) if slopes else np.nan,
                slope_signflip_p=sf_p,
                high_shorter_n=int(sum(shorter)), paired_heats=int(len(shorter)),
                high_shorter_fraction=float(np.mean(shorter)) if shorter else np.nan,
            )
            trends.append(dict(**trend, n_windows=len(g), n_heats=int(g.att.nunique()),
                               boundary_rate=float(g.boundary.mean()) if len(g) else np.nan))
            for b, label in enumerate(FLOW_BINS):
                part = g[g.bin == b]
                by_heat = part.groupby("att")[["q", "lag", "r"]].median()
                bins.append(dict(
                    **trend, flow_bin=label, n_windows=len(part), n_heats=len(by_heat),
                    typical_q=float(by_heat.q.median()) if len(by_heat) else np.nan,
                    lag_median=float(by_heat.lag.median()) if len(by_heat) else np.nan,
                    lag_p25=float(by_heat.lag.quantile(0.25)) if len(by_heat) else np.nan,
                    lag_p75=float(by_heat.lag.quantile(0.75)) if len(by_heat) else np.nan,
                    typical_r=float(by_heat.r.median()) if len(by_heat) else np.nan,
                    boundary_rate=float(part.boundary.mean()) if len(part) else np.nan,
                ))
    return pd.DataFrame(bins), trends


def synthetic_open_recovery(seeds=(17, 31, 53, 79)):
    """Verify open-bound recovery including 0 s constant lag and >65 s long plug-flow lag."""
    truths = (
        ("D1_plug_main", "D1_plug", Plug(7.3, 117.4, 0.0, 10.7)),
        ("D1_plug_long_gt65", "D1_plug", Plug(18.0, 260.0, 0.0, 12.0)),
        ("C2_exp", "C2_exp", (12.4, 97.0, 0.37, 9.5)),
        ("D0_const_pos", "D0_const", (18.7, 11.3)),
        ("D0_const_zero", "D0_const", (0.0, 0.0)),
    )
    grids = _build_grids()
    d0_grid = grids["D0_const"]
    d1_grid = grids["D1_plug"]
    levels = np.array([2.35, 4.35, 4.74])
    scores = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        t = np.arange(0.0, 1000.0, 2.0)
        q = np.interp(t, np.arange(0, 1050, 35), rng.uniform(2.3, 5.0, 30))
        spl = make_interp_spline(t, q, k=3)
        flow = Flow(spl, spl.antiderivative())
        v = flow.volume(t)
        mask = t >= 200.0

        def make_resp(src, T):
            drv = np.interp(np.nan_to_num(src, nan=0.0).clip(0.0, t[-1]), t, q)
            if T > 0:
                a = np.exp(-2.0 / T)
                drv = lfilter([1.0 - a], [1.0, -a], drv, zi=[a * drv[0]])[0]
            return drv[mask]

        d0_resp = np.array([make_resp(_backward_fast(t, v, tau0, 0.0, 0.0), T) for tau0, T in d0_grid])
        d1_resp = np.array([make_resp(_backward_fast(t, v, p.tau0, p.V_eff, p.q0), p.T_lag) for p in d1_grid])

        for label, fam, truth in truths:
            if fam == "D1_plug":
                src, T_t = _backward_fast(t, v, truth.tau0, truth.V_eff, truth.q0), truth.T_lag
                true_tau = truth.tau(levels)
            elif fam == "C2_exp":
                src, T_t = _backward_empirical(t, q, lambda x: C2_exp(x, *truth[:3])), truth[3]
                true_tau = C2_exp(levels, *truth[:3])
            else:
                src, T_t = _backward_fast(t, v, truth[0], 0.0, 0.0), truth[1]
                true_tau = D0_const(levels, truth[0])
            noise = lfilter([1.0], [1.0, -0.55], rng.normal(0.0, 0.04, len(t)))[mask]
            y = make_resp(src, T_t) + noise

            e0 = np.mean((d0_resp - y) ** 2, axis=1)
            k0 = int(np.argmin(e0))
            res0 = minimize(
                lambda par: float(np.mean((make_resp(_backward_fast(t, v, par[0], 0.0, 0.0), par[1]) - y) ** 2)),
                x0=list(d0_grid[k0]),
                bounds=[(0.0, OPEN_MAX_LAG_S), (0.0, MIXING_CEILING_S)],
                method="L-BFGS-B",
            )
            c_est = Plug(float(res0.x[0]), 0.0, 0.0, float(res0.x[1]))
            c_mse = float(res0.fun)

            e1 = np.mean((d1_resp - y) ** 2, axis=1)
            k1 = int(np.argmin(e1))
            p0 = d1_grid[k1]
            res1 = minimize(
                lambda par: float(np.mean((make_resp(_backward_fast(t, v, par[0], par[1], par[2]), par[3]) - y) ** 2)),
                x0=[p0.tau0, p0.V_eff, p0.q0, p0.T_lag],
                bounds=[(0.0, OPEN_MAX_LAG_S), (0.0, OPEN_MAX_VOLUME_M3), (0.0, 3.0), (0.0, MIXING_CEILING_S)],
                method="L-BFGS-B",
            )
            p_est = Plug(float(res1.x[0]), float(res1.x[1]), float(res1.x[2]), float(res1.x[3]))
            p_mse = float(res1.fun)

            delta_rmse = float(np.sqrt(c_mse) - np.sqrt(p_mse))
            bic_gain = float(len(y) * np.log(max(c_mse, 1e-12) / max(p_mse, 1e-12)) - 2.0 * np.log(len(y)))
            detected = delta_rmse >= 0.002 and bic_gain > 0.0
            final = p_est if detected else c_est
            scores.append(dict(
                seed=seed, case=label, truth_family=fam,
                estimate=asdict(final),
                tau_errors=(final.tau(levels) - true_tau).tolist(),
                tau_474_est=float(final.tau(4.74)),
                tau_474_true=float(true_tau[2]),
                rmse=float(np.sqrt(p_mse if detected else c_mse)),
                flow_effect_detected=bool(detected),
                false_positive_slope=bool(detected) if fam == "D0_const" else None,
            ))
    return scores
