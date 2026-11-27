"""Nonnegative segment-local splines, R2 baseline and reconstruction diagnostics."""
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import BSpline, PchipInterpolator
from scipy.ndimage import median_filter
from scipy.optimize import isotonic_regression, lsq_linear, nnls
from scipy.signal import savgol_filter


@dataclass
class Flow:
    spline: BSpline
    primitive: BSpline
    offset: float = 0.

    def volume(self, t):
        origin = self.spline.t[self.spline.k]
        return self.offset + (self.primitive(t) - self.primitive(origin))

    def __call__(self, t):
        return self.spline(t)


@dataclass
class SegmentFit:
    o2: Flow
    co2: Flow
    co: Flow


def plateau_samples(t, y):
    start = np.r_[0, 1 + np.flatnonzero(np.diff(y) != 0)]
    end = np.r_[start[1:] - 1, len(y) - 1]
    return (t[start] + t[end]) / 2, y[start], t[start], t[end]


def burst_mask(y):
    """Flag a 1..3-update excursion beyond both flanks, with local noise scaling."""
    y = np.asarray(y, dtype=float)
    bad = np.zeros(len(y), bool)
    for width in (3, 2, 1):
        if len(y) < width + 6:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(y, width + 6)
        left, run, right = windows[:, :3], windows[:, 3:-3], windows[:, -3:]
        lmed, rmed = np.median(left, axis=1), np.median(right, axis=1)
        scatter = np.maximum(np.median(abs(left - lmed[:, None]), axis=1),
                             np.median(abs(right - rmed[:, None]), axis=1))
        threshold = np.maximum(1., 4 * scatter)
        high, low = np.maximum(lmed, rmed), np.minimum(lmed, rmed)
        up = ((run.min(axis=1) > high + threshold) &
              (run.min(axis=1) > np.maximum(left[:, -1], right[:, 0]) + threshold / 2))
        down = ((run.max(axis=1) < low - threshold) &
                (run.max(axis=1) < np.minimum(left[:, -1], right[:, 0]) - threshold / 2))
        down |= (run.max(axis=1) == 0.) & (left.min(axis=1) > 1.) & (right.min(axis=1) > 1.)
        for shift in range(width):
            bad[np.flatnonzero(up | down) + 3 + shift] = True
    return bad


def _solve(t0, t1, n_basis, x, values, weight, lam, *, intervals=None,
           extra=(), relax=(), offset=0., floor=None, mean_flow=None):
    interior = np.linspace(t0, t1, n_basis - 2)[1:-1]
    knots = np.r_[[t0] * 4, np.unique(np.r_[interior, extra]), [t1] * 4]
    basis = BSpline(knots, np.eye(len(knots) - 4), 3, extrapolate=False)
    if intervals is None:
        matrix = basis(x)
    else:
        primitive = basis.antiderivative()
        matrix = primitive(x) - primitive(intervals)
    d2 = np.diff(np.eye(len(knots) - 4), n=2, axis=0)
    centers = np.mean([knots[i:i + len(d2)] for i in (2, 3, 4)], axis=0)
    penalty = np.full(len(d2), np.sqrt(lam))
    for a, b in relax:
        penalty[(centers >= a) & (centers <= b)] *= .015
    A = np.vstack([matrix * weight[:, None], d2 * penalty[:, None]])
    b = np.r_[values * weight, np.zeros(len(d2))]
    if mean_flow is not None:
        area = basis.integrate(t0, t1) / (t1 - t0)
        confidence = 30 * np.sqrt(len(values))
        A = np.vstack([A, confidence * area])
        b = np.r_[b, confidence * mean_flow]
    coef, _ = nnls(A, b)
    if floor is not None:
        until, ceiling = floor
        upper = np.where(knots[:-4] < until, ceiling, np.inf)
        if np.any(coef > upper):
            bounded = lsq_linear(A, b, bounds=(0., upper), method="bvls")
            if not bounded.success:
                raise ArithmeticError(bounded.message)
            coef = bounded.x.clip(0., upper)
    spline = BSpline(knots, coef, 3, extrapolate=False)
    return Flow(spline, spline.antiderivative(), offset)


def fit_oxygen_intervals(t, volume, u, hold=None, lam_o2=.2):
    """Fit interval volumes on the supplied clock; updates are observed counter changes."""
    a, b = t[u[:-1]], t[u[1:]]
    dv = np.diff(volume[u])
    keep = np.ones(len(dv), bool) if hold is None else ~np.asarray(hold, bool)
    a, b, dv = a[keep], b[keep], dv[keep]
    width = b - a
    n = max(4, min(140, len(b) // 3 + 3))
    return _solve(t[0], t[-1], n, b, dv, 1 / np.sqrt(width), lam_o2,
                  intervals=a, offset=volume[0])


def gas_fit(t, samples, refine=True, hold=None, *, lam_gas=.3):
    x, y, start, end = samples
    bad = burst_mask(y)
    good = ~bad if hold is None else (~bad & ~np.asarray(hold, bool))
    extra, relax = [], []
    ax, ay = list(x[good]), list(y[good])
    if refine:
        for i in np.flatnonzero(abs(np.diff(y)) >= 1.5) + 1:
            if i < 3 or i + 3 > len(y) or bad[i - 3:i + 3].any():
                continue
            if hold is not None and hold[i - 3:i + 3].any():
                continue
            before, after = y[i - 3:i], y[i:i + 3]
            delta = y[i] - y[i - 1]
            if (start[i] - end[i - 1] > 1.5 or
                np.sign(delta) * (np.median(after) - np.median(before)) < .8 * abs(delta) or
                np.ptp(before) > .65 * abs(delta) or np.ptp(after) > .65 * abs(delta)):
                continue
            a, b = end[i - 1], start[i]
            extra.extend([a, (a + b) / 2, b])
            ax.extend([a, b])
            ay.extend([y[i - 1], y[i]])
            relax.append((a - 6, b + 6))
    ax.extend([t[0], t[-1]])
    ay.extend([y[good][0], y[good][-1]])
    floor = None
    onset = np.flatnonzero(good & (y > .1))
    if len(onset) and onset[0] > 0:
        last = onset[0] - 1
        ceiling = min(.099, max(.001, y[:last + 1].max()))
        until = end[last]
        extra.extend([until, start[last + 1]])
        floor = until, ceiling
    n = max(4, min(240, len(x) // 2 + 4))
    extra = [v for v in extra if t[0] < v < t[-1]]
    mean_flow = None
    if t[-1] - t[0] < 120:
        levels = np.interp(x, x[good], y[good])
        measured = levels[np.searchsorted(start, t, side="right") - 1]
        mean_flow = np.trapezoid(measured, t) / (t[-1] - t[0])
    return _solve(t[0], t[-1], n, np.asarray(ax), np.asarray(ay), np.ones(len(ax)),
                  lam_gas, extra=extra, relax=relax, floor=floor, mean_flow=mean_flow)


def _constant_flow(t0, t1, value, offset=0.):
    knots = np.r_[[t0] * 4, [t1] * 4]
    spline = BSpline(knots, np.full(4, float(value)), 3, extrapolate=False)
    return Flow(spline, spline.antiderivative(), offset)


def fit_segment_r1(s, *, refine_gas=True):
    """Fit R1 nonnegative spline flows for O2, CO2 and CO on a GridSegment."""
    t = s.t
    if np.any(np.diff(s.cum_o2) < 0):
        raise ValueError(f"Counter reset inside attachment {s.att}, segment {s.segment_id}")
    updates = np.r_[0, 1 + np.flatnonzero(np.diff(s.cum_o2) > 0)]
    if updates.size > 1:
        o2 = fit_oxygen_intervals(t, s.cum_o2, updates)
    else:
        o2 = _constant_flow(t[0], t[-1], 0.0, offset=float(s.cum_o2[0]))
    co2 = (_constant_flow(t[0], t[-1], s.co2[0]) if np.all(s.co2 == s.co2[0])
           else gas_fit(t, plateau_samples(t, s.co2), refine=refine_gas))
    co = (_constant_flow(t[0], t[-1], s.co[0]) if np.all(s.co == s.co[0])
          else gas_fit(t, plateau_samples(t, s.co), refine=refine_gas))
    return SegmentFit(o2=o2, co2=co2, co=co)


def _hampel(y, half=3, k=3.5):
    med = median_filter(y, size=2 * half + 1, mode="nearest")
    mad = 1.4826 * median_filter(np.abs(y - med), size=2 * half + 1, mode="nearest")
    return np.where(np.abs(y - med) > np.maximum(0.8, k * mad), med, y)


def fit_segment_r2_baseline(s, grid=None):
    """Runnable baseline R2: PAVA+PCHIP/SG for oxygen; Hampel+PCHIP for gases."""
    t = s.t
    if grid is None:
        grid = np.arange(0., t[-1] + 1e-9, 0.5)
    updates = np.r_[0, 1 + np.flatnonzero(np.diff(s.cum_o2) > 0)]
    if updates.size > 2:
        tu = t[updates]
        vu = isotonic_regression(s.cum_o2[updates]).x
        V = PchipInterpolator(tu, vu, extrapolate=True)(grid)
        V = np.maximum.accumulate(V)
        win = min(11, len(grid) if len(grid) % 2 == 1 else len(grid) - 1)
        if win >= 5:
            q_o2 = np.maximum(0., savgol_filter(V, win, 2, deriv=1, delta=0.5))
        else:
            q_o2 = np.maximum(0., np.gradient(V, grid))
    else:
        V = np.full_like(grid, s.cum_o2[0])
        q_o2 = np.zeros_like(grid)
    out = dict(t=grid, V=V, o2=q_o2)
    for name, raw in (("co2", s.co2), ("co", s.co)):
        xm, ym, _, _ = plateau_samples(t, raw)
        if len(xm) >= 3:
            yc = _hampel(ym)
            xs = np.r_[t[0], xm, t[-1]]
            ys = np.r_[yc[0], yc, yc[-1]]
            xs, idx = np.unique(xs, return_index=True)
            ys = ys[idx]
            rate = np.maximum(0., PchipInterpolator(xs, ys, extrapolate=True)(grid))
        else:
            rate = np.full_like(grid, float(raw[0]))
        out[name] = rate
        out["Q_" + name] = cumulative_trapezoid(rate, grid, initial=0.)
    return out


def _rmse(err):
    return float(np.sqrt(np.mean(np.square(err)))) if len(err) else np.nan


def _relative(a, b):
    return float(abs(a - b) / abs(b)) if b else np.nan


def evaluate_reconstruction(segments, fits):
    """Compute paired R1 vs R2 holdouts, calculus closure, step fidelity and burst replay."""
    rows = []
    burst_cases = []
    step_detail = {}
    for s in segments:
        t = s.t
        f = fits[s.att, s.segment_id]
        base = fit_segment_r2_baseline(s)
        u = np.r_[0, 1 + np.flatnonzero(np.diff(s.cum_o2) > 0)]
        dv = np.diff(s.cum_o2[u])
        dt_u = np.diff(t[u])
        a_u, b_u = t[u[:-1]], t[u[1:]]
        if s.segment_id == 0:
            hold_o2 = ((a_u // 60) % 2 == 1) & ((a_u % 60) < 12)
        else:
            hold_o2 = np.abs(0.5 * (a_u + b_u) - 0.5 * t[-1]) <= 6.0
        o2_r1 = o2_r2 = np.nan
        if hold_o2.any() and (~hold_o2).sum() >= 4:
            f_hold = fit_oxygen_intervals(t, s.cum_o2, u, hold=hold_o2)
            target = dv[hold_o2] / dt_u[hold_o2]
            o2_r1 = _rmse((f_hold.volume(b_u[hold_o2]) - f_hold.volume(a_u[hold_o2])) / dt_u[hold_o2] - target)
            # Paired R2 without held-out increments
            mids = 0.5 * (a_u + b_u)
            inc = dv.copy()
            inc[hold_o2] = dt_u[hold_o2] * np.interp(mids[hold_o2], mids[~hold_o2], dv[~hold_o2] / dt_u[~hold_o2])
            keep_knots = np.r_[True, ~hold_o2] | np.r_[~hold_o2, True]
            v_train = s.cum_o2[0] + np.r_[0., np.cumsum(inc)]
            t_train = t[u[keep_knots]]
            r2_sub = fit_segment_r2_baseline(replace(s, t=t_train, cum_o2=v_train[keep_knots],
                                                     co2=np.zeros_like(t_train), co=np.zeros_like(t_train)))
            v_r2 = cumulative_trapezoid(r2_sub["o2"], r2_sub["t"], initial=0.)
            pred_r2 = (np.interp(b_u[hold_o2], r2_sub["t"], v_r2) -
                       np.interp(a_u[hold_o2], r2_sub["t"], v_r2)) / dt_u[hold_o2]
            o2_r2 = _rmse(pred_r2 - target)

        row = dict(
            att=s.att, heat_no=s.heat_no, group=s.group, segment_id=s.segment_id,
            time_source=s.time_source, n_raw=len(t), duration_s=float(t[-1]),
            o2_holdout_n=int(hold_o2.sum()), o2_holdout_rmse_R1=o2_r1, o2_holdout_rmse_R2=o2_r2,
        )

        # Gas paired every-7th plateau holdouts
        for gas in ("co2", "co"):
            raw = getattr(s, gas)
            samples = plateau_samples(t, raw)
            x, y, starts, ends = samples
            hold_g = np.arange(len(y)) % 7 == 4
            if hold_g.any() and (~hold_g).sum() >= 6:
                g_r1 = _rmse(gas_fit(t, samples, refine=True, hold=hold_g)(x[hold_g]) - y[hold_g])
                t_tr = np.column_stack([starts[~hold_g], ends[~hold_g]]).ravel()
                t_tr, idx = np.unique(t_tr, return_index=True)
                y_tr = np.repeat(y[~hold_g], 2)[idx]
                b_tr = fit_segment_r2_baseline(replace(s, t=t_tr, cum_o2=np.zeros_like(t_tr),
                                                       co2=y_tr, co=y_tr))
                g_r2 = _rmse(np.interp(x[hold_g], b_tr["t"], b_tr[gas]) - y[hold_g])
            else:
                g_r1 = g_r2 = np.nan
            row[f"{gas}_holdout_n"] = int(hold_g.sum())
            row[f"{gas}_holdout_rmse_R1"] = g_r1
            row[f"{gas}_holdout_rmse_R2"] = g_r2

        # Calculus closure & discrete integral consistency
        dense = np.linspace(t[0], t[-1], max(4, 2 * len(t)))
        for name, flow, raw in (("o2", f.o2, s.cum_o2), ("co2", f.co2, s.co2), ("co", f.co, s.co)):
            change = float(flow.volume(t[-1]) - flow.volume(t[0]))
            quad = float(np.trapezoid(flow(dense), dense))
            row[f"{name}_quadrature_relative"] = _relative(quad, change)
            if name == "o2":
                err_v = flow.volume(t) - raw
                row["o2_reintegration_rmse_m3"] = _rmse(err_v)
                row["o2_reintegration_max_abs_m3"] = float(np.max(np.abs(err_v)))
                row["o2_reintegration_R2_rmse_m3"] = _rmse(np.interp(t, base["t"], base["V"]) - raw)
            else:
                disc = float(np.trapezoid(raw, t))
                row[f"{name}_R1_integral_m3"] = change
                row[f"{name}_discrete_integral_m3"] = disc
                row[f"{name}_R1_discrete_integral_relative_diff"] = _relative(change, disc)
                row[f"{name}_R2_discrete_integral_relative_diff"] = _relative(float(base["Q_" + name][-1]), disc)

        # CO pre-onset leakage
        onset = np.flatnonzero(s.co > 0.1)
        if len(onset) and onset[0] > 0:
            pre = t < t[onset[0]]
            vals = f.co(t[pre])
            row["co_onset_s"] = float(t[onset[0]])
            row["co_pre_onset_peak"] = float(np.max(vals))
            row["co_early_crossings"] = int(np.count_nonzero(vals > 0.1))
        else:
            row["co_onset_s"] = 0.0 if len(onset) else np.nan
            row["co_pre_onset_peak"] = np.nan
            row["co_early_crossings"] = 0

        # Att 1 sharp CO2 step fidelity (rows 1401 | 1402)
        if s.att == 1 and s.segment_id == 0 and len(s.co2) > 1402:
            samples = plateau_samples(t, s.co2)
            unrefined = gas_fit(t, samples, refine=False)
            raw_delta = float(s.co2[1402] - s.co2[1401])
            ref_delta = float(f.co2(t[1402]) - f.co2(t[1401]))
            unref_delta = float(unrefined(t[1402]) - unrefined(t[1401]))
            row["co2_step_1401_1402_raw_delta"] = raw_delta
            row["co2_step_1401_1402_R1_delta"] = ref_delta
            row["co2_step_1401_1402_unrefined_delta"] = unref_delta
            step_detail = dict(att=1, raw_delta=raw_delta, refined_delta=ref_delta,
                               unrefined_delta=unref_delta)

        # Injected 1/2/3-update burst detection & R1 vs R2 replay on seg 0
        if s.segment_id == 0:
            for gas in ("co2", "co"):
                raw = getattr(s, gas)
                x, y, starts, _ = plateau_samples(t, raw)
                plateau_idx = np.searchsorted(starts, t, side="right") - 1
                clean_r1 = getattr(f, gas)
                for width in (1, 2, 3):
                    # Deterministic interior injection sites separated by >= 18 updates
                    lo_s, hi_s = 40, len(y) - 20 - width
                    sites = np.linspace(lo_s, hi_s, 5, dtype=int)
                    for kind in ("spike", "dropout"):
                        injured = y.copy()
                        idx_all = (sites[:, None] + np.arange(width)).ravel()
                        if kind == "spike":
                            injured[idx_all] = injured[idx_all] + 12.0
                        else:
                            injured[idx_all] = 0.0
                        det = int(burst_mask(injured)[idx_all].sum())
                        inj_raw = injured[plateau_idx]
                        r1_dmg = gas_fit(t, plateau_samples(t, inj_raw), refine=True)
                        r2_dmg = fit_segment_r2_baseline(replace(s, **{gas: inj_raw}), base["t"])
                        e1 = r1_dmg(x[idx_all]) - clean_r1(x[idx_all])
                        e2 = np.interp(x[idx_all], base["t"], r2_dmg[gas] - base[gas])
                        burst_cases.append(dict(
                            att=s.att, channel=gas, kind=kind, length=width,
                            sites=sites.tolist(), count=len(idx_all), detected=det,
                            replay_rmse_R1=_rmse(e1), replay_rmse_R2=_rmse(e2),
                        ))
        rows.append(row)

    burst_summary = {}
    bdf = pd.DataFrame(burst_cases)
    if len(bdf):
        for (ch, kind, width), grp in bdf.groupby(["channel", "kind", "length"]):
            w = grp["count"].to_numpy(dtype=float)
            burst_summary[f"{ch}_{kind}_{width}"] = dict(
                n=int(w.sum()),
                detected=int(grp["detected"].sum()),
                detection_rate=float(grp["detected"].sum() / w.sum()),
                replay_rmse_R1=float(np.sqrt(np.average(grp["replay_rmse_R1"] ** 2, weights=w))),
                replay_rmse_R2=float(np.sqrt(np.average(grp["replay_rmse_R2"] ** 2, weights=w))),
            )
    return pd.DataFrame(rows), dict(burst_summary=burst_summary, burst_cases=burst_cases, step_1401_1402=step_detail)
