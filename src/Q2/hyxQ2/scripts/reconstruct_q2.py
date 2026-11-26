"""Segment-local reconstructions, observation holdouts and intervention replays."""
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import BSpline, PchipInterpolator
from scipy.optimize import nnls, isotonic_regression, lsq_linear
from scipy.signal import savgol_filter
from scipy.ndimage import median_filter
from scipy.integrate import cumulative_trapezoid
from threadpoolctl import threadpool_limits

from data_io_q2 import oxygen_events, physical_clock, row_clock


@dataclass
class Flow:
    spline: BSpline
    primitive: BSpline
    offset: float = 0.

    def volume(self, t):
        origin = self.spline.t[self.spline.k]
        return self.offset + (self.primitive(t)-self.primitive(origin))

    def __call__(self, t):
        return self.spline(t)


@dataclass
class Fit:
    o2: Flow
    co2: Flow
    co: Flow


def plateau_samples(t, y):
    start = np.r_[0, 1+np.flatnonzero(np.diff(y) != 0)]
    end = np.r_[start[1:]-1, len(y)-1]
    return (t[start]+t[end])/2, y[start], t[start], t[end]


def burst_mask(y):
    """Flag a 1..3-update excursion beyond both flanks, with local noise scaling."""
    y = np.asarray(y)
    bad = np.zeros(len(y), bool)
    for width in (3, 2, 1):
        if len(y) < width+6:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(y, width+6)
        left, run, right = windows[:, :3], windows[:, 3:-3], windows[:, -3:]
        lmed, rmed = np.median(left, axis=1), np.median(right, axis=1)
        scatter = np.maximum(np.median(abs(left-lmed[:, None]), axis=1),
                             np.median(abs(right-rmed[:, None]), axis=1))
        threshold = np.maximum(1., 4*scatter)
        high, low = np.maximum(lmed, rmed), np.minimum(lmed, rmed)
        up = (run.min(axis=1)>high+threshold) & (run.min(axis=1)>np.maximum(left[:, -1], right[:, 0])+threshold/2)
        down = (run.max(axis=1)<low-threshold) & (run.max(axis=1)<np.minimum(left[:, -1], right[:, 0])-threshold/2)
        down |= (run.max(axis=1)==0.) & (left.min(axis=1)>1.) & (right.min(axis=1)>1.)
        for shift in range(width):
            bad[np.flatnonzero(up | down)+3+shift] = True
    return bad


def _solve(t0, t1, n_basis, x, values, weight, lam, *, intervals=None,
           extra=(), relax=(), offset=0., floor=None, mean_flow=None):
    interior = np.linspace(t0, t1, n_basis-2)[1:-1]
    knots = np.r_[[t0]*4, np.unique(np.r_[interior, extra]), [t1]*4]
    basis = BSpline(knots, np.eye(len(knots)-4), 3, extrapolate=False)
    if intervals is None:
        matrix = basis(x)
    else:
        primitive = basis.antiderivative()
        matrix = primitive(x)-primitive(intervals)
    d2 = np.diff(np.eye(len(knots)-4), n=2, axis=0)
    centers = np.mean([knots[i:i+len(d2)] for i in (2, 3, 4)], axis=0)
    penalty = np.full(len(d2), np.sqrt(lam))
    for a, b in relax:
        penalty[(centers >= a) & (centers <= b)] *= .015
    A = np.vstack([matrix*weight[:, None], d2*penalty[:, None]])
    b = np.r_[values*weight, np.zeros(len(d2))]
    if mean_flow is not None:
        area = basis.integrate(t0,t1)/(t1-t0)
        confidence = 30*np.sqrt(len(values))
        A = np.vstack([A, confidence*area])
        b = np.r_[b, confidence*mean_flow]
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


def oxygen_fit(s, refine=False, hold=None, axis=None, *, lam_o2=.2):
    t = s.t_phys if axis is None else axis
    u = s.clock.updates
    a, b = t[u[:-1]], t[u[1:]]
    dv = np.diff(s.cum_o2[u])
    keep = np.ones(len(dv), bool) if hold is None else ~hold
    a, b, dv = a[keep], b[keep], dv[keep]
    width = b-a
    n = max(4, min(140, len(b)//3+3))
    events = oxygen_events((a+b)/2, dv/width) if refine else {}
    extra = [k+d for k in events.values() for d in (-3., 0., 3.) if t[0]<k+d<t[-1]]
    return _solve(t[0], t[-1], n, b, dv, 1/np.sqrt(width), lam_o2,
                  intervals=a, extra=extra, relax=[(v-6, v+6) for v in events.values()],
                  offset=s.cum_o2[0])


def gas_fit(t, samples, refine=False, hold=None, *, lam_gas=.3):
    x, y, start, end = samples
    if hold is not None:
        x, y, start, end = (v[~hold] for v in samples)
    bad = burst_mask(y)
    good = ~bad
    extra, relax = [], []
    # Resolve a persistent, isolated level change only if both adjacent flanks
    # are actually observed: never infer a sharp change across a held-out gap.
    ax, ay = list(x[good]), list(y[good])
    if refine:
        for i in np.flatnonzero(abs(np.diff(y)) >= 1.5)+1:
            if i < 3 or i+3 > len(y) or bad[i-3:i+3].any():
                continue
            before, after = y[i-3:i], y[i:i+3]
            delta = y[i]-y[i-1]
            if (start[i]-end[i-1] > 1.5 or
                np.sign(delta)*(np.median(after)-np.median(before)) < .8*abs(delta) or
                np.ptp(before) > .65*abs(delta) or np.ptp(after) > .65*abs(delta)):
                continue
            a, b = end[i-1], start[i]
            extra.extend([a, (a+b)/2, b])
            # Extra observations are endpoints of the same observed plateaus.
            ax.extend([a, b])
            ay.extend([y[i-1], y[i]])
            relax.append((a-6, b+6))
    ax.extend([t[0], t[-1]])
    ay.extend([y[good][0], y[good][-1]])
    floor = None
    onset = np.flatnonzero(good & (y>.1))
    if len(onset) and onset[0]>0:
        last = onset[0]-1
        ceiling = min(.099, max(.001, y[:last+1].max()))
        until = end[last]
        extra.extend([until, start[last+1]])
        floor = until, ceiling
    n = max(4, min(240, len(x)//2+4))
    extra = [v for v in extra if t[0]<v<t[-1]]
    mean_flow = None
    if hold is None and t[-1]-t[0]<120:
        # Sparse tail: include the discrete cleaned integral as an observation.
        # No held-out level or corrupted plateau enters this moment.
        levels = np.interp(x,x[good],y[good])
        measured = levels[np.searchsorted(start,t,side="right")-1]
        mean_flow = np.trapezoid(measured,t)/(t[-1]-t[0])
    return _solve(t[0], t[-1], n, np.asarray(ax), np.asarray(ay), np.ones(len(ax)),
                  lam_gas, extra=extra, relax=relax, floor=floor, mean_flow=mean_flow)


def R1_main(s, oxygen_refine=False, gas_refine=True, axis=None, *, lam_o2=.2, lam_gas=.3):
    t = s.t_phys if axis is None else axis
    with threadpool_limits(limits=1, user_api="blas"):
        return Fit(oxygen_fit(s, oxygen_refine, axis=t, lam_o2=lam_o2),
                   *(gas_fit(t, plateau_samples(t, y), gas_refine, lam_gas=lam_gas) for y in (s.co2, s.co)))


def backward_proxy(t, volume, window=6., stale=3.):
    """Causal backward secant on the supplied online clock, reset per segment."""
    idx = np.arange(len(t))
    left = np.searchsorted(t, t-window, side="right")-1
    changed = np.r_[True, np.diff(volume)!=0]
    age = t-t[np.maximum.accumulate(np.where(changed, idx, 0))]
    valid = (left>=0) & (age<=stale)
    q = np.full(len(t), np.nan)
    q[valid] = np.maximum(0, (volume[valid]-volume[left[valid]])/(t[valid]-t[left[valid]]))
    return q, valid


def R2_baseline(s, grid=None):
    t = s.t_phys
    grid = np.linspace(t[0], t[-1], max(5, int(np.ceil(t[-1]*2))+1)) if grid is None else grid
    if not np.allclose(np.diff(grid), grid[1]-grid[0]):
        raise ValueError("SG derivative requires a uniform grid")
    vol = isotonic_regression(s.cum_o2).x
    u = np.r_[0, 1+np.flatnonzero(np.diff(vol)>0)]
    if len(u) == 1:
        oxygen = np.full(len(grid), vol[0])
    else:
        f = PchipInterpolator(t[u], vol[u])
        oxygen = f(np.minimum(grid, t[u[-1]]))
    width = min(13, len(grid) if len(grid)%2 else len(grid)-1)
    flow = savgol_filter(oxygen, width, min(2, width-1), deriv=1, delta=grid[1]-grid[0])
    out = dict(t=grid, V=oxygen, o2=np.maximum(0, flow))
    for name in ("co2", "co"):
        x, y, _, _ = plateau_samples(t, getattr(s, name))
        med = median_filter(y, size=7, mode="nearest")
        mad = median_filter(abs(y-med), size=7, mode="nearest")
        clean = np.where(abs(y-med)>np.maximum(1., 4.45*mad), med, y)
        gas = (PchipInterpolator(x, clean)(np.clip(grid, x[0], x[-1]))
               if len(x)>1 else np.full(len(grid), clean[0]))
        out[name] = gas
        out["Q_"+name] = cumulative_trapezoid(gas, grid, initial=0.)
    q, valid = backward_proxy(s.t_nominal, s.cum_o2)
    out.update(q_backward=q, valid=valid, coverage=float(valid.mean()))
    return out


def _step_metrics(f, t, y, i):
    a, b = t[i-1:i+1]
    lo, hi = y[i-1:i+1]
    g = np.linspace(a-8, b+8, 1601)
    rel = (f(g)-lo)/(hi-lo)
    crossing = []
    for level in (.1, .5, .9):
        hit = np.flatnonzero((rel[:-1]<level)&(rel[1:]>=level))
        crossing.append(float(g[hit[np.argmin(abs(g[hit]-(a+b)/2))]+1]) if len(hit) else np.nan)
    return dict(precursor=float(f(a)-lo), midpoint_s=crossing[1],
                rise_10_90_s=crossing[2]-crossing[0], delta=float(f(b)-f(a)))


def reconstruction_checks(segments):
    """Outer heat never participates in refinement selection. Hold whole PLC intervals
    or whole gas plateaus. Oxygen interval times are re-estimated from training
    increments and row spacing; the dense clock supplies the scoring reference.
    """
    main = [s for s in segments if s.segment_id == 0]
    reports, decisions = {}, {}
    with threadpool_limits(limits=1, user_api="blas"):
        for s in main:
            t = s.t_phys
            report = reports[s.att] = {}
            u = s.clock.updates
            a, b = t[u[:-1]], t[u[1:]]
            # Several contiguous 12 s blocks at different process stages.
            hold = ((a//60)%2 == 1) & ((a%60)<12)
            # Clock calibration for this benchmark sees surviving increments
            # and row spacing only. Held interval volumes are scoring labels.
            dv = np.diff(s.cum_o2[u])
            surviving = physical_clock(np.r_[0., np.cumsum(dv[~hold])])
            row_spans = np.diff(u)
            elapsed = np.empty(len(dv))
            elapsed[~hold] = surviving.dt
            midrow = (u[:-1]+u[1:])/2
            seconds_per_row = np.interp(midrow[hold],midrow[~hold],
                                         surviving.dt/row_spans[~hold])
            elapsed[hold] = row_spans[hold]*seconds_per_row
            blind_axis = row_clock(len(t),u,elapsed)
            start, end = blind_axis[u[:-1]][hold], blind_axis[u[1:]][hold]
            oxygen = []
            for refine in (False, True):
                f = oxygen_fit(s, refine, hold, axis=blind_axis)
                error = (f.volume(end)-f.volume(start))/(end-start) - dv[hold]/(b-a)[hold]
                oxygen.append(float(np.sqrt(np.mean(error**2))))
            report["oxygen_holdout"] = oxygen
            for name in ("co2", "co"):
                raw = getattr(s, name)
                samples = plateau_samples(t, raw)
                x, y = samples[:2]
                hold = np.arange(len(y))%7 == 4
                rmse = []
                for refine in (False, True):
                    f = gas_fit(t, samples, refine, hold)
                    rmse.append(float(np.sqrt(np.mean((f(x[hold])-y[hold])**2))))
                report[name] = dict(holdout=rmse)
        for s in main:
            train = [r for att, r in reports.items() if att != s.att]
            oxygen = np.mean([r["oxygen_holdout"] for r in train], axis=0)
            gas = np.mean([r[n]["holdout"] for r in train for n in ("co2", "co")], axis=0)
            # Clean, independently specified sub-second step benchmark.
            ts = np.arange(160)*.5
            ys = np.where(ts<40, 5., 8.)+.01*np.floor(ts/2)
            synth = plateau_samples(ts, ys)
            delta = [_step_metrics(gas_fit(ts, synth, opt), ts, ys, 80)["delta"] for opt in (False, True)]
            # Opt-1 fixes reconstruction before any delay fold is constructed.
            # Retain the cross-heat ablation scores for comparison.
            decisions[s.att] = (False, True)
            report = reports[s.att]
            report["refinement"] = decisions[s.att]
            report["training_rmse"] = dict(oxygen=oxygen.tolist(), gas=gas.tolist(), clean_step_delta=delta)
            fits = R1_main(s, *decisions[s.att])
            proxy = R2_baseline(s)
            times = list(oxygen_events(s.t_phys, fits.o2(s.t_phys)).values())
            trans = np.any(abs(s.t_phys[:, None]-times)<8, axis=1)
            use = trans & proxy["valid"]
            report["proxy"] = dict(coverage=proxy["coverage"], transition_bias=float(
                np.mean(proxy["q_backward"][use]-fits.o2(s.t_phys[use]))))
            for name in ("co2", "co"):
                raw = getattr(s, name)
                t = s.t_phys
                samples = plateau_samples(t, raw)
                x, y = samples[:2]
                f = getattr(fits, name)
                out = report[name]
                # Stratified active-process positions, both gases and both burst polarities.
                eligible = np.flatnonzero((y>3.) & (np.arange(len(y))>5) &
                                          (np.arange(len(y))<len(y)-7))
                sites = eligible[np.linspace(0, len(eligible)-1, 5).astype(int)]
                out["bursts"] = []
                for size in (1, 2, 3):
                    for kind in ("spike", "dropout"):
                        injured = y.copy()
                        indices = (sites[:, None]+np.arange(size)).ravel()
                        injured[indices] = injured[indices]+12 if kind=="spike" else 0.
                        # Replay original rows, including merged dropout plateaus.
                        row_plateau = np.searchsorted(samples[2], t, side="right")-1
                        replay = plateau_samples(t, injured[row_plateau])
                        damaged = gas_fit(t, replay, decisions[s.att][1])
                        detected = burst_mask(replay[1])[np.searchsorted(replay[2], x[indices], side="right")-1]
                        out["bursts"].append(dict(length=size, kind=kind, sites=sites.tolist(),
                            detected=int(detected.sum()), count=len(indices),
                            replay_rmse=float(np.sqrt(np.mean((damaged(x[indices])-f(x[indices]))**2)))))
                discrete = np.trapezoid(raw, t)
                out["relative_raw_integral_difference"] = float(abs(f.volume(t[-1])-discrete)/discrete)
                dense = np.linspace(0, t[-1], 2*len(t))
                out["relative_quadrature_difference"] = float(abs(np.trapezoid(f(dense), dense)-f.volume(t[-1]))/f.volume(t[-1]))
                onset_floor = np.flatnonzero(raw>.01)
                if len(onset_floor):
                    near_floor = (t<t[onset_floor[0]]) & (raw<=.01)
                    out["initial_floor_rows"] = int(near_floor.sum())
                    out["initial_floor_peak"] = float(np.max(f(t[near_floor]), initial=0.))
                if name=="co":
                    onset = np.flatnonzero(raw>.1)[0]
                    pre = t < t[onset]
                    out["onset_s"] = float(t[onset])
                    out["pre_onset_peak"] = float(np.max(f(t[pre]), initial=0.))
                    out["early_crossings"] = int(np.count_nonzero(np.diff(np.r_[False, f(t[pre])>.1].astype(int))>0))
                    floor = (raw<=.01) & pre
                    out["near_floor_max"] = float(np.max(f(t[floor]), initial=0.))
                if s.att == 1 and name == "co2":
                    out["step_1402"] = {label: _step_metrics(gas_fit(t, samples, opt), t, raw, 1402)
                                         for opt, label in ((False, "uniform"), (True, "refined"))}
    return reports, decisions

