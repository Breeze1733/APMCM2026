"""Transport maps, comparative identification and whole-heat uncertainty.

Calibration target is detector q_CO2 + 0.5 q_CO. Every candidate uses the
same stage basis, frozen detector samples and equal heat weight. Delay-law
parameters and response gains are estimated separately.
"""
from dataclasses import dataclass, asdict
import pandas as pd
from scipy.stats import linregress, spearmanr, wilcoxon, ttest_1samp
from itertools import product
from functools import lru_cache
import numpy as np
from scipy.signal import lfilter
from scipy.optimize import linprog, minimize
from scipy.sparse import eye, hstack, vstack, csr_matrix
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits

from data_io_q2 import CACHE, ROOT, oxygen_events
from reconstruct_q2 import R1_main, oxygen_fit


@dataclass(frozen=True)
class Plug:
    tau0: float
    V_eff: float
    q0: float
    T_lag: float

    def tau(self, q):
        q = np.asarray(q, float)
        if self.V_eff == 0:
            return np.full_like(q, self.tau0)
        return self.tau0 + np.divide(self.V_eff, q+self.q0, out=np.full_like(q, np.inf),
                                     where=q+self.q0>0)


def flow_label(q):
    return np.where(np.asarray(q)<4., "model_dependent_extrapolation", "main_blow")


class Transport:
    """Exact spline primitive with monotone inverse refined by safeguarded Newton."""
    def __init__(self, flow):
        self.flow = flow
        start, end = flow.spline.t[[3, -4]]
        self.axis = np.linspace(start, end, int(np.ceil((end-start)*4))+1)
        self.vol = flow.volume(self.axis)

    def cumulative(self, t, q0):
        return self.flow.volume(t)+q0*(t-self.axis[0])

    def inverse(self, target, q0):
        F = self.vol+q0*(self.axis-self.axis[0])
        idx = np.searchsorted(F, target).clip(1, len(F)-1)
        lo, hi = self.axis[idx-1], self.axis[idx]
        x = np.interp(target, F, self.axis, left=np.nan, right=np.nan)
        for _ in range(3):
            error = self.cumulative(x, q0)-target
            x = np.clip(x-error/np.maximum(self.flow(x)+q0, 1e-12), lo, hi)
        return x

    def backward(self, t, p):
        shifted = np.asarray(t)-p.tau0
        if p.V_eff == 0:
            return np.where((shifted>=self.axis[0]) & (shifted<=self.axis[-1]), shifted, np.nan)
        return self.inverse(self.cumulative(shifted, p.q0)-p.V_eff, p.q0)

    def forward(self, s, p):
        s = np.asarray(s)
        if p.V_eff:
            dest = p.tau0+self.inverse(self.cumulative(s, p.q0)+p.V_eff, p.q0)
        else:
            dest = s+p.tau0
        return np.where((s>=self.axis[0]) & (dest<=self.axis[-1]), dest, np.nan)

    def table(self, t, p):
        src = self.backward(t, p)
        flow = self.flow(src)
        return dict(t_src=src, q_o2_src=flow, t_det_forward=self.forward(t, p), valid=np.isfinite(src),
                    tau_ss=np.where(np.isfinite(src), p.tau(flow), np.nan), realized_lag=t-src,
                    effective_half_response_lag=t-src+p.T_lag*np.log(2),
                    flow_support=np.where(np.isfinite(src), flow_label(flow), "insufficient_history"))


def D1_plug(flow, t, params):
    return Transport(flow).table(t, params)


def D0_const(q, tau):
    return np.full_like(np.asarray(q, float), tau)


def D2_lin(q, anchor, slope):
    return np.clip(anchor-slope*(np.asarray(q)-4.74), 2., MAX_MAIN_LAG)


def C2_exp(q, asymptote, amplitude, k):
    return asymptote+amplitude*np.exp(-k*np.asarray(q))


Q_KNOTS = np.array([2.35, 4., 4.35, 4.74, 5.])
MAX_MAIN_LAG = 65.
MAX_VOLUME = 220
GAIN_CENTERS = np.linspace(350., 3350., 10)
GAIN_WIDTH = 420.
_D2 = np.diff(np.eye(len(GAIN_CENTERS)), n=2, axis=0)
GAIN_PENALTY = .0003 * (_D2.T @ _D2) + 1e-7*np.eye(len(GAIN_CENTERS))


def quantile_pwl(q, lags, weights=None, penalty=.05):
    """Joint pinball LP with second-difference L1 penalty and ordered knot values."""
    q, lags = np.asarray(q), np.asarray(lags)
    if len(q)==0:
        raise ValueError("Quantile-PWL requires observed training events")
    weights = np.ones(len(q))/len(q) if weights is None else np.asarray(weights)/sum(weights)
    n, k = len(q), len(Q_KNOTS)
    design = np.stack([np.interp(q, Q_KNOTS, col) for col in np.eye(k)], axis=1)
    from scipy.sparse import block_diag
    A = block_diag([design]*3, format="csr")
    D = block_diag([np.diff(np.eye(k), n=2, axis=0)]*3, format="csr")
    m = D.shape[0]
    eq = hstack([A, eye(3*n), -eye(3*n), csr_matrix((3*n, m))])
    mono = block_diag([np.diff(np.eye(k), axis=0)]*3).toarray()
    cross = np.kron(-np.diff(np.eye(3), axis=0), np.eye(k))
    order = np.vstack([mono, cross])
    ub = vstack([hstack([order, csr_matrix((len(order), 6*n+m))]),
                 hstack([D, csr_matrix((m, 6*n)), -eye(m)]),
                 hstack([-D, csr_matrix((m, 6*n)), -eye(m)])])
    levels = np.array([.1, .5, .9])
    cost = np.r_[np.zeros(3*k), np.kron(levels, weights),
                 np.kron(1-levels, weights), np.full(m, penalty)]
    fit = linprog(cost, A_eq=eq, b_eq=np.tile(lags, 3), A_ub=ub,
                  b_ub=np.zeros(ub.shape[0]), bounds=[(2, MAX_MAIN_LAG)]*(3*k)+[(0,None)]*(6*n+m),
                  method="highs")
    if not fit.success:
        raise ArithmeticError(fit.message)
    return fit.x[:3*k].reshape(3, k)


@dataclass
class Series:
    att: int
    t: np.ndarray
    q: np.ndarray
    v: np.ndarray
    y: np.ndarray
    valid: np.ndarray
    events: dict
    transport: Transport


def series(s, f, step=2., axis=None):
    axis = s.t_phys if axis is None else axis
    t = np.arange(0, axis[-1]+1e-10, step)
    q, v = f.o2(t), f.o2.volume(t)
    return Series(s.att, t, q, v, f.co2(t)+.5*f.co(t), s.observed(t, axis),
                  oxygen_events(t, q), Transport(f.o2))


def _support_families():
    """Original transport envelope. Freeze detector rows independently of the search."""
    plug = [Plug(a,v,b,T) for a,v,b,T in product((2,8,16,24), (44,88,132,176,MAX_VOLUME),
                                                  (0.,1.5,3.), (4,12,20))]
    plug += [Plug(a,v,b,T) for a,v,b,T in product((5,12,20), (22,66,110,154,198), (.5,2.), (8,16))]
    plug = [p for p in plug if p.tau(4.35)<=MAX_MAIN_LAG]
    exponential = [p for p in product((2,12,24),(24,72,140),(.2,.45,.8),(4,12,20))
                   if C2_exp(4.35,*p[:-1])<=MAX_MAIN_LAG]
    return {"D1_plug": plug, "C2_exp": exponential}


ANCHOR_FLOW = 4.74
FAMILIES = ("D0_const", "D1_plug", "D2_lin", "C2_exp")
# Conservative interval bound on the original FIFO support envelope over q.
# On each interval the decreasing envelope is smallest at its right endpoint.
_RAMP_FLOW = np.linspace(0., ANCHOR_FLOW, 129)
_RAMP_LIMIT = np.maximum(MAX_MAIN_LAG, np.max([
    C2_exp(_RAMP_FLOW[1:], *p[:-1]) for p in _support_families()["C2_exp"]], axis=0))


def _physical(family, coordinates):
    """Coordinates: steady lag at 4.74, mixing time, slope fraction, shape."""
    anchor, mixing, *shape = coordinates
    if family == "D0_const":
        return anchor, mixing
    fraction = shape[0]
    if family == "D2_lin":
        return anchor, 16 * fraction, mixing
    if family == "D1_plug":
        q0 = shape[1] if fraction else 0.
        volume = fraction * min(MAX_VOLUME, (anchor - 2) * (ANCHOR_FLOW + q0))
        return Plug(anchor - volume / (ANCHOR_FLOW + q0), volume, q0, mixing)
    k = shape[1]
    at_anchor = np.exp(-k * ANCHOR_FLOW)
    ramp_cap = np.min((_RAMP_LIMIT - anchor) / (np.exp(-k * _RAMP_FLOW[:-1]) - at_anchor))
    amplitude = fraction * min(140., (anchor - 2) / at_anchor,
                               ramp_cap)
    return anchor - amplitude * np.exp(-k * ANCHOR_FLOW), amplitude, k, mixing


def _admissible(family, p):
    if family == "D1_plug":
        return p.tau(4.35) <= MAX_MAIN_LAG
    if family == "C2_exp":
        return C2_exp(4.35, *p[:-1]) <= MAX_MAIN_LAG
    return True


def _grid(family, ceiling=20):
    shapes = {"D0_const": [()], "D1_plug": list(product((.5, 1.), (0., 1.5, 3.))),
              "D2_lin": [(.5,), (1.,)], "C2_exp": list(product((.5, 1.), (.2, .5, .8)))}
    null = {"D1_plug": (0., 0.), "D2_lin": (0.,), "C2_exp": (0., .2)}
    variants = shapes[family] + ([null[family]] if family in null else [])
    times = (4., 12., 20.) if ceiling == 20 else (4., 12., 20., 26., 32.)
    return [(a, t, *s) for a, t, s in product((*range(6, 65, 4), 65), times, variants)
            if _admissible(family, _physical(family, (a, t, *s)))]


def _source(d, family, p):
    if family == "D1_plug":
        return d.transport.backward(d.t, p), p.T_lag
    if family == "stage_progress_only":
        return d.t, 0
    if family == "D0_const":
        return d.t-p[0], p[-1]
    if family == "D2_lin":
        tau = D2_lin(d.q, *p[:-1])
    elif family == "C2_exp":
        tau = C2_exp(d.q, *p[:-1])
    else:
        tau = np.interp(d.q, Q_KNOTS, p[0])
    arrival = d.t+tau
    # Earliest feasible FIFO arrival proxy for the empirical families.
    arrival, first = np.unique(np.maximum.accumulate(arrival), return_index=True)
    return np.interp(d.t, arrival, d.t[first], left=np.nan, right=np.nan), p[-1]


def _features(d, src, T):
    # A common, fixed absolute oxygen scale prevents use of held-out end volume.
    s = np.nan_to_num(src, nan=0.).clip(0, d.t[-1])
    v = np.interp(s, d.t, d.v)
    q = np.interp(s, d.t, d.q) if T else np.ones(len(s))
    X = q[:,None]*np.exp(-.5*((v[:,None]-GAIN_CENTERS)/GAIN_WIDTH)**2)
    if T:
        a = np.exp(-(d.t[1]-d.t[0])/T)
        X = lfilter([1-a], [1,-a], X, axis=0, zi=a*X[:1])[0]
    return X


def _earliest_source(d,families):
    # The 65 s bound is on steady main-blow delay. Actual transport in the
    # preceding ramp can take longer. Intersect those source maps as well.
    earliest = d.t-MAX_MAIN_LAG
    for family in ("D1_plug","C2_exp"):
        seen=set()
        for p in families[family]:
            if family=="D1_plug" and p.V_eff==0:
                continue
            key=(p.tau0,p.V_eff,p.q0) if family=="D1_plug" else p[:-1]
            if key not in seen:
                earliest=np.minimum(earliest,_source(d,family,p)[0])
                seen.add(key)
    return earliest


def frozen_support(d, wash=(380,95), legacy=False, earliest=None):
    """Freeze the common detector mask before observing validation losses."""
    if earliest is None:
        earliest=_earliest_source(d,_support_families())
    ok = np.isfinite(earliest) & (earliest>=0) & d.valid
    if legacy:
        ok &= d.t>=115
    else:
        ok &= (earliest>=wash[1]) & (np.interp(earliest,d.t,d.v)>=wash[0])
    # A source could lie in a masked interior anywhere in this envelope.
    for g in d.t[~d.valid]:
        ok &= ~((earliest<g+2)&(d.t>g-2))
    return ok


def _moment(d, X, mask):
    Z = np.column_stack([X[mask], d.y[mask]])
    if len(Z)<10:
        raise ValueError("Insufficient frozen evaluation support")
    return Z.T@Z/len(Z)


def _coef(m):
    A = m[..., :-1, :-1]
    return np.linalg.solve(A+GAIN_PENALTY, m[..., :-1,-1,None])[...,0]


def _loss(m, beta):
    b = np.concatenate([beta, -np.ones_like(beta[..., :1])], axis=-1)
    return np.maximum(0., np.einsum("...i,...ij,...j->...", b, m, b))


def _refine(family, start, loss, best_loss, ceiling=20., radius=1.):
    """Bounded coordinate-wise quadratic interpolation; verify each trial
    and the joint proposal with the exact training objective."""
    bounds = [(6., 65., 2.), (4., ceiling, 4.), (0., 1., .25)]
    bounds.append((.2, .8, .15) if family == "C2_exp" else (0., 3., .75))
    current = np.asarray(start, float)
    best = tuple(start)
    start_loss = best_loss
    joint = current.copy()

    def trial(x):
        key = tuple(np.round(x, 9))
        if not _admissible(family, _physical(family, key)):
            return np.inf
        return float(loss(key))

    for axis, value in enumerate(current):
        lo, hi, step = bounds[axis]
        step *= radius
        left = np.clip(value - step, lo, hi - 2 * step)
        points = left + np.arange(3) * step
        errors = []
        x = current.copy()
        for point in points:
            x[axis] = point
            errors.append(trial(x))
        curvature = errors[0] - 2 * errors[1] + errors[2] if np.all(np.isfinite(errors)) else 0.
        if curvature > 1e-12:
            vertex = points[1] + .5 * step * (errors[0] - errors[2]) / curvature
            x[axis] = np.clip(vertex, points[0], points[-1])
            points = np.append(points, x[axis])
            errors.append(trial(x))
        k = np.argmin(errors)
        if errors[k] < start_loss:
            joint[axis] = points[k]
        if errors[k] < best_loss:
            x[axis] = points[k]
            best, best_loss = tuple(x), errors[k]
    joint_loss = trial(joint)
    return (tuple(joint), joint_loss) if joint_loss < best_loss else (best, best_loss)


class TimingSearch:
    """Equal-heat moment matrices on one frozen support, reused across selections."""

    def __init__(self, data, masks, ceiling, wash, legacy=False):
        self.data = data
        self.masks = masks
        self.ceiling = ceiling
        self.wash = wash
        self.legacy = legacy
        self.moments = lru_cache(maxsize=1024)(self._moments)
        self.grids = {}
        self.banks = {}

    def _moments(self, family, p):
        raw, centered = [], []
        for d, mask in zip(self.data, self.masks):
            src, mixing = _source(d, family, p)
            valid = frozen_support(d, self.wash, self.legacy, earliest=src)
            if not valid[mask].all():
                raise ValueError(f"{family} exceeds frozen {self.wash} support")
            features = _features(d, src, mixing)
            z = np.column_stack([features[mask], d.y[mask]])
            moment = z.T @ z / len(z)
            mean = z.mean(axis=0)
            raw.append(moment)
            centered.append(moment - np.outer(mean, mean))
        return np.array([raw, centered])

    def at(self, family, x):
        if family != "D0_const" and x[2] == 0:
            return self.moments("D0_const", tuple(x[:2]))
        return self.moments(family, _physical(family, x))

    def bank(self, family):
        if family not in self.banks:
            grid = _grid(family, self.ceiling)
            self.grids[family] = grid
            self.banks[family] = np.stack([self.at(family, x) for x in grid], axis=2)
        return self.banks[family]


    def select(self, family, objective, centered=False, constant=None, coarse=None):
        bank = self.bank(family)[int(centered)]
        losses = objective(bank) if coarse is None else coarse
        grid = self.grids[family]
        # Start the positive branch independently of the optimized zero branch.
        candidates = np.asarray([family == "D0_const" or x[2] > 0 for x in grid])
        k = np.argmin(np.where(candidates, losses, np.inf))

        @lru_cache(None)
        def loss(x):
            m = self.at(family, x)[int(centered)]
            return float(objective(m[:, None])[0])

        x, value = _refine(family, grid[k], loss, float(losses[k]), self.ceiling)
        if constant is not None:
            null = (*constant, *({"D1_plug": (0., 0.), "D2_lin": (0.,),
                                 "C2_exp": (0., .2)}[family]))
            null_loss = loss(null)
            if null_loss <= value:
                x, value = null, null_loss
        return _refine(family, x, loss, value, self.ceiling, radius=.35)[0]

    def score(self, family, x, gain_train, test):
        beta = _coef(self.at(family, x)[0, gain_train].mean(axis=0))
        p = _physical(family, x)
        return dict(parameters=asdict(p) if isinstance(p, Plug) else p, gains=beta.tolist(),
                    metrics=_metrics(self.data[test], self.masks[test], family, p, beta))


def _training_loss(train, groups=None):
    """Inner-validation MSE. For group gains each inner fit uses its own group."""
    inner_sets = [[k for k in train if k != j and (groups is None or groups[k] == groups[j])]
                  for j in train]
    def objective(bank):
        if groups is None:
            selected = bank[train]
            beta = _coef((selected.sum(axis=0) - selected) / (len(train) - 1))
            return _loss(selected, beta).mean(axis=0)
        return np.mean([_loss(bank[j], _coef(bank[others].mean(axis=0)))
                        for j, others in zip(train, inner_sets)], axis=0)
    return objective


def _profile_loss(weights):
    def objective(bank):
        m = np.tensordot(weights, bank, axes=(0, 0))
        return _loss(m, _coef(m))
    return objective


def _metrics(d, mask, family, p, beta):
    src,T = _source(d,family,p)
    pred = _features(d,src,T)@beta
    e = (pred-d.y)[mask]
    excitation = np.zeros(len(mask),bool)
    for name,t in d.events.items():
        if name != "up1":
            excitation |= (d.t>=t+10)&(d.t<=t+75)
    exc = (pred-d.y)[excitation&mask]
    return dict(n=int(mask.sum()), rmse=float(np.sqrt(np.mean(e**2))),
                mae=float(np.mean(abs(e))), shape_rmse=float(np.std(e)),
                excitation_rmse=float(np.sqrt(np.mean(exc**2))) if len(exc) else None)


def _bootstrap(search, ids, B, seed):
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(ids), size=(B, len(ids)))
    weights = np.array([np.bincount(row, minlength=len(ids)) for row in draws]) / len(ids)
    grid = search.grids["D1_plug"]
    grid_params = [_physical("D1_plug", x) for x in grid]
    bank = search.bank("D1_plug")
    const_ids = np.flatnonzero([p.V_eff == 0 for p in grid_params])
    samples = []
    zero_rates = []
    for mode in (0, 1):
        chosen = []
        for chunk in np.array_split(weights, max(1, (B + 15) // 16)):
            m = np.tensordot(chunk, bank[mode], axes=(1, 0))
            for w, losses in zip(chunk, _loss(m, _coef(m))):
                objective = _profile_loss(w)
                null = search.select("D0_const", objective, bool(mode), coarse=losses[const_ids])
                x = search.select("D1_plug", objective, bool(mode), null, losses)
                chosen.append(_physical("D1_plug", x))
        zero_rates.append(np.mean([p.V_eff == 0 for p in chosen]))
        if mode == 0:
            samples = chosen
    sampled = np.array([[p.tau0, p.V_eff, p.q0, p.T_lag] for p in samples])
    def quantities(params):
        lag = lambda q: np.array([p.tau(q) for p in params])
        return np.column_stack([lag(4.74), lag(4.35) - lag(4.74), lag(2.35)])
    values = quantities(samples)
    labels = ("tau_4.74", "delta_4.35_minus_4.74", "tau_2.35_model_dependent_extrapolation")
    path = CACHE / "delay_bootstrap.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, sampled_heat_ids=np.asarray(ids)[draws], parameters=sampled,
                        quantities=values, parameter_names=["tau0","V_eff","q0","T_lag"])
    bounds = {name: np.mean(sampled[:, j] == v) for name, j, v in
              (("V_eff_zero",1,0),("V_eff_max",1,MAX_VOLUME),("q0_zero",2,0),("q0_max",2,3))}
    objective = _profile_loss(np.full(len(ids), 1 / len(ids)))
    # Include the refined all-heat optimum and its optimized constant submodel.
    null = search.select("D0_const", objective)
    opt = search.select("D1_plug", objective, constant=null)
    coords = [*grid, (*null, 0., 0.), opt]
    losses = np.sqrt(np.r_[objective(bank[0]), *[objective(search.at("D1_plug", x)[0, :, None])[0]
                                                for x in coords[-2:]]])
    params = [_physical("D1_plug", x) for x in coords]
    def profile(axis):
        ticks, index = np.unique(np.round(axis, 8), return_inverse=True)
        best = np.full(len(ticks), np.inf)
        np.minimum.at(best, index, losses)
        return np.column_stack([ticks, best]).tolist()
    profiles = {k: profile(axis) for k, axis in zip(labels, quantities(params).T)}
    summary = dict(draws=B, seed=seed, path=str(path.relative_to(ROOT)),
                   objective="equal-heat profiled training RMSE with bounded local refinement",
                   ci95=dict(zip(labels,np.percentile(values,[2.5,97.5],axis=0).T.tolist())),
                   boundary_rates=bounds, profiles=profiles)
    return summary, zero_rates, profile([p.V_eff for p in params]), opt, null



def _standard(x):
    return (x-x.mean())/max(x.std(),1e-10)


def _innov(x):
    z = gaussian_filter1d(x.astype(float), 2.)
    z = z-gaussian_filter1d(z, 18.)
    rho = np.dot(z[:-1],z[1:])/max(np.dot(z[:-1],z[:-1]),1e-12)
    return np.r_[0.,z[1:]-np.clip(rho,-.98,.98)*z[:-1]]


def _dtw(x,y):
    """Unit-sample DTW on whitened windows with a +/- 8 s residual band."""
    x,y = _standard(x),_standard(y)
    n=len(x)
    cost=np.full((n+1,n+1),np.inf)
    cost[0,0]=0
    prev=np.zeros((n+1,n+1),np.int8)
    for i in range(1,n+1):
        for j in range(max(1,i-8),min(n,i+8)+1):
            paths=(cost[i-1,j-1],cost[i-1,j]+.1,cost[i,j-1]+.1)
            k=int(np.argmin(paths))
            cost[i,j]=(x[i-1]-y[j-1])**2+paths[k]
            prev[i,j]=k
    i=j=n
    warp=[]
    while i and j:
        if abs(x[i-1])>.5:
            warp.append(j-i)
        k=prev[i,j]
        i-=k!=2
        j-=k!=1
    return float(np.median(warp)) if warp else 0.


def event_windows(d, window=90, dtw=False, anchors=None):
    t=np.arange(int(d.t[-1])+1.)
    x=_innov(np.interp(t,d.t,d.q))
    y=_innov(np.interp(t,d.t,d.y))
    valid=np.interp(t,d.t,d.valid.astype(float))==1
    out=[]
    for name,center in (d.events if anchors is None else anchors).items():
        if name=="dn2" and d.att==2:
            continue
        # A fixed source event must have enough observed samples for every lag.
        idx=np.arange(round(center)-window//2,round(center)+(window+1)//2)
        idx=idx[(idx>=0)&(idx+65<len(t))]
        lags=np.arange(5,66)
        if len(idx):
            good=valid[idx]&valid[idx[:,None]+lags].all(axis=1)
            idx=idx[good]
        event_q=float(np.interp(center,d.t,d.q))
        row=dict(att=d.att,event=name,window=window,center_s=center,
                 q=event_q,flow_support=str(flow_label(event_q)),status="unresolved")
        if len(idx)>=max(18,window//2) and x[idx].std()>.0001:
            X=_standard(x[idx])
            Z=y[idx[:,None]+lags]
            std=Z.std(axis=0)
            r=X@(Z-Z.mean(axis=0))/(len(X)*np.maximum(std,1e-12))
            k=int(np.argmax(r))
            row.update(peak_ncc=float(r[k]),lag_s=int(lags[k]),samples=len(idx))
            if 0<k<len(lags)-1 and r[k]>=.2 and np.ptp(r)>.15:
                row["status"]="resolved"
                if dtw and np.all(np.diff(idx)==1):
                    # Independent broad-lag registration by constrained DTW cost
                    # after coarse shape matching on unwhitened first derivatives.
                    dx=np.gradient(np.interp(t,d.t,d.q))
                    dy=np.gradient(np.interp(t,d.t,d.y))
                    coarse=min(range(5,66,4),key=lambda lag:np.mean(
                        (_standard(dx[idx])-_standard(dy[idx+lag]))**2))
                    row["dtw_lag_s"]=coarse+_dtw(dx[idx],dy[idx+coarse])
        out.append(row)
    return out


def clock_sensitivity(segments,fits):
    all_rows=[]
    sliding=[]
    for s in segments:
        if s.segment_id:
            continue
        physical=series(s,fits[s.att,0],step=1.)
        row_anchors={k:np.interp(v,s.t_phys,s.row_id) for k,v in physical.events.items()}
        clocks={"t_phys":s.t_phys,"t_nominal":s.t_nominal-s.t_nominal[0]}
        if s.att==5:
            clocks.update({f"gap_{k}":s.clock.bracket_time(k) for k in ("lo","hi")})
        for name,t in clocks.items():
            # Refit oxygen interval rates on each clock; relabeling x alone is invalid.
            d=physical if name=="t_phys" else series(s,R1_main(s,axis=t),step=1.,axis=t)
            anchors={k:float(np.interp(v,s.row_id,t)) for k,v in row_anchors.items()}
            for W in (60,90,120,150):
                for row in event_windows(d,W,dtw=(W==90),anchors=anchors):
                    all_rows.append(dict(row,clock=name))
                centers={str(i):i for i in range(W//2,int(t[-1])-W//2-65,15)}
                windows=event_windows(d,W,anchors=centers)
                resolved=[r for r in windows if r["status"]=="resolved"]
                sliding.append(dict(att=s.att,clock=name,window=W,total_windows=len(windows),
                             resolved=resolved,median_lag_s=float(np.median([r["lag_s"] for r in resolved]))
                             if resolved else None))
    summary=[]
    for W in (60,90,120,150):
        selected={(r["att"],r["event"],r["clock"]):r for r in all_rows if
                  r["window"]==W and r["status"]=="resolved" and r["event"]!="up1"}
        common=sorted({(a,e) for a,e,c in selected if (a,e,"t_nominal") in selected and
                       (a,e,"t_phys") in selected})
        for c in ("t_nominal","t_phys"):
            by_heat={a:np.mean([selected[i,e,c]["lag_s"] for i,e in common if i==a])
                     for a,_ in common}
            if common:
                q=np.array([selected[i,e,c]["q"] for i,e in common])
                lag=np.array([selected[i,e,c]["lag_s"] for i,e in common])
                weight=np.array([1/sum(j==i for j,_ in common) for i,_ in common])
                slope=(float(np.polyfit(q,lag,1,w=np.sqrt(weight))[0])
                       if np.ptp(q)>1e-6 else None)
            else:
                slope=None
            summary.append(dict(window=W,clock=c,matched_pairs=common,
                                slope_s_per_flow=slope,heat_mean_lag_s=by_heat,
                                equal_heat_mean_s=float(np.mean(list(by_heat.values()))) if by_heat else None))
    return dict(windows=all_rows,sliding=sliding,matched_excluding_up1=summary)


def gap_sensitivity(s,p):
    """One-at-a-time integer enumeration and joint bounds on Att 5. Compare
    realized source row and lag at the same original detector observations."""
    from data_io_q2 import row_clock
    ref=Transport(oxygen_fit(s)).backward(s.t_phys,p)
    baseline=s.t_phys-ref
    jumps=np.flatnonzero(s.clock.jump)
    cases=[]
    for j in jumps:
        for ticks in range(s.clock.dt_lo[j],s.clock.dt_hi[j]+1):
            dt=s.clock.dt.copy()
            dt[j]=ticks
            cases.append((int(s.row_id[s.clock.updates[j+1]]),int(ticks),dt))
    for name,vec in (("all_lo",s.clock.dt_lo),("all_hi",s.clock.dt_hi)):
        dt=s.clock.dt.copy()
        dt[jumps]=vec[jumps]
        cases.append((name,None,dt))
    out=[]
    with threadpool_limits(limits=1,user_api="blas"):
        for row,ticks,dt in cases:
            t=row_clock(len(s.row_id),s.clock.updates,dt)
            src=Transport(oxygen_fit(s,axis=t)).backward(t,p)
            common=np.isfinite(src)&np.isfinite(ref)
            delta=(t-src-baseline)[common]
            row_shift=(np.interp(src[common],t,s.row_id)-
                       np.interp(ref[common],s.t_phys,s.row_id))
            out.append(dict(update_ending_row=row,ticks=ticks,n=int(common.sum()),
                            lag_delta_min_s=float(delta.min()),lag_delta_max_s=float(delta.max()),
                            source_row_max_displacement=float(np.max(abs(row_shift))),
                            changed_availability=int(np.count_nonzero(np.isfinite(src)!=np.isfinite(ref)))))
    return out


def relative_channel_delay(s,f):
    t=np.arange(int(s.t_phys[-1])+1.)
    q=f.o2(t)
    events=oxygen_events(t,q)
    rows=[]
    for name,center in events.items():
        if name=="up1" or (name=="dn2" and s.att==2):
            continue
        idx=t[(t>=center+5)&(t<=center+85)&s.observed(t)]
        lags=np.arange(10,66)
        if len(idx)<40:
            rows.append(dict(event=name,status="unresolved",reason="insufficient support"))
            continue
        X=(idx-idx.mean())/40
        trend=np.column_stack([np.ones(len(X)),X,X**2])
        Y=np.column_stack([f.co2(idx),f.co(idx)])
        Y-=trend@np.linalg.lstsq(trend,Y,rcond=None)[0]
        # Signed gains after partialling out the slow trend; common and
        # channel-specific fits share exactly the same nuisance regressors.
        U=np.array([np.interp(idx-lag,t,q) for lag in lags]).T
        U-=trend@np.linalg.lstsq(trend,U,rcond=None)[0]
        gain=(U.T@Y)/np.maximum((U**2).sum(axis=0)[:,None],1e-10)
        err=np.mean((Y[:,None,:]-U[:,:,None]*gain[None,:,:])**2,axis=0)
        null=np.maximum(np.mean(Y**2,axis=0),1e-12)
        score=err/null
        shared=int(np.argmin(score.sum(axis=1)))
        choice=score.argmin(axis=0)
        improvements=1-score[choice,[0,1]]
        joint=float(score[shared].sum()-score[choice,[0,1]].sum())
        weak=(min(improvements)<.15 or any(k in (0,len(lags)-1) for k in [*choice,shared])
              or any(np.ptp(lags[score[:,j]<=score[choice[j],j]+.03])>12 for j in (0,1)))
        rows.append(dict(event=name,center_s=center,status="unresolved" if weak else "resolved",
                         shared_s=int(lags[shared]),signed_gains=gain[choice,[0,1]].tolist(),
                         improvement_vs_slow_trend=improvements.tolist(),joint_relative_improvement=joint,
                         relative_co2_minus_co_s=None if weak else int(lags[choice[0]]-lags[choice[1]])))
    return rows


def spectral_check(s,f):
    """Use Q1 offline native spectral reconstruction and Q2 gases on one physical axis."""
    import glob
    paths=glob.glob(str(ROOT/f".cache/q1-hyx/models/att{s.att:02}_{s.heat_no}_routeA.npz"))
    if len(paths)!=1:
        raise FileNotFoundError(f"Missing Q1 spectral asset for {s.heat_no}")
    with np.load(paths[0],allow_pickle=False) as z:
        np.testing.assert_array_equal(z["t_o2_clock"][s.row_id],s.t_o2_clock)
        # Broad-band native spectral intensity, identical band limits in nm.
        band=(z["wavelengths"]>=600)&(z["wavelengths"]<=800)
        spec=z["reconstructed"][s.row_id][:,band].mean(axis=1)
    t=np.arange(int(s.t_phys[-1])+1.)
    x=_innov(np.interp(t,s.t_phys,spec))
    y=_innov(f.co2(t)+.5*f.co(t))
    idx=np.arange(100,len(t)-66)
    lags=np.arange(0,66)
    idx=idx[s.observed(idx)&s.observed(idx[:,None]+lags).all(axis=1)]
    def peak(response):
        Z=response[idx[:,None]+lags]
        corr=_standard(x[idx])@(Z-Z.mean(axis=0))/(len(idx)*np.maximum(Z.std(axis=0),1e-12))
        i=int(np.argmax(abs(corr)))
        return i,float(corr[i])
    i,r=peak(y)
    null=[abs(peak(np.roll(y,k))[1]) for k in range(75,len(t)-75,17)]
    return dict(band_nm=[600,800],lag_s=i,r=r,block_shift_p=(1+np.sum(np.asarray(null)>=abs(r)))/(1+len(null)),
                null_peaks=null,n=len(idx))


def _pwl_fit(data,train,events,penalty):
    rows=[(i,row) for i in train for row in events[i] if row["status"]=="resolved" and row["event"]!="up1"]
    if not rows:
        raise ValueError("No resolved training events for Quantile-PWL")
    weights=[1/sum(j==i for j,_ in rows) for i,_ in rows]
    return quantile_pwl([r["q"] for _,r in rows],[r["lag_s"] for _,r in rows],weights,penalty)


def _quantile_cv(data,masks,events,train,test,cache,ceiling=20):
    def fit(ids,pen,T):
        key=tuple(ids),pen
        if key not in cache:
            cache[key]=_pwl_fit(data,ids,events,pen)
        curves=cache[key]
        p=(curves[1],T)
        def moment(i):
            mkey=("moment",i,T,curves[1].tobytes(),masks[i].tobytes())
            if mkey not in cache:
                X=_features(data[i],*_source(data[i],"Quantile-PWL",p))
                cache[mkey]=_moment(data[i],X,masks[i])
            return cache[mkey]
        moments=np.mean([moment(i) for i in ids],axis=0)
        return curves,_coef(moments),moment
    grid=list(product((.015,.09),(4,12,20) if ceiling == 20 else (4,12,20,26,32)))
    err=[]
    for pen,T in grid:
        losses=[]
        for i in train:
            curves,beta,moment=fit([j for j in train if j!=i],pen,T)
            losses.append(_loss(moment(i),beta))
        err.append(np.mean(losses))
    pen,T=grid[int(np.argmin(err))]
    curves,beta,_=fit(train,pen,T)
    return dict(knots=Q_KNOTS.tolist(),curves=curves.tolist(),T_lag=T,penalty=pen,
                flow_support=flow_label(Q_KNOTS).tolist(),
                metrics=_metrics(data[test],masks[test],"Quantile-PWL",(curves[1],T),beta))


SCORE_NAMES = ("rmse", "shape_rmse", "excitation_rmse")


def _cv(search, events, cache, primary_diagnostics=False, wide=False):
    data, masks = search.data, search.masks
    groups = [d.att <= 4 for d in data]
    folds, centered, group_null = {}, [], []
    for i, d in enumerate(data):
        train = [j for j in range(len(data)) if i != j]
        group = [j for j in train if groups[j] == groups[i]]
        objective = _training_loss(train)
        constant = search.select("D0_const", objective)
        models = {"D0_const": search.score("D0_const", constant, train, i)}
        for family in FAMILIES[1:]:
            x = search.select(family, objective, constant=constant)
            models[family] = search.score(family, x, train, i)
        models["Quantile-PWL"] = _quantile_cv(data, masks, events, train, i, cache, search.ceiling)
        if not wide:
            basis = [_moment(data[j], _features(data[j], data[j].t, 0), masks[j]) for j in train]
            beta = _coef(np.mean(basis, axis=0))
            models["stage_progress_only"] = dict(parameters=None, gains=beta.tolist(),
                metrics=_metrics(d, masks[i], "stage_progress_only", None, beta))
            for name, loss in (("D3_fallback_group", _training_loss(group)),
                               ("shared_delay_group_gain", _training_loss(train, groups))):
                null = search.select("D0_const", loss)
                x = search.select("D1_plug", loss, constant=null)
                models[name] = search.score("D1_plug", x, group, i)
                if primary_diagnostics and name == "shared_delay_group_gain":
                    group_null.append(search.score("D0_const", null, group, i)["metrics"])
        if primary_diagnostics:
            null = search.select("D0_const", objective, centered=True)
            x = search.select("D1_plug", objective, centered=True, constant=null)
            centered.append([search.score(f, p, train, i)["metrics"] for f, p in
                             (("D0_const", null), ("D1_plug", x))])
        base = models["D0_const"]["metrics"]["rmse"]
        folds[d.att] = dict(train_ids=[data[j].att for j in train],
            event_samples={k: int(np.count_nonzero(masks[i] & (d.t >= t+10) & (d.t <= t+65)))
                           for k,t in d.events.items() if k in ("dn1","up2")},
            detector_grid_indices=np.flatnonzero(masks[i]).tolist(), models=models,
            paired_delta_rmse_vs_D0={k:v["metrics"]["rmse"]-base for k,v in models.items()})
    return folds, centered, group_null


def _mean_scores(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in SCORE_NAMES}


def _model_means(folds):
    return {family: _mean_scores([f["models"][family]["metrics"] for f in folds.values()])
            for family in next(iter(folds.values()))["models"]}


def delay_validation(data, B=500, seed=2026, sensitivity=True):
    events = [event_windows(d) for d in data]
    washes = {"primary": (380,95), "short_wash": (300,75), "long_wash": (460,115), "legacy_t115": (0,0)}
    results = {"configuration": dict(washes=washes, gain_centers_m3=GAIN_CENTERS.tolist(),
                gain_width_m3=GAIN_WIDTH, D2_penalty=.0003, main_lag_cap_s=MAX_MAIN_LAG,
                V_eff_max=MAX_VOLUME, anchor_flow=ANCHOR_FLOW, mixing_time_bounds_s=[4,20],
                search="shared steady-lag anchor, optimized constant branch, bounded quadratic local refinement")}
    cache = {}
    with threadpool_limits(limits=1, user_api="blas"):
        envelope = _support_families()
        earliest = [_earliest_source(d, envelope) for d in data]
        for name, wash in washes.items():
            if not sensitivity and name != "primary":
                continue
            legacy = name == "legacy_t115"
            masks = [frozen_support(d, wash, legacy, e) for d,e in zip(data, earliest)]
            search = TimingSearch(data, masks, 20, wash, legacy)
            folds, centered, group_null = _cv(search, events, cache, name == "primary")
            results[name] = folds
            if name != "primary":
                continue
            boot, zeros, profile, opt, null = _bootstrap(search, [d.att for d in data], B, seed)
            results["bootstrap"] = boot
            objective = _profile_loss(np.full(len(data), 1 / len(data)))
            best = {f: _physical(f, search.select(f, objective, constant=null)) for f in FAMILIES[2:]}
            best["D1_plug"] = asdict(_physical("D1_plug", opt))
            best["D1_profile_V_eff"] = profile
            results["lookup"] = best
            ratios = [1-f["models"]["D3_fallback_group"]["metrics"]["shape_rmse"] /
                      f["models"]["shared_delay_group_gain"]["metrics"]["shape_rmse"] for f in folds.values()]
            consistent = bool(np.all(np.asarray(ratios) >= .03))
            results["group_check"] = dict(paired_shape_improvements=ratios, consistent_three_percent=consistent,
                                          status="eligible_for_review" if consistent else "dormant")
            means = _model_means(folds)
            center0, center1 = (_mean_scores(column) for column in zip(*centered))
            diagnostics = dict(
                centering=dict(objective="within-heat centered design and response in inner training/validation; raw outer-training gains",
                    raw_D1_minus_D0={k:means["D1_plug"][k]-means["D0_const"][k] for k in SCORE_NAMES},
                    centered_D1_minus_D0={k:center1[k]-center0[k] for k in SCORE_NAMES},
                    bootstrap_draws=B, raw_zero_volume_rate=zeros[0], centered_zero_volume_rate=zeros[1]),
                shared_timing_group_gains=dict(D0_const=_mean_scores(group_null), D1_plug=means["shared_delay_group_gain"]))
            if sensitivity:
                wide = TimingSearch(data, masks, 32, wash)
                wide_folds, _, _ = _cv(wide, events, cache, wide=True)
                memory = {}
                # Fix the transport law when isolating the effect of filter memory.
                for T in (20, 32):
                    rows = []
                    for d, mask in zip(data, masks):
                        src = _source(d, "D1_plug", Plug(**best["D1_plug"]))[0]
                        volume = np.interp(np.nan_to_num(src), d.t, d.v)
                        early = (volume-d.v[0] < 450).astype(float)
                        a = np.exp(-(d.t[1]-d.t[0])/T)
                        weight = lfilter([1-a], [1,-a], early, zi=[a*early[0]])[0]
                        idx = np.flatnonzero(mask)[0]
                        rows.append(dict(att=d.att, first_detector_s=d.t[idx], pre_stage_II_weight=weight[idx]))
                    memory[T] = rows
                diagnostics["mixing_ceiling"] = dict(primary_s=20, sensitivity_s=32,
                    means_20={k:means[k] for k in (*FAMILIES, "Quantile-PWL")}, means_32=_model_means(wide_folds),
                    D1_mixing_s_by_heat={T:[f["models"]["D1_plug"]["parameters"]["T_lag"] for f in fs.values()]
                                         for T,fs in ((20,folds),(32,wide_folds))},
                    memory_fixed_transport=best["D1_plug"], first_row_filter_memory=memory)
            results["optimization_sensitivities"] = diagnostics
    return results


GAS_CHANNELS = {"CO2":"q_CO2", "CO":"q_CO", "Combined":"q_O_gas"}
FLOW_BINS = ("<4.0","4.0-4.5","4.5-5.0","5.0-5.5",">=5.5")


def unconstrained_windows(frames):
    events = []
    for width in (150, 90, 120):
        n = 2*width+1
        axis = np.arange(n) - (n-1)/2
        ss = axis @ axis
        for i, frame in frames.items():
            q = frame.q_O2.to_numpy()
            valid = frame.observed_mask.to_numpy()
            for j in range(0,len(q)-n-180+1,60):
                if not valid[j:j+n+180].all():
                    continue
                source = q[j:j+n]
                residual = source-source.mean()-(source@axis)/ss*axis
                for gas, field in GAS_CHANNELS.items():
                    block = frame[field].to_numpy()[j:j+n+180]
                    sums = np.correlate(block,np.ones(n))
                    power = np.correlate(block**2,np.ones(n))-sums**2/n-np.correlate(block,axis)**2/ss
                    denom = np.sqrt(np.maximum(0,power)*(residual@residual))
                    corr = np.divide(np.correlate(block,residual),denom,out=np.full(181,np.nan),where=denom>1e-9)
                    if not np.isfinite(corr).any():
                        continue
                    peak = np.nanargmax(corr)
                    events.append(dict(att=i, width_s=width, channel=gas.lower(), start_s=j/2,
                        q=source.mean(), lag=peak/2, r=corr[peak], boundary=bool(peak in (0,180))))
    records = pd.DataFrame(events)
    records["bin"] = np.digitize(records.q,[4.,4.5,5.,5.5])
    bins, trends = [], []
    for (width,gas), group in records.groupby(["width_s","channel"]):
        for subset, g in (("all",group),("interior_peak",group[~group.boundary])):
            slopes, ranks, shorter = [], [], []
            for _, heat in g.groupby("att"):
                slopes.append(linregress(heat.q,heat.lag).slope)
                ranks.append(spearmanr(heat.q,heat.lag).statistic)
                lo, hi = heat[heat.q<4], heat[heat.q>=4.5]
                if len(lo) and len(hi):
                    shorter.append(hi.lag.median() < lo.lag.median())
            signs = np.array(list(product((-1,1), repeat=len(slopes))))
            rho, rp = spearmanr(g.q,g.lag)
            lr = linregress(g.q,g.lag)
            trend = dict(width_s=width,channel=gas,subset=subset, rho=rho,rho_p=rp,
                ols_slope=lr.slope,ols_p=lr.pvalue,mean_within_heat_slope=np.mean(slopes),
                slope_signflip_p=np.mean(abs(signs@slopes)>=abs(np.sum(slopes))-1e-10),
                rho_signflip_p=np.mean(abs(signs@ranks)>=abs(np.sum(ranks))-1e-10),
                high_shorter_n=sum(shorter),paired_heats=len(shorter),high_shorter_fraction=np.mean(shorter))
            trends.append(dict(**trend,n_windows=len(g),n_heats=g.att.nunique(), boundary_rate=g.boundary.mean()))
            for b,label in enumerate(FLOW_BINS):
                part = g[g.bin==b]
                by_heat = part.groupby("att")[["q","lag","r"]].median()
                bins.append(dict(**trend, flow_bin=label, n_windows=len(part), n_heats=len(by_heat),
                    typical_q=by_heat.q.median(), lag_median=by_heat.lag.median(),lag_p25=by_heat.lag.quantile(.25),
                    lag_p75=by_heat.lag.quantile(.75),typical_r=by_heat.r.median(),boundary_rate=part.boundary.mean()))
    return pd.DataFrame(bins), trends


def detrended(values, indices):
    decay = np.exp(-2/30)
    residuals = []
    for run in np.split(np.asarray(values), np.flatnonzero(np.diff(indices)!=1)+1):
        slow = lfilter([1-decay],[1,-decay],run,zi=[decay*run[0]])[0]
        residuals.append(run-slow)
    return np.concatenate(residuals)


def paired_difference(values, reference):
    delta = np.asarray(values)-reference
    if not np.any(delta):
        return dict(mean_delta=0.,wilcoxon_p=1.,paired_t_p=1.)
    return dict(mean_delta=delta.mean(),wilcoxon_p=wilcoxon(delta).pvalue,
                paired_t_p=ttest_1samp(delta,0).pvalue)


def frozen_alignment(data, fits, folds):
    rows = []
    for d in data:
        fold, fit = folds[d.att], fits[d.att,0]
        idx = np.array(fold["detector_grid_indices"])
        gas = [fit.co2(d.t[idx]),fit.co(d.t[idx]),d.y[idx]]
        for model in ("Unaligned","D0_const","D1_plug","Quantile-PWL"):
            if model=="Unaligned":
                source = d.t
            else:
                spec = fold["models"][model]
                if model=="Quantile-PWL":
                    params = spec["curves"][1],spec["T_lag"]
                else:
                    params = spec["parameters"]
                    if model=="D1_plug":
                        params = Plug(**params)
                source = _source(d,model,params)[0]
            x = detrended(fit.o2(source[idx]),idx)
            for channel, y in zip(GAS_CHANNELS,gas,strict=True):
                rows.append(dict(att=d.att, model=model, channel=channel, n=len(idx),
                    r=np.corrcoef(x,detrended(y,idx))[0,1]))
    summary = []
    for channel, group in pd.DataFrame(rows).groupby("channel"):
        scores = group.pivot(index="att",columns="model",values="r")
        for model in scores:
            summary.append(dict(channel=channel, model=model,mean=scores[model].mean(),median=scores[model].median(),
                vs_unaligned=paired_difference(scores[model],scores.Unaligned),
                vs_fixed=paired_difference(scores[model],scores.D0_const)))
    return dict(folds=rows,summary=summary,filter_time_s=30,step_s=2,reset="first row of contiguous frozen run")


OPTICAL_FEATURES = ("visible","red","log_median","Na","K","PCA1","PLS1")
OPTICAL_GRID = [(anchor,law,fraction,mix) for anchor in (10,25,40,55)
    for law,fraction in (("constant",0.),("plug",.5),("plug",1.),("inverse",.5),("inverse",1.),
                         ("optical_inverse",.5),("optical_inverse",1.)) for mix in (0,12)]


def spectral_bands(intensity, wavelengths):
    values = np.maximum(intensity.astype(float),0.)
    def band(low,high):
        return values[:,(wavelengths>=low)&(wavelengths<=high)]
    return np.column_stack([band(400,700).mean(axis=1)/1e4,band(600,800).mean(axis=1)/1e4,
        np.log1p(np.median(band(400,700),axis=1)),band(588,590).mean(axis=1)/1e4,
        band(766,770).mean(axis=1)/1e4,band(450,500).mean(axis=1)/1e4,band(650,680).mean(axis=1)/1e4])


def optical_design(t, volume, rate, bands, config):
    """Receipt-row predictors. Frozen detector row selection is external to this function."""
    anchor, law, fraction, mixing = config
    if law=="plug":
        end = t.searchsorted(t-(1-fraction)*anchor,side="right")-1
        source = volume.searchsorted(volume[end.clip(0)]-fraction*anchor*4.74,side="right")-1
        source = np.minimum(source,end)
    else:
        multiplier = 1.
        if law=="optical_inverse":
            multiplier = .75+.5*np.clip(np.log1p(1e4*bands[:,1])/np.log1p(65535),0,1)
        tau = np.clip(anchor*(1-fraction+fraction*4.74/np.maximum(rate,.75)*multiplier),2,90)
        arrival = np.maximum.accumulate(t+tau)
        source = arrival.searchsorted(t,side="right")-1
    if np.any(source>np.arange(len(t))):
        raise ValueError("Optical source after detector receipt")
    signal = bands[source.clip(0)].copy()
    if mixing:
        for j, decay in enumerate(np.exp(-np.diff(t)/mixing),1):
            signal[j] = decay*signal[j-1]+(1-decay)*signal[j]
    stage = volume/3400
    return np.column_stack([np.ones(len(t)),stage,stage**2,signal])


def optical_gains(moment, target):
    """Standardize and estimate PCA/PLS directions using only the supplied training moments."""
    cov = moment-moment[:,:,0,None]*moment[:,None,0,:]
    spectral = cov[:,3:10,3:10]
    scale = np.sqrt(np.maximum(1e-12,np.diagonal(spectral,axis1=1,axis2=2)))
    pc = np.linalg.eigh(spectral/(scale[:,:,None]*scale[:,None,:]))[1][:,:,-1]
    pls = cov[:,3:10,10+target]/scale
    pls /= np.maximum(1e-12,np.linalg.norm(pls,axis=1)[:,None])
    projection = np.zeros((len(moment),7,10,4))
    projection[:,:,:3,:3] = np.eye(3)
    projection[:,:5,3:8,3] = np.eye(5)
    projection[:,5,3:,3] = pc/scale
    projection[:,6,3:,3] = pls/scale
    transpose = projection.swapaxes(-1,-2)
    gram = transpose@moment[:,None,:10,:10]@projection
    rhs = transpose@moment[:,None,:10,10+target,None]
    return (projection@np.linalg.solve(gram+np.diag([1e-10,1e-5,1e-5,1e-5]),rhs))[...,0]


def optical_validation(heats, mains, frames, folds):
    from causal_q3_contract import causal_rows
    from data_io_q2 import MODEL_DIR
    blocks, moments = {}, {}
    for h in heats:
        i = h.att_idx
        s, frame = mains[i], frames[i]
        idx = np.array(folds[i]["detector_grid_indices"])
        rows = s.row_id
        native = s.t_phys
        samples = native.searchsorted(idx*2.,side="right")-1
        y = frame[list(GAS_CHANNELS.values())].to_numpy()[idx*4]
        with np.load(MODEL_DIR/f"att{i:02}_{h.heat_no}_routeB.npz",allow_pickle=False) as z:
            route = spectral_bands(z["reconstructed"][rows],h.wavelengths)
        raw = spectral_bands(h.intensity[rows],h.wavelengths)
        receipt = causal_rows(h.sequence[rows],h.intensity[rows],h.wavelengths,s.cum_o2,s.co2,s.co,
                              Plug(2,0,0,4),np.zeros((6,2)))
        flow = np.nan_to_num(receipt[:,9],nan=0.)
        for arm,t,v,q,bands in (
            ("offline",native,np.interp(native,frame.t_phys,frame.V_O2),np.interp(native,frame.t_phys,frame.q_O2),route),
            ("train_receipt",receipt[:,3],s.cum_o2,flow,route),
            ("test_receipt",receipt[:,3],s.cum_o2,flow,raw)):
            design = np.stack([np.column_stack([optical_design(t,v,q,bands,params)[samples],y])
                               for params in OPTICAL_GRID])
            blocks[arm,i] = design
            moments[arm,i] = design.swapaxes(1,2)@design/len(y)
    results, summaries = [], []
    fixed = np.array([law=="constant" for _,law,_,_ in OPTICAL_GRID])
    for arm,train_arm,test_arm in (("strict","train_receipt","test_receipt"),("offline","offline","offline")):
        for cohort, ids in (("all10",sorted(mains)),("without_heat5",sorted(mains.keys()-{5}))):
            for j, channel in enumerate(GAS_CHANNELS):
                key = dict(arm=arm,cohort=cohort,channel=channel)
                paired = []
                for test in ids:
                    train = [i for i in ids if i!=test]
                    validation = []
                    for inner in train:
                        inner_train = [moments[train_arm,i] for i in train if i!=inner]
                        gains = optical_gains(np.mean(inner_train,axis=0),j)
                        m = moments[test_arm,inner]
                        errors = (np.einsum("kpi,kij,kpj->kp",gains,m[:,:10,:10],gains)
                            -2*np.einsum("kpi,ki->kp",gains,m[:,:10,10+j])+m[:,10+j,10+j,None])
                        validation.append(np.maximum(errors,0.))
                    objective = np.mean(validation,axis=0)
                    gains = optical_gains(np.mean([moments[train_arm,i] for i in train],axis=0),j)
                    idx = np.array(folds[test]["detector_grid_indices"])
                    scores = []
                    for model, valid in (("fixed",fixed),("dynamic",~fixed)):
                        k, feature = np.unravel_index(np.argmin(np.where(valid[:,None],objective,np.inf)),objective.shape)
                        sample = blocks[test_arm,test][k]
                        beta = gains[k,feature]
                        pred, y = sample[:,:10]@beta, sample[:,10+j]
                        rmse = np.mean((pred-y)**2)**.5
                        r = np.corrcoef(detrended(pred,idx),detrended(y,idx))[0,1]
                        results.append(dict(**key,att=test,train_ids=train,model=model,config=OPTICAL_GRID[k],
                            feature=OPTICAL_FEATURES[feature],beta=beta.tolist(),inner_mse=objective[k,feature],
                            n=len(y),rmse=rmse,r=r))
                        scores.extend([rmse,r])
                    paired.append(scores)
                p = np.array(paired)
                summaries.append(dict(**key,fixed_rmse=p[:,0].mean(),fixed_r=p[:,1].mean(),
                    dynamic_rmse=p[:,2].mean(),dynamic_r=p[:,3].mean(),
                    rmse_test=paired_difference(p[:,2],p[:,0]),r_test=paired_difference(p[:,3],p[:,1])))
    return dict(folds=results,summary=summaries,configs=OPTICAL_GRID,features=OPTICAL_FEATURES,
                selection="minimum inner equal-heat MSE",decision="constant comparator; dynamic sensitivity",
                strict_held_out="raw native frame bands and receipt state; offline detector indices for scoring only")


def synthetic_recovery(seeds=(17,31,53,79)):
    """Generate independent persistently excited source flows and noisy detector
    responses. Search receives only the synthetic observations; truth stays in scoring.
    """
    from scipy.interpolate import make_interp_spline
    from reconstruct_q2 import Flow
    coords = _grid("D1_plug")
    grid = [_physical("D1_plug", x) for x in coords]
    scores=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        t=np.arange(0.,1000.,2.)
        q=np.interp(t,np.arange(0,1050,35),rng.uniform(2.3,5.,30))
        spl=make_interp_spline(t,q,k=3)
        flow=Flow(spl,spl.antiderivative())
        d=Series(0,t,q,flow.volume(t),np.zeros(len(t)),np.ones(len(t),bool),{},Transport(flow))
        mask=t>=180
        def response_of(source,T):
            driver=np.interp(np.nan_to_num(source),t,q)
            a=np.exp(-(t[1]-t[0])/T)
            return lfilter([1-a],[1,-a],driver,zi=[a*driver[0]])[0][mask]
        designs=np.array([response_of(*_source(d,"D1_plug",p)) for p in grid])
        constant=np.array([p.V_eff==0 for p in grid])
        for family,truth in (("D1_plug",Plug(7.3,117.4,0.,10.7)),
                             ("D1_plug",Plug(11.1,149.3,1.2,15.1)),
                             ("C2_exp",(12.4,97.,.37,9.5)),("D0_const",(18.7,11.3))):
            source,T=_source(d,family,truth)
            response=response_of(source,T)+lfilter([1],[1,-.55],rng.normal(0,.04,len(t)))[mask]
            err=np.mean((designs-response)**2,axis=1)
            c=grid[np.argmin(np.where(constant,err,np.inf))]
            def null_mse(par):
                return np.mean((response_of(t-par[0],par[1])-response)**2)
            optimum=minimize(null_mse,[c.tau0,c.T_lag],bounds=[(6.,65.),(4.,20.)],
                             method="L-BFGS-B",options={"ftol":1e-14,"gtol":1e-10})
            if not optimum.success:
                raise ArithmeticError(optimum.message)
            c=Plug(float(optimum.x[0]),0,0.,float(optimum.x[1]))
            i=int(np.argmin(np.where(constant,np.inf,err)))
            def plug_mse(x):
                prediction = response_of(*_source(d, "D1_plug", _physical("D1_plug", x)))
                return np.mean((prediction-response)**2)
            x, positive_loss = _refine("D1_plug", coords[i], plug_mse, err[i])
            x, positive_loss = _refine("D1_plug", x, plug_mse, positive_loss, radius=.35)
            plug = _physical("D1_plug", x)
            raw = plug if positive_loss < optimum.fun else c
            delta = float(np.sqrt(optimum.fun)-np.sqrt(positive_loss))
            # Two extra transport parameters. BIC is descriptive under AR noise.
            bic_gain=len(response)*np.log(optimum.fun/positive_loss)-2*np.log(len(response))
            detected=delta>=.002 and bic_gain>0
            p=plug if detected else c
            levels=np.array([2.35,4.35,4.74])
            if family=="D1_plug":
                true=truth.tau(levels)
            elif family=="C2_exp":
                true=C2_exp(levels,*truth[:-1])
            else:
                true=D0_const(levels,truth[0])
            scores.append(dict(seed=seed,truth_family=family,truth=asdict(truth) if isinstance(truth,Plug) else truth,
                               estimate=asdict(p),tau_errors=(p.tau(levels)-true).tolist(),
                               raw_argmin=asdict(raw),constant_estimate=asdict(c),
                               flow_support=flow_label(levels).tolist(),
                               rmse=float(np.sqrt(positive_loss if detected else optimum.fun)),
                               delta_rmse=delta,bic_gain=float(bic_gain),flow_effect_detected=bool(detected),
                               raw_false_positive_slope=bool(raw.V_eff>0) if family=="D0_const" else None,
                               false_positive_slope=bool(detected) if family=="D0_const" else None))
    return scores


