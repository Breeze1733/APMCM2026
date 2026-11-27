import sys
sys.dont_write_bytecode = True

import numpy as np
from numba import njit


# Base columns: 20 bands, red/blue, NIR/red, centroid, spread, Na, K,
# saturation, log integrated energy, UV floor. Optical summaries use no furnace ID.
COLOR, NIR, CENTROID, SPREAD, NA, K, SAT, ENERGY, UV = range(20, 29)
DYNAMIC = np.array([COLOR, NIR, CENTROID, NA, K, SAT])
GAINS = 1 - 2. ** (-1 / np.array([12., 50., 160.]))
SIGNATURE = [NIR, CENTROID, COLOR]
COMPACT = [COLOR, NIR, CENTROID, SPREAD, NA, K, SAT, 28, 29, 33, 38]
COMPACT_V2 = COMPACT + list(range(66, 74))
FLICKER_GAINS = 1 - 2. ** (-1 / np.array([10., 40.]))
O2_KNOTS = np.r_[[0.] * 3, np.linspace(0., 3700., 12), [3700.] * 3]
# Frozen RBF detrending basis for the offline complementarity analysis.
O2_CENTERS = np.linspace(0, 3600, 12)


class NativeSpectrum:
    def __init__(self, wl, group):
        keep = (wl >= 340.535) & (wl <= 1023.303)
        keep[1412 if group == "6B" else 118] = False
        self.keep = np.flatnonzero(keep)
        x = wl[keep]
        dx = np.gradient(x)
        self.uv = (x >= 345) & (x <= 395)
        def window(lo, hi):
            return dx * ((x >= lo) & (x < hi))
        bands = [window(a, a+30) for a in range(400, 1000, 30)]
        moments = [dx, dx*x, dx*x*x]
        colors = [window(*r) for r in [(420,500),(600,700),(780,920)]]
        lines = []
        for lo,hi in [(586,592.5),(763.5,772.5)]:
            core = window(lo,hi)
            wing = window(lo-6,lo) + window(hi,hi+6)
            lines.extend([core/core.sum(), wing/wing.sum()])
        self.integration = np.ascontiguousarray(np.column_stack(bands+moments+colors+lines))

    def measure(self, frames):
        x = frames[:, self.keep].astype(np.float64)
        floor = np.median(x[:, self.uv], axis=1)
        sat = (x >= 65535).mean(axis=1)
        energy = np.maximum(x-floor[:, None], 0.) @ self.integration
        band = energy[:, :20]
        total, first, second, blue, red, nir, na, na_w, k, k_w = energy[:,20:].T
        center = first / np.maximum(total, 1.)
        return np.column_stack((band/np.maximum(band.sum(axis=1,keepdims=True),1.),
            np.log((red+1)/(blue+1)), np.log((nir+1)/(red+1)), center,
            np.sqrt(np.maximum(second/np.maximum(total,1.)-center**2,0.)),
            np.log((na+1)/(na_w+1)), np.log((k+1)/(k_w+1)), sat,
            np.log1p(total), floor))

    def batch(self, frames):
        return np.vstack([self.measure(frames[i:i+64]) for i in range(0,len(frames),64)])


def calibration(bases):
    # Each heat supplies the same number of ordered quantiles.
    energy = np.concatenate([np.quantile(b[:, ENERGY], np.linspace(0,1,101)) for b in bases])
    lo, med, hi = np.quantile(energy, [.01,.5,.99])
    scale = max(.05, 1.4826*np.median(abs(energy-med)))
    return np.array([lo, hi, med, scale, max(.05, .1*scale)])


@njit
def advance(base, bounds, state, means, flicker, n):
    lo,hi,initial,scale,floor = bounds
    if n == 0:
        state[0],state[1] = initial,scale**2
        for j in range(len(DYNAMIC)):
            means[:,j] = base[DYNAMIC[j]]
    loge = min(hi,max(lo,base[ENERGY]))
    delta = loge-state[0]
    rel = min(8.,max(-8.,delta/max(floor,np.sqrt(state[1]))))
    state[0] += GAINS[1]*delta
    state[1] = (1-GAINS[1])*(state[1]+GAINS[1]*delta**2)
    out = np.empty(74)
    out[:27] = base[:27]
    out[27],out[28],out[29] = loge,rel,1. if n<12 else 0.
    k = 30
    for i in range(3):
        for j in range(len(DYNAMIC)):
            x = base[DYNAMIC[j]]
            means[i,j] += GAINS[i]*(x-means[i,j])
            out[k],out[k+1] = means[i,j],x-means[i,j]
            k += 2
    values = (loge, base[COLOR], base[NA], base[K])
    for i, gain in enumerate(FLICKER_GAINS):
        for c, value in enumerate(values):
            if n == 0:
                flicker[i,c,0] = value
                flicker[i,c,1] = 0.
            diff = value - flicker[i,c,0]
            flicker[i,c,0] += gain * diff
            flicker[i,c,1] = (1-gain) * (flicker[i,c,1] + gain*diff*diff)
            out[66+4*i+c] = np.sqrt(max(0., flicker[i,c,1]))
    return out


@njit
def trajectory(base,bounds):
    state,means = np.zeros(2),np.zeros((3,len(DYNAMIC)))
    flicker = np.zeros((2,4,2))
    out = np.empty((len(base),74))
    for i in range(len(base)):
        out[i] = advance(base[i],bounds,state,means,flicker,i)
    return out


class CausalSpectralFeatureExtractor:
    def __init__(self, wl, group, bounds):
        self.native = NativeSpectrum(wl,group)
        self.bounds = bounds
        self.state = np.zeros(2)
        self.means = np.zeros((3,len(DYNAMIC)))
        self.count = 0
        self.flicker = np.zeros((2,4,2))

    def step(self, frame):
        base = self.native.measure(frame[None,:])[0]
        return self.from_base(base)

    def from_base(self, base):
        x = advance(base,self.bounds,self.state,self.means,self.flicker,self.count)
        self.count += 1
        return x


@njit
def oxygen_basis(volume):
    x = min(3700., max(0., volume))
    span = min(13, np.searchsorted(O2_KNOTS, x, side="right") - 1)
    out = np.zeros(16)
    out[span] = 1.
    # Cox-de Boor recursion, updating the four active terms left to right.
    for degree in range(1,4):
        for j in range(span-degree, span+1):
            width = O2_KNOTS[j+degree] - O2_KNOTS[j]
            left = (x-O2_KNOTS[j])*out[j]/width if width else 0.
            width = O2_KNOTS[j+degree+1] - O2_KNOTS[j+1]
            right = (O2_KNOTS[j+degree+1]-x)*out[j+1]/width if width else 0.
            out[j] = left + right
    return out


class CausalOxygenFeatureExtractor:
    def __init__(self):
        from collections import deque
        self.buffer = deque(maxlen=13)
        self.count = 0
        self.started_step = -1

    def step(self, volume):
        if self.buffer and volume < self.buffer[-1]:
            self.buffer.clear()
            self.started_step = -1
        if self.started_step < 0 and volume > 1.:
            self.started_step = self.count
        self.buffer.append(float(volume))
        dt = .5*(len(self.buffer)-1)
        q = max(0.,(volume-self.buffer[0])/dt) if dt >= 1. else 0.
        elapsed = .5*(self.count-self.started_step)
        ratio = float(q > 0.)
        if self.started_step >= 0 and elapsed > 5. and volume > 1.:
            ratio = min(2.5, max(0., q / max(volume/elapsed, .5)))
        self.count += 1
        out = oxygen_basis(volume)
        out[14:] = q, ratio
        return out


def oxygen_features(volume):
    return np.stack([*map(CausalOxygenFeatureExtractor().step, volume)])


def uv_audit(base):
    masks = {"all": np.ones(len(base),bool), "dim_decile": base[:,ENERGY]<=np.quantile(base[:,ENERGY],.1),
             "saturated": base[:,SAT]>0, "line_rich_decile": base[:,NA]>=np.quantile(base[:,NA],.9)}
    return {k: dict(n=int(m.sum()), uv_p10_p50_p90=np.quantile(base[m,UV],[.1,.5,.9]).tolist() if m.any() else [])
            for k,m in masks.items()}
