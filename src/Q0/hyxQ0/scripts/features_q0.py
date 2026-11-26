"""Retained-observation interfaces. No source indices or clock enter a blind fit."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import uniform_filter1d


@dataclass(frozen=True, slots=True)
class BlindQueryInput:
    co2: np.ndarray
    co: np.ndarray
    r_na_tot: np.ndarray
    r_k_tot: np.ndarray

    @property
    def index(self):
        return np.arange(len(self.co))


@dataclass(frozen=True, slots=True)
class FullQueryInput:
    blind: BlindQueryInput
    cum_o2: np.ndarray


CHANNELS = ("co2", "co", "r_na_tot", "r_k_tot", "cgas", "pcr")


def primitive(q):
    gas = q.co2 + q.co
    pcr = np.divide(q.co2, gas, out=np.zeros_like(gas), where=gas > .5)
    return np.column_stack((q.co2, q.co, q.r_na_tot, q.r_k_tot, gas, pcr))


def scale_parameters(x):
    lo, hi = np.percentile(x, [5, 95], axis=0)
    lo[[0, 1, 4, 5]] = 0.
    hi[5] = 1.
    width = hi - lo
    floor = np.array([1., 1., 1e-4, 1e-4, 1., 1e-4])
    return lo, np.maximum(width, floor), width < floor


def transform(q, scales=None):
    x = primitive(q)
    lo, width, floored = scale_parameters(x) if scales is None else scales
    z = (x - lo) / width
    clipped = (z < 0) | (z > 1.5)
    return np.clip(z, 0., 1.5), dict(floor=floored.tolist(), clip=clipped.mean(axis=0).tolist())


def oxygen(q):
    span = q.cum_o2[-1] - q.cum_o2[0]
    if span <= 0 or np.any(np.diff(q.cum_o2) < 0):
        return None
    return (q.cum_o2 - q.cum_o2[0]) / span


def smooth_supported(q, progress, breaks):
    """Five-per-mille progress window, evaluated only inside declared support runs.
    Without independently supplied support use raw optics. No interpolation over breaks.
    """
    arrays = [q.r_na_tot.copy(), q.r_k_tot.copy()]
    for run in np.split(q.index, np.flatnonzero(breaks) + 1):
        if len(run) < 3:
            continue
        u = progress[run]
        grid = np.linspace(u[0], u[-1], len(run))
        if grid[-1] <= grid[0]:
            continue
        width = min(len(run), max(1, round(.005 / (grid[1] - grid[0]))))
        for a in arrays:
            y = uniform_filter1d(np.interp(grid, u, a[run]), width, mode="nearest")
            a[run] = np.interp(u, grid, y)
    return BlindQueryInput(q.co2, q.co, *arrays)
