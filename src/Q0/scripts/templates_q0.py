"""Fold-local median trajectories, inverse residual variances and physical grids."""
from dataclasses import dataclass
import numpy as np
from features_q0 import primitive, scale_parameters, smooth_supported, transform, oxygen

DENSE = (1, 2, 3, 4, 6, 7, 8, 9, 10)


@dataclass
class Template:
    t: np.ndarray
    x: np.ndarray             # O2, CO2, CO, Na, K
    var: np.ndarray
    train: tuple
    scales: tuple | None
    phase: str
    duration: str


def pool(heats, target, group, kind):
    eligible = [i for i in DENSE if i != target]
    same = [i for i in eligible if heats[i].group == group]
    if kind == "same":
        eligible = same
    elif kind == "size_matched":
        # Fixed stratified/interleaved ordering, independent of measured trajectories.
        mixed = sorted(eligible, key=lambda i: (DENSE.index(i) % 4, DENSE.index(i)))
        eligible = mixed[:len(same)]
    elif kind != "all":
        raise ValueError(kind)
    assert target not in eligible
    return tuple(eligible)


def build(heats, train, phase="t_phys", duration="t_phys", grid=1., scaling="query", smooth=False):
    T = np.median([getattr(heats[a], duration)[-1] for a in train])
    t = np.linspace(0., T, int(round(T / grid)) + 1)
    u = t / T
    scales = None
    if scaling == "train":
        scales = scale_parameters(np.concatenate([primitive(heats[a].raw.blind) for a in train]))
    stack = []
    for a in train:
        h = heats[a]
        native = getattr(h, phase)
        uh = native / native[-1]
        q = h.raw.blind
        if smooth:
            q = smooth_supported(q, uh, np.diff(h.t_phys) > .75)
        x, _ = transform(q, scales)
        cols = np.column_stack((oxygen(h.raw), x[:, :4]))
        stack.append(np.column_stack([np.interp(u, uh, col) for col in cols.T]))
    stack = np.array(stack)
    median = np.median(stack, axis=0)
    var = np.mean((stack - median) ** 2, axis=(0, 1))
    return Template(t, median, var, train, scales, phase, duration)
