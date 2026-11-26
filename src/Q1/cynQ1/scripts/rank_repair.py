"""Cross-fitted, bounded rank-six repair for masked flame-spectrum nodes.

Use only same-heat, wholly unmarked training frames. During validation, exclude
the full test intervals and guards from the spectral basis as well. Previously
observed ceilings can enter training as recorded optical responses. They never
serve as anchor/row-fit measurements for repair or as inferred physical peaks.
"""
import numpy as np
from scipy.linalg import eigh


def fit_block_bases(intensity, mask):
    """Fit an uncentered same-heat basis with every flagged/held-out row excluded.

    The mask is the union of naturally flagged nodes and, in validation, the
    requested held-out frames (including temporal guards).
    """
    x = np.asarray(intensity)
    mask = np.asarray(mask, dtype=bool)
    if x.ndim != 2 or x.shape != mask.shape:
        raise ValueError("Expected an intensity matrix and a matching mask")
    available = (~mask & np.isfinite(x) & (x >= 0) & (x <= 65535)).all(axis=1)
    n_train = int(available.sum())
    edges = np.array([0,len(x)])
    if n_train < 12 or x.shape[1] < 6:
        return edges,(None,)
    data = np.asarray(x[available], dtype=np.float64)
    if n_train <= data.shape[1]:
        eigen, temporal = eigh(data @ data.T, subset_by_index=[n_train-6, n_train-1])
        if eigen[0] <= max(eigen[-1] * 1e-12, 0):
            return edges,(None,)
        basis = (temporal.T @ data) / np.sqrt(eigen[:, None])
    else:
        n_wave = data.shape[1]
        eigen, spectral = eigh(data.T @ data, subset_by_index=[n_wave-6, n_wave-1])
        if eigen[0] <= max(eigen[-1] * 1e-12, 0):
            return edges,(None,)
        basis = spectral.T
    return edges,(basis,)


def apply_block_repair(observed, mask, local, bundle, start_row=0, rank_weight=0.5, diagnostics=None):
    """Use a bounded estimate only at short, two-sided, supported gaps.

    start_row is the zero-based absolute first row of observed in the heat.
    rank_weight=1 yields bounded rank-six repair, 0.5 its fixed 1:1 blend with
    local. Unmarked, clipped or poorly supported nodes retain their local value.
    Returns the result and a Boolean array identifying where rank was available.
    """
    x = np.asarray(observed)
    mask = np.asarray(mask, dtype=bool)
    out = np.asarray(local).copy()
    edges, bases = bundle
    if (x.ndim != 2 or mask.shape != x.shape or out.shape != x.shape or
            start_row < 0 or start_row+len(x) > edges[-1] or not 0 <= rank_weight <= 1):
        raise ValueError("Inconsistent shapes, absolute row origin or blend weight")
    eligible = ~mask & np.isfinite(x) & (x >= 0) & (x < 65535)
    targets = mask & (x != 65535)
    used = np.zeros_like(mask)
    for i in np.flatnonzero(targets.any(axis=1)):
        good = np.flatnonzero(eligible[i])
        if len(good) < 12 or i == 0 or i == len(x)-1:
            continue
        fold = np.searchsorted(edges[1:], start_row+i, side="right")
        basis = bases[fold]
        if basis is None:
            continue
        score, _, rank, _ = np.linalg.lstsq(basis[:, good].T, x[i, good], rcond=1e-8)
        if rank != 6:
            continue
        for j in np.flatnonzero(targets[i]):
            pos = np.searchsorted(good, j)
            if pos == 0 or pos == len(good):
                continue
            left, right = good[pos-1:pos+1]
            if right-left > 12:
                continue
            begin = max(i-4,0)
            before = np.flatnonzero(eligible[begin:i,j])
            after = np.flatnonzero(eligible[i+1:i+5,j])
            if not len(before) or not len(after):
                continue
            anchors = (x[i,left],x[i,right],x[begin+before[-1],j],x[i+1+after[0],j])
            low, high = min(anchors), max(anchors)
            prediction = float(score @ basis[:,j])
            bounded = np.clip(prediction, low, high)
            out[i,j] = np.clip((1-rank_weight)*out[i,j] + rank_weight*bounded, low, high)
            used[i,j] = True
            if diagnostics is not None:
                diagnostics[(i,j)] = (prediction, low, high, bounded)
    return out, used
