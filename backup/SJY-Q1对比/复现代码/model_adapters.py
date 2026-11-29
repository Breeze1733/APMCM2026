"""Read-only adapters to the frozen Q1 implementations. Sequence numbers are one-based."""
from pathlib import Path
import importlib.util
import sys

import numpy as np
from scipy.interpolate import RectBivariateSpline


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SNAP = ROOT / "队伍仓库拉取记录/2026-11-26_main_0ff045f/src/Q1"
HYX_DIR = SNAP / "hyxQ1/scripts"
CYN_DIR = SNAP / "cynQ1/scripts"
sys.path[:0] = [str(HYX_DIR), str(CYN_DIR)]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


reader = _load("q1_hyx_reader", HYX_DIR / "data_io.py")
ours = _load("q1_own_reconstruction", ROOT / "Q1/q1/reconstruction.py")
cyn = _load("q1_cyn_reconstruction", CYN_DIR / "reconstruct.py")
hyx = _load("q1_hyx_reconstruction", HYX_DIR / "reconstruct.py")


def load_heat(h):
    """Parse the actual local workbook. Do not populate the teammates' caches."""
    filename = reader.list_attachments()[h].name
    heat = reader.parse_xlsb_heat(ROOT / "2026 APMCM Problem B/Data" / filename)
    return heat.intensity.astype(np.float64), heat.sequence, heat.wavelengths


def segment_ids(h, seq):
    start = {5: 753, 7: 1436}.get(h, np.inf)
    return (np.asarray(seq) >= start).astype(np.int32)


def fit(h, X, seq, wave, method, *, query_seq=None, query_wave=None):
    """Fit only X; optionally evaluate its surface on a physical Cartesian grid.

    The mask always refers to fitted nodes. The local detectors and CYN basis
    are originally fitted on whole heats. Segment boundaries limit the
    evaluation domain. HYX also fits its temporal coefficients by segment.
    """
    seq, wave = np.asarray(seq), np.asarray(wave)
    t = .5 * (seq - 1)
    x = np.asarray(X, dtype=np.float64)
    if x.shape != (len(seq), len(wave)) or np.any(np.diff(seq) <= 0) or np.any(np.diff(wave) <= 0):
        raise ValueError("Input must be on a strictly increasing rectangular grid.")
    seg = segment_ids(h, seq)
    segments = [slice(ids[0], ids[-1]+1) for s in np.unique(seg)
                for ids in [np.flatnonzero(seg == s)]]
    mask = np.zeros(x.shape, bool)
    if method == "HYX":
        m, _, _ = hyx.fit_routeB_rflr_bspline(x, wave, t, seg, rank=20, lam_t=.0001,
                                              lam_w=.03, common=False, nodal_only=False)
        nodes, mask = m["reconstructed"], (m["flags"] & 16) != 0
    elif method == "本组":
        nodes = x.copy()
        mask = ours.detect_outliers(t, wave, x)
        if mask.any():
            nodes = ours.repair_missing(t, wave, np.where(mask, np.nan, x))
    elif method == "CYN":
        nodes = x.astype(np.float32)
        mask = cyn.detect(x) != 0
        if mask.any():
            basis = cyn.fit_block_bases(x, mask)
            local = cyn.repair(t, wave, x, mask)
            nodes, _ = cyn.apply_block_repair(x, mask, local, basis)
    elif method == "B0":
        nodes = x
    else:
        raise ValueError(f"Unknown method {method}")
    if query_seq is None and query_wave is None:
        return nodes, mask
    qseq = seq if query_seq is None else np.asarray(query_seq)
    qw = wave if query_wave is None else np.asarray(query_wave)
    qt, qseg = .5 * (qseq-1), segment_ids(h, qseq)
    if qw[0] < wave[0] or qw[-1] > wave[-1] or np.any(np.diff(qw) <= 0) or np.any(np.diff(qseq) <= 0):
        raise ValueError("Queries must be on increasing in-domain coordinates.")
    out = np.full((len(qseq), len(qw)), np.nan)
    for sl in segments:
        s = seg[sl.start]
        ids = qseg == s
        if not ids.any():
            continue
        if qt[ids].min() < t[sl][0] or qt[ids].max() > t[sl][-1]:
            raise ValueError("Query in segment gap or outside measured time.")
        if method == "HYX":
            out[ids] = hyx.evaluate_routeB(m, qt[ids], qw, s)
        else:
            # kx=ky=1, s=0 is the tensor product of the same linear hats as
            # both archived point-query functions, evaluated on a grid.
            linear = RectBivariateSpline(t[sl], wave, nodes[sl], kx=1, ky=1, s=0)
            out[ids] = linear(qt[ids], qw)
    if not np.isfinite(out).all():
        raise ValueError("Incomplete or nonfinite evaluation.")
    return out, mask
