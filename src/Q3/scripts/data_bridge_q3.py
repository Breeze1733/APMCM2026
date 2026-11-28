import sys

sys.dont_write_bytecode = True

import hashlib

import io

import json

import subprocess

from pathlib import Path

import numpy as np

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]

ROOT = PROJECT.parents[1]

IDS = tuple(range(1, 11))

LINEAGE = {}

def upstream(path):
    try:
        data = (ROOT / path).read_bytes()
        origin = "working_tree"
    except PermissionError:
        # Some Windows checkouts lock these result files. Use the indexed object
        # only when Git reports no working-tree difference for this exact path.
        subprocess.run(["git", "diff", "--quiet", "--", path], cwd=ROOT, check=True)
        data = subprocess.check_output(["git", "show", ":" + path], cwd=ROOT)
        origin = "git_index_after_clean_diff"
    LINEAGE[path] = dict(origin=origin, sha256=hashlib.sha256(data).hexdigest())
    return data

def raw_streams():
    streams = {}
    for h in IDS:
        path, = (ROOT / ".cache/q1-hyx/raw").glob(f"att{h:02d}_*.npz")
        with np.load(path, allow_pickle=False) as z:
            streams[h] = dict(wl=z["wavelengths"], frames=z["intensity"],
                              oxygen=z["cum_o2"], gas=np.column_stack((z["co2"], z["co"])),
                              sequence=z["sequence"], group=path.stem.split("_")[1][:2])
    return streams

def load_contracts():
    q1 = json.loads(upstream("src/Q1/results/q1_q3_handoff.json"))
    assert q1["timebase_lineage"]["offline_only"]
    assert q1["common_wl_range_nm"] == [340.535, 1023.303]
    mapping=upstream("src/Q0/results/q0_half_second_row_mapping.csv")
    assert hashlib.sha256(mapping).hexdigest()==q1["timebase_lineage"]["q0_half_second_sha256"]
    q2 = json.loads(upstream("src/Q2/results/q2_q3_handoff.json"))
    return {r["att"]: r["fold_D1_plug"] for r in q2["heats"]}

def supported(t, q):
    right = np.searchsorted(t, q).clip(0, len(t)-1)
    left = (right-1).clip(0)
    inside = np.isfinite(q) & (q >= t[0]) & (q <= t[-1])
    exact = np.minimum(abs(q-t[right]), abs(q-t[left])) <= 1e-9
    return inside & (exact | (t[right]-t[left] <= 2.5))

def interpolate(t, y, q):
    return np.column_stack([np.interp(q, t, col, left=np.nan, right=np.nan) for col in y.T])

class OfflineAlignment:
    def __init__(self, streams):
        sys.path.insert(0, str(ROOT / "src/Q2/scripts"))
        try:
            from reconstruct_q2 import fit_segment_r1
            from data_io_q2 import make_grid_segment
            from delay_q2 import Transport, Plug
        finally:
            sys.path.pop(0)
        self.Plug = Plug
        rows = pd.read_csv(io.BytesIO(upstream("src/Q0/results/q0_half_second_row_mapping.csv")))
        curves = pd.read_csv(io.BytesIO(upstream("src/Q2/results/curves.csv")))
        self.segments = {}
        for (h, seg), r in rows.groupby(["attachment", "segment_id"]):
            raw = streams[h]
            idx = np.searchsorted(raw["sequence"], r.sequence)
            assert np.array_equal(raw["sequence"][idx], r.sequence)
            t = r.grid_seconds.to_numpy()
            gas = raw["gas"][idx]
            assert np.allclose(gas, r[["co2", "co"]])
            s = make_grid_segment(raw["oxygen"][idx], *gas.T, ticks=r.tick)
            assert np.array_equal(s.t, t)
            fit = fit_segment_r1(s)
            curve = curves[(curves.att == h) & (curves.segment_id == seg)]
            assert np.allclose(fit.o2(curve.t_s), curve.q_O2, atol=2e-5)
            self.segments[h, seg] = dict(idx=idx, t=t, gas=gas, fit=fit, transport=Transport(fit.o2),
                                          curve=curve, volume=raw["oxygen"][idx])
        for h in IDS:
            assert np.array_equal(np.concatenate([s["idx"] for (i,_),s in self.segments.items() if i==h]),
                                  np.arange(len(streams[h]["sequence"])))

    def target(self, h, seg, params):
        s = self.segments[h, seg]
        t, gas, fit = s["t"], s["gas"], s["fit"]
        p = self.Plug(**params)
        dest = s["transport"].forward(t, p)
        inside = np.isfinite(dest) & (dest >= t[0]) & (dest <= t[-1])
        ok = supported(t, dest)
        y = interpolate(t, gas, dest)
        y[~ok] = np.nan
        return dict(y=y, ok=ok, inside=inside, dest=dest, idx=s["idx"])

