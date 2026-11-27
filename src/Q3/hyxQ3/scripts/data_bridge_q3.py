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
ROOT = PROJECT.parents[2]
CACHE = ROOT / ".cache/q3-hyx"
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"
IDS = tuple(range(1, 11))
FIXTURES = {(5, 0): (618, 752), (6, 0): (1269, 1343),
            (5, 1): (0, 23), (7, 1): (18, 120)}
PROTECTED = ("Data", "src/Q0", "src/Q1", "src/Q2", "src/backup")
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


def snapshot():
    result = {}
    for directory in PROTECTED:
        for p in sorted((ROOT / directory).rglob("*")):
            if p.is_file():
                rel = p.relative_to(ROOT).as_posix()
                stat = p.stat()
                try:
                    digest = hashlib.sha256(p.read_bytes()).hexdigest()
                except PermissionError:
                    digest = "access_denied"
                result[rel] = [stat.st_size, stat.st_mtime_ns, digest]
    return result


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


def projector(h):
    sys.path.insert(0, str(ROOT / "src/Q1/scripts"))
    try:
        from causal_q3 import CausalSpectralProjector
    finally:
        sys.path.pop(0)
    prefix = f"att{h:02d}_shared_"
    with np.load(ROOT / ".cache/q1-hyx/models/q3_causal_demo_folds.npz") as z:
        model = CausalSpectralProjector.from_payload(
            {k[len(prefix):]: z[k] for k in z if k.startswith(prefix)})
    assert set(model.train_ids) == set(IDS) - {h}
    return model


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

    def target(self, h, seg, params, variant="integral"):
        s = self.segments[h, seg]
        t, gas, fit = s["t"], s["gas"], s["fit"]
        p = self.Plug(**params)
        dest = s["transport"].forward(t, p)
        if variant == "steady":
            dest = t + p.tau(fit.o2(t))
        if variant == "half_step":
            dest = dest + p.T_lag * np.log(2.)
        inside = np.isfinite(dest) & (dest >= t[0]) & (dest <= t[-1])
        ok = supported(t, dest)
        y = interpolate(t, gas, dest)
        if variant == "hold":
            y = gas[np.searchsorted(t, dest, side="right").clip(1, len(t))-1].copy()
        if variant == "spline":
            y = np.column_stack((fit.co2(dest), fit.co(dest)))
        y[~ok] = np.nan
        return dict(y=y, ok=ok, inside=inside, dest=dest, idx=s["idx"])

    def inverse(self, h, seg, params):
        s = self.segments[h, seg]
        return s["transport"].backward(s["t"], self.Plug(**params))

    def fixtures(self, params):
        counts = {}
        for (h, seg), expected in FIXTURES.items():
            target = self.target(h, seg, params[h])
            actual = int(target["ok"].sum()), len(target["ok"])
            assert actual == expected, (h, seg, actual, expected)
            counts[f"{h}/{seg}"] = actual
        return counts
