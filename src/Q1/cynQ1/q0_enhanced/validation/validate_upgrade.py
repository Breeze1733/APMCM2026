"""Whole-heat blocked, blind corruption tests on Q0-aligned observed spectra."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "2"
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SUITES = {"primary": (112271, (.13, .47, .91)), "confirmation": (752693, (.07, .39, .77))}
SHAPES = (("single_weak", 1, 1, .02), ("single_strong", 1, 1, .10),
          ("pair_weak", 2, 1, .02), ("block_3x5", 3, 5, .10), ("block_3x15", 3, 15, .10))


def fitter(repo, method):
    if method == "enhanced":
        sys.path.insert(0, str(ROOT))
        from model import fit_heat
        def run(x, w, t, seg):
            result = fit_heat(x, w, t, seg, repo=repo, policy="balanced")
            return result["nodes"], result["mask"].astype(bool)
        return run
    if method == "HYX":
        sys.path.insert(0, str(repo/"src/Q1/hyxQ1/scripts"))
        from reconstruct import fit_routeB_rflr_bspline
        def run(x, w, t, seg):
            obj, _, _ = fit_routeB_rflr_bspline(x, w, t, seg, rank=20, lam_t=.0001,
                                                lam_w=.03, common=False, nodal_only=True)
            return obj["reconstructed"], (obj["flags"] & 16) != 0
        return run
    sys.path.insert(0, str(repo/"src/Q1/cynQ1/scripts"))
    from reconstruct import detect, repair
    from rank_repair import fit_block_bases, apply_block_repair
    def run(x, w, t, seg):
        masks = np.zeros(x.shape, bool)
        for sid in np.unique(seg):
            rows = seg == sid
            masks[rows] = detect(x[rows]) != 0
        bundle = fit_block_bases(x, masks)
        nodes = np.zeros(x.shape, np.float32)
        for sid in np.unique(seg):
            rows = seg == sid
            local = repair(t[rows], w, x[rows], masks[rows])
            nodes[rows], _ = apply_block_repair(x[rows], masks[rows], local, bundle,
                                                start_row=np.flatnonzero(rows)[0])
        return nodes, masks
    return run


def inputs(heat, data, mapping):
    with np.load(data / f"heat{heat:02d}.npz") as d:
        x, w, seq, name = [d[k] for k in ("intensity", "wavelength", "sequence", "heat_id")]
    subset = mapping[mapping.attachment == heat].sort_values("sequence")
    assert np.array_equal(subset.sequence, seq) and (subset.heat_no == str(name)).all()
    t, seg = subset.grid_seconds.to_numpy(float), subset.segment_id.to_numpy(int)
    assert np.array_equal(np.round(2*t), subset.tick)
    return x.astype(np.float32), w, t, seg


def peaks_and_gap(x, t, seg):
    centre = x[:,2:-2]
    diff = centre-np.maximum.reduce([x[:,:-4], x[:,1:-3], x[:,3:-1], x[:,4:]])
    peaks = np.zeros_like(x, dtype=bool)
    peaks[:,2:-2] = (diff>=np.quantile(diff[diff>0],.95)) & (centre<65535)
    near = maximum_filter1d(peaks, 3, axis=1)
    connected = (np.diff(t)==.5) & (np.diff(seg)==0)
    peaks[1:-1] &= near[:-2] & near[2:] & connected[:-1,None] & connected[1:,None]
    peaks[[0,-1]] = False
    gap = np.zeros(len(t),bool)
    for i in np.flatnonzero((np.diff(seg)==0) & (np.diff(t)>.5)):
        gap |= (seg==seg[i]) & ((abs(t-t[i])<=2) | (abs(t-t[i+1])<=2))
    return peaks, gap


def inject(x, t, seg, suite, heat):
    seed, fracs = SUITES[suite]
    rng = np.random.default_rng([seed, heat])
    touched = np.zeros_like(x,dtype=bool)
    blocked = np.zeros_like(touched)
    corrupted = x.copy()
    events = []
    tt = t[seg==0]
    for f in fracs:
        c = np.argmin(abs(tt - f*tt[-1]))
        lo, hi = c-27, c+28
        assert lo>=0 and hi<=len(tt)
        q5,q95=np.quantile(x[lo:hi], [.05,.95])
        for kind,nrows,ncols,amp in SHAPES:
            allowed = [i for i in range(lo,hi-nrows+1) if np.all(np.diff(t[i:i+nrows])==.5)]
            for sign in rng.permutation(np.repeat([-1,1],6)):
                for _ in range(100000):
                    i=int(rng.choice(allowed)); j=int(rng.integers(4,x.shape[1]-ncols-3))
                    sl=np.s_[i:i+nrows,j:j+ncols]
                    old=x[sl]
                    new=np.rint(old+sign*amp*(q95-q5))
                    if (blocked[sl].any() or (old>=65535).any() or new.min()<0 or new.max()>=65535
                       or np.any(new==old)):
                        continue
                    corrupted[sl]=new
                    touched[sl]=True
                    blocked[max(0,i-2):i+nrows+2,max(0,j-5):j+ncols+5]=True
                    events.append((f,kind,sign,i,j,nrows,ncols))
                    break
                else:
                    raise RuntimeError("Cannot fit predeclared fixture.")
    return corrupted, touched, events


def run(args):
    fit = fitter(args.repo, args.method)
    mapping = pd.read_csv(args.repo/"src/Q0/hyxQ0/results/q0_half_second_row_mapping.csv")
    native, events_scored = [], []
    for h in range(1,11):
        x,w,t,seg=inputs(h,args.data,mapping)
        peaks,gap=peaks_and_gap(x,t,seg)
        z0,m0=fit(x,w,t,seg)
        sat=x==65535
        native.append(dict(heat=h,method=args.method,n=x.size,flags=m0.sum(),peak_nodes=peaks.sum(),
                           peak_flags=(peaks&m0).sum(),peak_changed=(peaks&(abs(z0-x)>.01)).sum(),
                           sat_nodes=sat.sum(),sat_changed=((abs(z0-x)>.01)&sat).sum(),
                           untouched_max_abs=np.max(abs(z0[~m0]-x[~m0]))))
        for suite in SUITES:
            y,touched,events=inject(x,t,seg,suite,h)
            z,m=fit(y,w,t,seg)
            unaffected=~touched & ~sat
            new_untouched=(unaffected & m & ~m0).sum()
            propagation=float(np.mean(abs(z[unaffected]-z0[unaffected]),dtype=np.float64))
            for evt,(f,kind,sign,i,j,hh,ww) in enumerate(events):
                sl=np.s_[i:i+hh,j:j+ww]
                err=np.asarray(z[sl],float)-x[sl]
                dirty_err=y[sl].astype(float)-x[sl]
                mm=m[sl]; before=m0[sl]
                events_scored.append(dict(heat=h,suite=suite,method=args.method,event=evt,phase=f,
                    kind=kind,sign=sign,sequence=i+1,channel=j+1,time_s=t[i],wl_nm=w[j],n=hh*ww,
                    gap_neighbor=bool(gap[i:i+hh].any()),baseline_flags=before.sum(),hits=mm.sum(),
                    new_hits=(mm & ~before).sum(),full_hit=mm.all(),sae=abs(err).sum(),sse=(err**2).sum(),
                    uncorrected_sae=abs(dirty_err).sum(),uncorrected_sse=(dirty_err**2).sum(),
                    extra_untouched_flags=new_untouched,unaffected_propagation_mae=propagation))
        print(args.method,h,flush=True)
    pd.DataFrame(native).to_csv(OUT/f"{args.method}_native.csv",index=False)
    pd.DataFrame(events_scored).to_csv(OUT/f"{args.method}_events.csv",index=False)


def summarize():
    details=pd.concat([pd.read_csv(f) for f in OUT.glob("*_events.csv")])
    identity=["heat","suite","event","kind","sequence","channel","n","sign","uncorrected_sae"]
    ref=details[details.method=="CYN"][identity].reset_index(drop=True)
    for name,part in details.groupby("method"):
        pd.testing.assert_frame_equal(ref,part[identity].reset_index(drop=True))
    metrics=["n","baseline_flags","hits","new_hits","sae","sse","uncorrected_sae","uncorrected_sse"]
    for filename,keys in [("validation_summary",["suite","kind","method"]),
                           ("validation_by_heat",["suite","kind","method","heat"]),
                           ("validation_by_sign",["suite","kind","method","sign"]),
                           ("validation_gap",["suite","kind","method","gap_neighbor"])]:
        g=details.groupby(keys)[metrics].sum()
        g["recall"]=g.hits/g.n
        g["incremental_recall"]=g.new_hits/(g.n-g.baseline_flags)
        g["mae"]=g.sae/g.n
        g["rmse"]=np.sqrt(g.sse/g.n)
        g["uncorrected_mae"]=g.uncorrected_sae/g.n
        g["uncorrected_rmse"]=np.sqrt(g.uncorrected_sse/g.n)
        g.to_csv(OUT/f"{filename}.csv")
    controls=details.groupby(["suite","method","heat"])[["extra_untouched_flags","unaffected_propagation_mae"]].first()
    controls.to_csv(OUT/"validation_propagation.csv")
    source={q.name:hashlib.sha256(q.read_bytes()).hexdigest() for q in [ROOT/"model.py",Path(__file__)]}
    (OUT/"validation_fingerprints.json").write_text(json.dumps(source,indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method",choices=["CYN","HYX","enhanced","summarize"],required=True)
    parser.add_argument("--repo",type=Path,default=Path.home()/"Desktop/APMCM2026")
    parser.add_argument("--data",type=Path,default=ROOT.parent/"B题第一问/data")
    opts=parser.parse_args()
    with threadpool_limits(limits=2):
        summarize() if opts.method=="summarize" else run(opts)
