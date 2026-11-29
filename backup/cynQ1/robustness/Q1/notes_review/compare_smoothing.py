"""Compare bilinear interpolation, tensor cubic interpolation and nodal roughness penalties.

Run from any directory with Python, NumPy and SciPy; reads the original heatNN arrays.
All scoring sites lie inside each heat's recorded physical coordinate rectangle.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import csv
from itertools import product
from pathlib import Path

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.linalg import solveh_banded
from scipy.ndimage import maximum_filter1d
from scipy.sparse import diags

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
LAMBDAS = list(product((0., .03, .3, 3.), (0., .03, .3, 3.)))
FRACTIONS = (.35, .73)
CASES = {"wavelength": (1, 2), "time": (2, 1), "both": (2, 2)}


def roughness(axis):
    """D gives relative change of physical slope, normalized to the median retained spacing."""
    d = np.diff(axis)
    scale = 2 * np.median(d)**2 / (d[:-1] + d[1:])
    operator = diags((scale / d[:-1], -scale*(1/d[:-1]+1/d[1:]), scale/d[1:]),
                     (0,1,2), shape=(len(axis)-2,len(axis)),format="csc")
    return (operator.T @ operator).tocsc()


class NodalPenalty:
    """Fit observed knot values with additive banded second-difference penalties."""
    def __init__(self, t, w, values):
        self.values = values
        self.ev, self.Q = np.linalg.eigh(roughness(t).toarray())
        self.ev = np.maximum(self.ev,0.)
        self.rotated = self.Q.T @ values
        rw = roughness(w)
        self.bands = np.zeros((3,len(w)))
        for k in range(3):
            self.bands[k,:len(w)-k] = rw.diagonal(-k)

    def fit(self, lt, lw):
        if lt == 0 and lw == 0:
            return self.values
        if lw == 0:
            return self.Q @ (self.rotated / (1+lt*self.ev[:,None]))
        if lt == 0:
            bands = self.bands * lw
            bands[0] += 1
            return solveh_banded(bands,self.values.T,lower=True,check_finite=False).T
        rotated = np.empty_like(self.rotated)
        for i,eig in enumerate(self.ev):
            bands = self.bands * lw
            bands[0] += 1+lt*eig
            rotated[i] = solveh_banded(bands,self.rotated[i],lower=True,check_finite=False)
        return self.Q @ rotated


def interpolate(kt, kw, z, t, w, order):
    if len(kw)!=len(w):
        z = make_interp_spline(kw,z,k=order,axis=1)(w)
    if len(kt)!=len(t):
        z = make_interp_spline(kt,z,k=order,axis=0)(t)
    return z


def brackets(n, retained):
    j = np.arange(n)
    return (retained[np.maximum(0,np.searchsorted(retained,j,side="right")-1)],
            retained[np.minimum(len(retained)-1,np.searchsorted(retained,j,side="left"))])


def make_case(t,w,y,sampling):
    a,b = sampling
    ir, jc = np.arange(0,len(t),a), np.arange(0,len(w),b)
    ref = np.ones(y.shape, dtype=bool)
    ref[np.ix_(ir,jc)] = False
    # Exclude the same four outer native rows and columns for every candidate.
    # Apply the same region to all procedures, including the bilinear baseline.
    ref[:4] = ref[-4:] = False
    ref[:,:4] = ref[:,-4:] = False
    mask = ref & (y < 65535) & np.isfinite(y)
    i0,i1 = brackets(len(t),ir)
    j0,j1 = brackets(len(w),jc)
    corners = [y[np.ix_(i,j)][mask] for i in (i0,i1) for j in (j0,j1)]
    return ir,jc,mask,np.min(corners,axis=0),np.max(corners,axis=0)


def run_window(t,w,y,h,frac):
    rows = []
    for case,sampling in CASES.items():
        ir,jc,mask,lo,hi = make_case(t,w,y,sampling)
        knots = y[np.ix_(ir,jc)]
        fit = NodalPenalty(t[ir],w[jc],knots)
        methods = [("bilinear",0.,0.,1)]+[("cubic",lt,lw,3) for lt,lw in LAMBDAS]
        for label,lt,lw,order in methods:
            z = fit.fit(lt,lw)
            pred = interpolate(t[ir],w[jc],z,t,w,order)[mask]
            error = pred - y[mask]
            outward = np.maximum.reduce((lo-pred,pred-hi,np.zeros_like(pred)))
            rows.append(dict(heat=h,window=frac,case=case,method=label,lambda_time=lt,
                             lambda_wave=lw,n=len(error),sae=abs(error).sum(),sse=error @ error,
                             over=int((outward>1e-5).sum()),max_over=float(outward.max()),
                             range_viol=int(((pred < -1e-5)|(pred>65535+1e-5)).sum())))
    return rows


def aggregate(rows):
    n=sum(r["n"] for r in rows)
    return dict(n=n,mae=sum(r["sae"] for r in rows)/n,rmse=np.sqrt(sum(r["sse"] for r in rows)/n),
                over=sum(r["over"] for r in rows),max_over=max(r["max_over"] for r in rows),
                range_viol=sum(r["range_viol"] for r in rows))


def line_strength(y):
    """Contrast against the mean of +/-4 channel shoulders at a common physical channel."""
    out = np.zeros_like(y)
    out[:,4:-4] = y[:,4:-4]-.5*(y[:,:-8]+y[:,8:])
    return out


def peak_diagnostic(t,w,y,lt,lw):
    """Full-resolution output at native nodes; exclude suspected saturation from peak references."""
    z = NodalPenalty(t,w,y).fit(lt,lw)
    raw = line_strength(y)
    loc = (y == maximum_filter1d(y,5,axis=1,mode="nearest")) & (raw>0) & (y<65535)
    loc[:,:4] = loc[:,-4:] = False
    good = np.zeros_like(loc)
    if loc.any():
        loc &= raw >= np.quantile(raw[loc],.90)
        near = maximum_filter1d(loc,3,axis=1)
        good[1:-1] = loc[1:-1] & near[:-2] & near[2:]
    good[:4] = good[-4:] = False
    good[:,:8] = good[:,-8:] = False
    fixed = line_strength(z)
    return dict(peak_n=int(good.sum()),peak_raw_sum=raw[good].sum(),peak_fit_sum=fixed[good].sum(),
                obs_n=int(y.size),obs_abs_chg=abs(z-y).sum(),obs_max_chg=abs(z-y).max())


def write(path,rows):
    with (OUT/path).open("w",newline="",encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def corner_clip_check(windows,choices):
    # Apply projections after fixing each fold's selected parameters. Never retune on the test heat.
    trials = []
    for choice in choices:
        if choice["case"] != "both":
            continue
        h, lt, lw = (choice[key] for key in ("heat","lambda_time","lambda_wave"))
        for frac in FRACTIONS:
            t,w,y = windows[h,frac]
            ir,jc,mask,lo,hi = make_case(t,w,y,CASES["both"])
            fitted = NodalPenalty(t[ir],w[jc],y[np.ix_(ir,jc)]).fit(lt,lw)
            full = interpolate(t[ir],w[jc],fitted,t,w,3)
            pred = full[mask]
            # Compare two one-sided limits of cellwise clipping on internal temporal
            # and spectral grid edges. Other coordinate is a withheld midpoint.
            edges, discontinuities, seam_max = 0, 0, 0.
            for along_row in (True,False):
                yy, zz, mm = (y,full,mask) if along_row else (y.T,full.T,mask.T)
                a,b = np.where(mm)
                shared = (a%2==0) & (b%2==1)
                a,b = a[shared],b[shared]
                side = []
                for neighbor in (a-2,a+2):
                    four = np.array([yy[a,b-1],yy[a,b+1],yy[neighbor,b-1],yy[neighbor,b+1]])
                    side.append(np.clip(zz[a,b],four.min(axis=0),four.max(axis=0)))
                diff=np.abs(side[0]-side[1])
                edges+=len(diff)
                discontinuities+=int((diff>1e-5).sum())
                seam_max=max(seam_max,float(diff.max()))
            linear=interpolate(t[ir],w[jc],y[np.ix_(ir,jc)],t,w,1)[mask]
            for name,q in (("bilinear",linear),("selected_raw",pred),
                           ("selected_range_clip",np.clip(pred,0,65535)),
                           ("selected_corner_clip",np.clip(pred,lo,hi))):
                err=q-y[mask]
                outside=np.maximum.reduce((lo-q,q-hi,np.zeros_like(q)))
                trials.append(dict(heat=h,variant=name,n=len(err),sae=np.abs(err).sum(),sse=err@err,
                                   over=int((outside>1e-5).sum()),max_over=outside.max(),
                                   range_viol=int(((q < -1e-5)|(q>65535+1e-5)).sum()),
                                   edges=edges,discontinuous=discontinuities if name=="selected_corner_clip" else 0,
                                   max_seam=seam_max if name=="selected_corner_clip" else 0.))
    out=[]
    for heat in [*range(1,11),"ALL"]:
        group=[r for r in trials if heat=="ALL" or r["heat"]==heat]
        for name in ("bilinear","selected_raw","selected_range_clip","selected_corner_clip"):
            sub=[r for r in group if r["variant"]==name]
            gains=sum(aggregate([r for r in sub if r["heat"]==h])["mae"] <
                      aggregate([r for r in group if r["variant"]=="bilinear" and r["heat"]==h])["mae"]-1e-8
                      for h in sorted({r["heat"] for r in sub}))
            out.append(dict(heat=heat,variant=name,**aggregate(sub),heat_mae_wins=gains,
                            edges=sum(r["edges"] for r in sub),
                            discontinuous=sum(r["discontinuous"] for r in sub),
                            max_seam=max(r["max_seam"] for r in sub)))
    write("smoothing_clip_diagnostic.csv",out)


def main():
    rows, windows = [], {}
    for h in range(1,11):
        with np.load(ROOT/"data"/f"heat{h:02d}.npz") as f:
            tt,w,x = f["t"],f["wavelength"],f["intensity"]
            for frac in FRACTIONS:
                i = round((len(tt)-1)*frac)
                t,y = tt[i-12:i+13], x[i-12:i+13].astype(float)
                assert np.isfinite(y).all() and y.min() >= 0
                windows[h,frac] = t,w,y
                rows.extend(run_window(t,w,y,h,frac))
        print("checked",h,flush=True)
    write("smoothing_window_metrics.csv",rows)
    chosen, transfer, diag = [], [], []
    for held in range(1,11):
        for case in CASES:
            # The tested heat contributes nothing to selection; tie-break toward the smaller penalty.
            train = [r for r in rows if r["case"]==case and r["heat"]!=held and r["method"]=="cubic"]
            def loss(pair):
                return aggregate([r for r in train if (r["lambda_time"],r["lambda_wave"])==pair])["mae"]
            lt,lw = min(LAMBDAS,key=lambda pair:(loss(pair),sum(pair),pair))
            chosen.append(dict(heat=held,case=case,lambda_time=lt,lambda_wave=lw,train_mae=loss((lt,lw))))
            for label,method,pt,pw in (("bilinear","bilinear",0.,0.),("cubic_interpolation","cubic",0.,0.),
                                       ("selected_cubic","cubic",lt,lw)):
                sub = [r for r in rows if r["heat"]==held and r["case"]==case and r["method"]==method and
                       (r["lambda_time"],r["lambda_wave"])==(pt,pw)]
                for r in sub:
                    transfer.append(dict(r,variant=label))
                if case=="both":
                    for frac in FRACTIONS:
                        t,w,y=windows[held,frac]
                        diag.append(dict(heat=held,window=frac,method=label,lambda_time=pt,lambda_wave=pw,
                                         **peak_diagnostic(t,w,y,pt,pw)))
    write("smoothing_choices.csv",chosen)
    corner_clip_check(windows,chosen)
    write("smoothing_peak_checks.csv",diag)
    out=[]
    for case in CASES:
        for variant in ("bilinear","cubic_interpolation","selected_cubic"):
            sub=[r for r in transfer if r["case"]==case and r["variant"]==variant]
            base=[r for r in transfer if r["case"]==case and r["variant"]=="bilinear"]
            gains=sum(aggregate([r for r in sub if r["heat"]==h])["mae"] <
                      aggregate([r for r in base if r["heat"]==h])["mae"]-1e-8 for h in range(1,11))
            out.append(dict(case=case,variant=variant,**aggregate(sub),heat_mae_wins=gains))
    write("smoothing_summary.csv",out)
    for r in out:
        print(r,flush=True)


if __name__=="__main__":
    main()
