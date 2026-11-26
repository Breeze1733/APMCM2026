"""Audit rank-six concentration and validate within-heat missing-cell fits on disjoint frame sets."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import eigh

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from reconstruct import repair
from validate import CENTRES, SEED, interior, make_masks, structures, window_bounds


def basis(y):
    """Leading right singular vectors via the smaller temporal Gram matrix."""
    gram=y @ y.T
    values,u=eigh(gram,subset_by_index=(len(y)-6,len(y)-1),check_finite=False)
    return (u.T @ y) / np.sqrt(values[:,None]), values


def band_signal(data,wave):
    line=(wave>=762)&(wave<=772)
    wing=((wave>=755)&(wave<=759))|((wave>=776)&(wave<=780))
    return data[:,line].max(axis=1)/data[:,wing].mean(axis=1)


def concentration(x,w,h):
    rows=[]
    for transform,matrix in (("recorded",x),("log1p",np.log1p(x))):
        for centered in (False,True):
            offset=matrix.mean(axis=0) if centered else 0.
            y=matrix-offset
            v,values=basis(y)
            pred=(y@v.T)@v+offset
            residuals=(pred-matrix)**2
            energy=values.sum()/np.square(y).sum()
            signal=pred if transform=="recorded" else np.expm1(pred)
            full_range_error=np.sqrt(np.square(signal-x).mean())
            ratio=band_signal(signal,w)
            orig_ratio=band_signal(x,w)
            rows.append(dict(heat=h,domain=transform,centered_by_channel=centered,
                             rank6_energy=energy,global_level_r2=1-residuals.sum()/np.square(matrix-matrix.mean()).sum(),
                             across_time_r2_by_pooled_channels=1-residuals.sum()/np.square(matrix-matrix.mean(axis=0)).sum(),
                             in_sample_intensity_rmse=full_range_error,
                             k_region_ratio_corr=np.corrcoef(orig_ratio,ratio)[0,1],
                             in_sample_pred_below_zero=int(np.sum(signal<0)),
                             in_sample_pred_above_ceiling=int(np.sum(signal>65535))))
    return rows


def project_rows(observed,good,v,t):
    """Only use unmasked entries in each row; interpolate coefficient vectors for entire missing frames."""
    scores=np.zeros((len(t),len(v)))
    supported=good.any(axis=1)
    for i in np.flatnonzero(supported):
        scores[i]=np.linalg.lstsq(v[:,good[i]].T,observed[i,good[i]],rcond=None)[0]
    if not supported.all():
        for k in range(len(v)):
            scores[~supported,k]=np.interp(t[~supported],t[supported],scores[supported,k])
    return scores@v


def push(records,h,frac,kind,name,pred,raw,target,peaks):
    for label,field in (("all",target),("peaks",target & peaks)):
        e=pred[field]-raw[field]
        records.append(dict(heat=h,window=frac,pattern=kind,method=name,subset=label,n=len(e),
                            sae=np.abs(e).sum(),sse=(e*e).sum(),
                            out_of_range=int(((pred[field]<0)|(pred[field]>65535)).sum())))


def main():
    records,concentration_rows,cost=[],[],[]
    for h in range(1,11):
        with np.load(ROOT/"data"/f"heat{h:02}.npz") as file:
            x=file["intensity"].astype("float64")
            t,wave=file["t"],file["wavelength"]
        concentration_rows.extend(concentration(x,wave,h))
        windows=[window_bounds(t,frac) for frac in CENTRES]
        training=np.ones(len(t),dtype=bool)
        for win in windows:
            training[max(0,win.start-8):min(len(t),win.stop+8)]=False
        models={}
        for domain in ("recorded","log1p"):
            sample=x[training]
            if domain=="log1p":sample=np.log1p(sample)
            start=perf_counter()
            v,_=basis(sample)
            cost.append(dict(heat=h,domain=domain,n_fit_frames=training.sum(),rank=6,fit_seconds=perf_counter()-start))
            models[domain]=v
        for k,(frac,win) in enumerate(zip(CENTRES,windows)):
            raw=x[win]
            ok=np.isfinite(raw) & (raw>=0)
            eligible=ok&(raw<65535)
            peaks,_=structures(raw,eligible,interior(raw.shape))
            rng=np.random.default_rng([SEED,h,k,0])
            masks=list(make_masks(raw,eligible,rng))
            rng2=np.random.default_rng([20261126,273,h,k])
            masks.append(("random_2pct",(rng2.random(raw.shape)<.02)&eligible&interior(raw.shape)))
            for kind,mask in masks:
                target=eligible&mask
                observed=raw.copy()
                observed[mask]=np.nan
                good=~mask & ok
                local=repair(t[win],wave,observed,~good)
                push(records,h,frac,kind,"local",local,raw,target,peaks)
                for domain,v in models.items():
                    y=np.log1p(observed) if domain=="log1p" else observed
                    pred=project_rows(y,good,v,t[win])
                    if domain=="log1p":
                        pred=np.expm1(pred)
                    push(records,h,frac,kind,"rank6_"+domain,pred,raw,target,peaks)
        print("rank6",h,flush=True)
    frame=pd.DataFrame(records)
    summary=frame.groupby(["pattern","method","subset"])[["n","sae","sse","out_of_range"]].sum().reset_index()
    summary["mae"]=summary.sae/summary.n
    summary["rmse"]=np.sqrt(summary.sse/summary.n)
    for name,df in (("rank6_window_errors",frame),("rank6_summary",summary),("rank6_concentration",pd.DataFrame(concentration_rows)),("rank6_fit_cost",pd.DataFrame(cost))):
        df.to_csv(OUT/f"{name}.csv",index=False)
    print(summary[summary.subset=="all"].to_string(index=False))


if __name__=="__main__":
    main()
