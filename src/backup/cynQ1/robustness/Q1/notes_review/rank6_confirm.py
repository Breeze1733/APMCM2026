"""Independent confirmation of fixed, bounded rank-six hole filling, including persistent peaks."""
from low_rank import basis, project_rows, OUT, ROOT, np, pd, repair, make_masks, structures, interior

FRACTIONS=(.06,.46,.96)
SEED=602611


def immediate_bounds(raw,mask):
    """Bounds from the nearest retained node along the four rays, never from hidden nodes."""
    valid=~mask
    rr,cc=np.nonzero(mask)
    low=np.full(len(rr),np.inf)
    high=np.full(len(rr),-np.inf)
    ix=lambda n: np.arange(n)
    for axis in (0,1):
        coord=ix(raw.shape[axis]).reshape((-1,1) if axis==0 else (1,-1))
        before=np.maximum.accumulate(np.where(valid,coord,-1),axis=axis)[rr,cc]
        after=np.flip(np.minimum.accumulate(np.flip(np.where(valid,coord,raw.shape[axis]),axis=axis),axis=axis),axis=axis)[rr,cc]
        for indices in (before,after):
            choose=(indices>=0)&(indices<raw.shape[axis])
            values=raw[indices[choose],cc[choose]] if axis==0 else raw[rr[choose], indices[choose]]
            low[choose]=np.minimum(low[choose],values)
            high[choose]=np.maximum(high[choose],values)
    return rr,cc,low,high


def candidates(raw,mask,t,w,v):
    observed=raw.copy()
    observed[mask]=np.nan
    local=repair(t,w,observed,mask)[mask].astype(float)
    pred=project_rows(observed,~mask,v,t)[mask]
    _,_,low,high=immediate_bounds(observed,mask)
    capped=np.clip(pred,low,high)
    return {"local":local,"raw_rank6":pred,"bounded_rank6":capped,"half_mix":.5*(local+capped)}


def peak_targets(x,eligible,rng):
    area=interior(x.shape)
    peaks,_=structures(x,eligible,area)
    candidates=np.argwhere(peaks)
    rng.shuffle(candidates)
    mask=np.zeros(x.shape,dtype=bool)
    blocked=np.zeros(x.shape,dtype=bool)
    for i,j in candidates:
        if not blocked[i,j]:
            mask[i,j]=True
            blocked[i-1:i+2,j-3:j+4]=True
    return mask


def main():
    metrics=[]
    corrections=[]
    for h in range(1,11):
        with np.load(ROOT/"data"/f"heat{h:02}.npz") as file:
            x=file["intensity"].astype(float)
            t,w=file["t"],file["wavelength"]
        with np.load(ROOT/"data"/f"surface{h:02}.npz") as file:
            real_flags=file["mask"]
        # Exclude all three query time intervals, an 8-frame halo for each, and each original marked frame.
        # On the shortest heat, the evaluation sets themselves (21 rows) are disjoint from the original
        # 20/50/80% validation (33 rows) as well as the 10/40/90% first-stage windows (41 rows).
        fit=~real_flags.any(axis=1)
        windows=[]
        for fraction in FRACTIONS:
            centre=round((len(t)-1)*fraction)
            lo,hi=centre-10,centre+11
            windows.append(slice(lo,hi))
            fit[max(lo-8,0):min(hi+8,len(t))]=False
        v,_=basis(x[fit])
        for k,(fraction,win) in enumerate(zip(FRACTIONS,windows)):
            rng=np.random.default_rng([SEED,h,k])
            raw=x[win]
            valid=(raw>=0)&(raw<65535)
            masks=list(make_masks(raw,valid,rng))[:2]
            masks.extend([("random_2pct",(rng.random(raw.shape)<.02)&valid&interior(raw.shape)),
                          ("target_persistent_peak",peak_targets(raw,valid,rng))])
            for kind,mask in masks:
                target=mask&valid
                if not target.any():
                    continue
                eligible=valid[mask]
                for name,pred in candidates(raw,mask,t[win],w,v).items():
                    diff=pred[eligible]-raw[target]
                    metrics.append(dict(heat=h,window=fraction,pattern=kind,method=name,n=len(diff),
                                        sae=abs(diff).sum(),sse=diff@diff,
                                        outside_sensor=np.sum((pred[eligible]<0)|(pred[eligible]>65535))))
        # Production diagnostic: estimated basis uses no row flagged by the original detector.
        # This is a separate whole-heat fit, not the fit used in held-out evaluations.
        fit=~real_flags.any(axis=1)
        basis_real,_=basis(x[fit])
        corrected=np.array(x,copy=True)
        corrected[real_flags]=np.nan
        ix=np.flatnonzero(~fit)
        reduced=corrected[ix]
        p=project_rows(reduced,~real_flags[ix],basis_real,t[ix])[real_flags[ix]]
        rr,cc,l,u=immediate_bounds(corrected,real_flags)
        capped=np.clip(p,l,u)
        local=repair(t,w,corrected,real_flags)[real_flags]
        for i,j,orig,pred,clip in zip(rr,cc,local,p,capped):
            corrections.append(dict(heat=h,sequence=int(i+1),channel=int(j+1),wavelength=w[j],time=t[i],
                                    recorded=x[i,j],current_local=orig,raw_rank6=pred,bounded_rank6=clip,
                                    half_mix=.5*(orig+clip)))
        print("confirm",h,flush=True)
    frame=pd.DataFrame(metrics)
    frame.to_csv(OUT/"rank6_confirm_windows.csv",index=False)
    summary=frame.groupby(["pattern","method"])[["n","sae","sse","outside_sensor"]].sum().reset_index()
    summary["mae"]=summary.sae/summary.n
    summary["rmse"]=np.sqrt(summary.sse/summary.n)
    frame_by_heat=frame.groupby(["pattern","heat","method"])[["sae","sse"]].sum()
    for metric,key in (("sae","mae"),("sse","rmse")):
        by_heat=frame_by_heat[metric].unstack("method")
        wins=by_heat.lt(by_heat.local,axis=0).groupby(level=0).sum().stack()
        summary[f"heat_{key}_wins_vs_local"]=[wins[(pattern,method)] for pattern,method in zip(summary.pattern,summary.method)]
    summary.to_csv(OUT/"rank6_confirm_summary.csv",index=False)
    pd.DataFrame(corrections).to_csv(OUT/"rank6_actual_marks.csv",index=False)
    print(summary.to_string(index=False))


if __name__=="__main__":
    main()
