"""Evaluator-only scoring in native elapsed seconds. No scoring metadata enters a fit."""
import numpy as np

THRESHOLDS=(3,4,6,10)
WINDOWS=(5,10,20)


def labels(case):
    k,t=case.keep,case.heat.t_phys
    a,b=k[:-1],k[1:]
    removed=b>a+1
    # Injected missing exposure: from first removed sample to next retained sample.
    duration=t[b]-t[a+1]
    injected=np.column_stack((a[removed],b[removed],duration[removed]))
    existing=np.empty((0,3))
    if case.heat.id<100:
        upd=np.r_[0,1+np.flatnonzero(np.diff(case.heat.raw.cum_o2)>0)]
        l,r=upd[:-1],upd[1:]
        excess=t[r]-t[l]-.5*(r-l)
        active=(l>=k[0])&(r<=k[-1])&(excess>0)
        existing=np.column_stack((l[active],r[active],excess[active]))
    return injected,existing


def prepare(case):
    k,tt=case.keep,case.truth
    injections,existing=labels(case)
    native=case.heat.t_phys
    events={}
    for tag,table in [("inj",injections),("native",existing)]:
        for th in THRESHOLDS:
            picked=table[table[:,2]>=th]
            bounds=picked[:,:2].astype(int)
            events[tag,th]=(bounds,native[bounds],picked[:,2])
    windows={}
    for width in WINDOWS:
        centers=np.arange(tt[0],tt[-1]-width+1e-8,width)
        a=np.searchsorted(tt,centers,side="right")-1
        b=np.minimum(len(tt)-1,np.searchsorted(tt,centers+width))
        # Deduplicate overlapping brackets through interpolation at disjoint bin ends.
        grid=np.r_[centers,centers[-1]+width] if len(centers) else np.array([])
        supported=(tt[b]-tt[a]<=2*width)
        windows[width]=(grid,supported)
    return events,windows


def match_events(bounds,physical,duration,pred,pp,pd,tol=2.):
    """Ordered maximum-cardinality matching within midpoint tolerance (seconds)."""
    true_mid=physical.mean(axis=1)
    pred_mid=pp.mean(axis=1)
    i=j=0
    pairs=[]
    while i<len(true_mid) and j<len(pred_mid):
        delta=pred_mid[j]-true_mid[i]
        if delta < -tol:
            j+=1
        elif delta > tol:
            i+=1
        else:
            pairs.append((i,j))
            i+=1
            j+=1
    hit=len(pairs)
    exact=overlap=mae=covered=0.
    for i,j in pairs:
        exact+=int(np.array_equal(bounds[i],pred[j]))
        intersect=max(0.,min(physical[i,1],pp[j,1])-max(physical[i,0],pp[j,0]))
        overlap+=intersect/(max(physical[i,1],pp[j,1])-min(physical[i,0],pp[j,0]))
        mae+=abs(duration[i]-pd[j])
        covered+=min(duration[i],pd[j])
    return dict(tp=hit,fp=len(pred)-hit,fn=len(bounds)-hit,exact=int(exact),
                f1=2*hit/(len(pred)+len(bounds)) if len(pred)+len(bounds) else 1.,
                duration_mae=mae/hit if hit else None,iou=overlap/hit if hit else None,
                missed_s=duration.sum()-covered)


def distort(path,tt,windows):
    stats={}
    for w,(grid,ok) in windows.items():
        span=np.diff(np.interp(grid,tt,path))
        s=span[ok]/w
        # Disjoint equal-duration truth bins have equal exposure weights.
        longest=run=0
        for collapsed in (ok & (span<.25*w)):
            run=run+1 if collapsed else 0
            longest=max(longest,run)
        logs=np.abs(np.log(np.maximum(s,1e-9)))
        stat=dict(under=(s<.25).mean() if len(s) else None,
                  over=(s>4).mean() if len(s) else None,
                  log50=np.median(logs) if len(s) else None,
                  log95=np.percentile(logs,95) if len(s) else None,
                  longest_s=longest*w,unsupported=int((~ok).sum()))
        stats.update({f"w{w}_{key}":value for key,value in stat.items()})
    return stats


def score(case,fit,prepared):
    if fit.path is None:
        return {}
    k,tt,te=case.keep,case.truth,fit.path
    if te.shape!=tt.shape or not np.isfinite(te).all() or np.any(np.diff(te)<-1e-9):
        raise ValueError(f"Invalid exported path: {case.key}")
    err=te-tt
    true_span=tt[-1]-tt[0]
    rel=(te-te[0])*true_span/max(te[-1]-te[0],1e-9)-(tt-tt[0])
    events,windows=prepared
    result=dict(rmse_abs=float(np.sqrt(np.mean(err**2))),
                rmse_elapsed=float(np.sqrt(np.trapezoid(err**2,tt)/true_span)),
                rmse_rel=float(np.sqrt(np.mean(rel**2))),start_error_s=err[0],
                end_error_s=err[-1],span_error_s=te[-1]-te[0]-true_span)
    post=distort(te,tt,windows)
    pre=post if fit.raw is None else distort(fit.raw,tt,windows)
    result.update(post)
    result.update({"pre_"+key:val for key,val in pre.items()})
    grid,ok=windows[20]
    # Difference in inferred vs true excess over native nominal acquisition time
    # in a truth window. Use all complete bins, including blackout-spanning bins.
    nominal=.5*np.interp(grid,tt,np.arange(len(tt)))
    est_missing=np.maximum(0.,np.diff(np.interp(grid,tt,te)-nominal))
    true_missing=np.maximum(0.,np.diff(grid-nominal))
    result["window20_missing_mae"]=np.mean(abs(est_missing-true_missing)) if len(true_missing) else None
    excess=np.maximum(0.,np.diff(te)-.5)
    for th in THRESHOLDS:
        inds=np.flatnonzero(excess>=th)
        edges=np.column_stack((k[inds],k[inds+1]))
        times=np.column_stack((tt[inds],tt[inds+1]))
        for tag in ("inj","native"):
            metrics=match_events(*events[tag,th],edges,times,excess[inds])
            result.update({f"{tag}{th}_{key}":val for key,val in metrics.items()})
    return result


def landmark_indices(x):
    """Ordered early CO2/Na maximum and late CO/K minimum; flat windows unscorable."""
    u=np.linspace(0,1,len(x))
    points=[]
    for d,lo,hi,sign in [(0,.06,.35,1),(1,.65,.97,-1)]:
        ix=np.flatnonzero((u>=lo)&(u<=hi))
        if not len(ix) or np.ptp(x[ix,d])<1e-8:
            points.append(None)
        else:
            points.append(int(ix[np.argmax(sign*x[ix,d])]))
    return points


def landmarks(q,tpl,fits):
    from features_q0 import transform
    x,_=transform(q,tpl.scales)
    result={}
    for name,cols in [("Gas_DTW",slice(2,4)),("Opt_DTW",slice(0,2))]:
        ref=tpl.x[:,1+cols.start:1+cols.stop]
        ri=landmark_indices(ref)
        qi=landmark_indices(x[:,cols])
        comp={}
        for label in [name,"B0_RowLinear",name+"_permuted"]:
            path=fits[label].path
            errors=[abs(float(path[j]-tpl.t[k])) if j is not None and k is not None and path is not None else None
                    for j,k in zip(qi,ri)]
            comp[label]=dict(error_s=errors,mae_s=np.mean([e for e in errors if e is not None])
                             if any(e is not None for e in errors) else None)
        result[name]=dict(query_indices=qi,reference_indices=ri,comparison=comp)
    return result


def paired(metrics,method,baseline):
    a=metrics[metrics.method==method].set_index("heat")
    b=metrics[metrics.method==baseline].set_index("heat")
    pair=a[["rmse_abs","window20_missing_mae"]].join(
        b[["rmse_abs","window20_missing_mae"]],lsuffix="_a",rsuffix="_b",how="inner").dropna()
    delta=pair.rmse_abs_b-pair.rmse_abs_a
    gain=delta.mean()/max(pair.rmse_abs_b.mean(),1e-9) if len(pair) else None
    window=bool(len(pair) and pair.window20_missing_mae_a.mean()<pair.window20_missing_mae_b.mean())
    return dict(n=len(pair),wins=int((delta>0).sum()),gain=gain,window_improves=window,
                delta_s_by_heat={int(k):v for k,v in delta.items()},
                passed=bool(len(pair)==9 and (delta>0).sum()>=7 and gain>=.15 and window))
