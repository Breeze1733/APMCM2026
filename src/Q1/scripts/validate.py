"""Paired, seeded reconstruction experiments and physical fidelity checks."""
from dataclasses import replace
import numpy as np
from numba import njit
from scipy.ndimage import maximum_filter1d, minimum_filter
from anomalies import HARD_COLUMNS, estimate_working_noise_scale
from reconstruct import (fit_routeA_tensor_bspline, fit_routeB_rflr_bspline, scale, longest,
                         COMMON, project_scores, temporal, grid, evaluate_routeB)
from causal_q3 import CausalSpectralProjector


def errors(truth,pred,s0,g):
    d = pred-truth
    return dict(n=len(d),rmse=float(np.sqrt(np.mean(d*d))),
                rmse_over_sigma=float(np.sqrt(np.mean((d/scale(truth,s0,g))**2))),
                medre_pct=float(100*np.median(abs(d)/np.maximum(abs(truth),1.))),
                rel_l2=float(np.linalg.norm(d)/max(np.linalg.norm(truth),1.)))


def fixture(h, varied=False, seed_base=None):
    """Common paired mid-blow window. Labels used only to stage/score corruption."""
    if seed_base is None:
        seed_base = 20271126 if varied else 20261126
    seed = seed_base+h.att_idx
    rng = np.random.default_rng(seed)
    start = min(len(h.sequence)//3,int(np.sum(h.segment_id==0))-240)
    sl = slice(start,start+240)
    truth = h.intensity[sl].astype(float)
    t = h.t_phys[sl]
    seg = h.segment_id[sl]
    eligible = (truth<65535)
    eligible[:,[0,1]] = False
    if h.heat_no.startswith("6C"):
        eligible[:,[118,1150,2046]] = False
    else:
        eligible[:,[1412]] = False
    data = truth.copy()
    limits = np.full(len(data),65535.)
    plateau = np.zeros(data.shape,bool)
    # Invert the native row's order statistics to make the longest contiguous
    # ADC plateau match measured natural widths. Both routes see the same limit.
    candidates = np.flatnonzero(np.all(truth<65535,axis=1))
    bright = candidates[np.argsort(truth[candidates].mean(1))[-30:]]
    injected = []
    for row,width in zip(rng.choice(bright,3,replace=False),(93,629,915)):
        lo,hi = np.min(truth[row]),np.max(truth[row])
        for _ in range(20):
            mid = (hi+lo)*.5
            if longest(truth[row]>=mid)>=width:
                lo=mid
            else:
                hi=mid
        limits[row] = lo
        plateau[row] = truth[row]>=lo
        data[row,plateau[row]] = lo
        injected.append(dict(frame_idx=start+int(row),threshold=float(lo),target_width=width,
                             actual_run=longest(plateau[row])))
    eligible[limits<65535] = False
    blocks = []
    block = np.zeros_like(eligible)
    while len(blocks)<20:
        height,width,offset = 3,15,18000.
        if varied:
            height,width = rng.integers(2,6),rng.integers(7,32)
            offset = rng.uniform(3000,18000) * (-1 if len(blocks)%2 else 1)
        i,j = rng.integers([0,3],[len(t)-height+1,truth.shape[1]-width-1])
        s = (slice(i,i+height),slice(j,j+width))
        safe = (truth[s].min()+offset>0 and truth[s].max()+offset<65535
                if varied else truth[s].max()<47000)
        if eligible[s].all() and not block[s].any() and safe:
            blocks.append(s)
            block[s] = True
            data[s] += offset
    eligible &= ~block
    priority = rng.random(data.shape)
    isolated = eligible & (minimum_filter(priority,3)==priority)
    idx = rng.choice(np.flatnonzero(isolated),int(.005*data.size),replace=False)
    spikes = np.zeros_like(block)
    spikes.flat[idx] = True
    eligible &= ~spikes
    hold = np.zeros_like(block)
    hold.flat[rng.choice(np.flatnonzero(eligible),int(.03*eligible.sum()),replace=False)] = True
    # Estimate a shared scoring scale without access to any validation target.
    s0,g,_ = estimate_working_noise_scale(truth,eligible & ~hold)
    delta = rng.uniform(8.,25.,len(idx))*scale(data.flat[idx],s0,g)
    sign = rng.choice([-1,1],len(idx))
    sign[data.flat[idx]-delta<=0] = 1
    sign[data.flat[idx]+delta>=65535] = -1
    data.flat[idx] += sign*delta
    data[hold] = np.nan
    return dict(truth=truth,data=data,t=t,seg=seg,limits=limits,s0=s0,g=g,start=start,
                hold=hold,spikes=spikes,block=block,blocks=blocks,plateau=plateau,
                injected=injected,seed=seed)


def benchmark(h,f,route,known=False,rank=20,irls=False,lam_t=.0005,comparison=None,repair_patches=True):
    y = f["data"].copy()
    if known:
        y[f["spikes"]|f["block"]] = np.nan
    args = (y,h.wavelengths,f["t"],f["seg"])
    kwargs = dict(ceiling=f["limits"],common=False)
    if route=="B":
        m,_,state = fit_routeB_rflr_bspline(*args,rank=rank,lam_t=lam_t,nodal_only=True,
                                            repair_patches=repair_patches,**kwargs)
        if comparison is not None:
            results = {}
            for lam in comparison:
                temporal(m,state["scores"],f["t"],f["seg"],lam,"B")
                m["reconstructed"] = grid(m,"B",h.wavelengths)
                results[lam] = fixture_scores(f,m,y,known)
            return results
    else:
        m,_ = fit_routeA_tensor_bspline(*args,irls=irls,**kwargs)
    return fixture_scores(f,m,y,known)


def fixture_scores(f,m,y,known):
    pred,truth = m["reconstructed"],f["truth"]
    def score(mask):
        return errors(truth[mask].ravel(),pred[mask].ravel(),f["s0"],f["g"])
    report = {k:score(f[k]) for k in ("hold","spikes","block","plateau")}
    by_block = [dict(row=int(s[0].start)+f["start"],col=int(s[1].start),
                     height=int(s[0].stop-s[0].start),width=int(s[1].stop-s[1].start),
                     offset=float(y[s][0,0]-truth[s][0,0]) if not known else None,
                     **score(s)) for s in f["blocks"]]
    report["per_block"] = by_block
    for metric in ("rmse_over_sigma","medre_pct"):
        values = [v[metric] for v in by_block]
        report["mean_block_"+metric] = float(np.mean(values))
        report["worst_block_"+metric] = float(np.max(values))
    if not known:
        marked = (m["flags"]&16)!=0
        positive = f["spikes"]|f["block"]
        domain = np.isfinite(y)&(y<f["limits"][:,None])&((m["flags"]&HARD_COLUMNS)==0)
        report["detection"] = dict(spike_recall=float(marked[f["spikes"]].mean()),
                                   block_recall=float(marked[f["block"]].mean()),
                                   precision=float((marked&positive).sum()/max(1,(marked&domain).sum())))
    return report


def line_shapes(w,spectrum):
    """Use the inter-peak saddle as each K component's inner baseline anchor."""
    def band(a,b):
        return np.flatnonzero((w>=a)&(w<=b))
    def peak(a,b):
        ids = band(a,b)
        return ids[np.argmax(spectrum[ids])]
    k1,k2 = peak(764,767.8),peak(768.2,771.5)
    saddle = k1+np.argmin(spectrum[k1:k2+1])
    shapes = {}
    for name,left,right in (("Na",band(584,585)[-1],band(593,594)[0]),
                             ("K766",band(762,763)[-1],saddle),
                             ("K770",saddle,band(772,773)[0])):
        idx = np.arange(left,right+1)
        x = w[idx]
        base = np.interp(x,x[[0,-1]],spectrum[idx[[0,-1]]])
        y = np.maximum(spectrum[idx]-base,0)
        p = np.argmax(y)
        l = np.flatnonzero(y[:p+1]<=y[p]/2)
        r = np.flatnonzero(y[p:]<=y[p]/2)
        fwhm = None
        if p>0 and p<len(y)-1 and len(l) and len(r):
            a,b = l[-1],p+r[0]
            low = np.interp(y[p]/2,y[a:a+2],x[a:a+2])
            high = np.interp(y[p]/2,y[b-1:b+1][::-1],x[b-1:b+1][::-1])
            fwhm = float(high-low)
        area = float(np.trapezoid(y,x))
        shapes[name] = dict(wavelength=float(x[p]),prom=float(y[p]),fwhm_nm=fwhm,area=area,
                            centroid=float(np.trapezoid(y*x,x)/area) if area>0 else None,
                            indices=(int(left),int(idx[p]),int(right)))
    return shapes


def peak_metrics(h,pred):
    w,x = h.wavelengths,h.intensity
    clean = np.all(x[:,(w>=584)&(w<=773)]<65535,axis=1)
    result = {}
    raw,rec = [line_shapes(w,np.median(v[clean],axis=0)) for v in (x,pred)]
    for name in raw:
        a,b = raw[name],rec[name]
        l,p,r = a["indices"]
        frac = (w[p]-w[l])/(w[r]-w[l])
        def contrast(z):
            return z[clean,p]-(1-frac)*z[clean,l]-frac*z[clean,r]
        result[name] = dict(prom_ratio=b["prom"]/max(1.,a["prom"]),shift_nm=b["wavelength"]-a["wavelength"],
                            raw_fwhm_nm=a["fwhm_nm"],fit_fwhm_nm=b["fwhm_nm"],
                            area_ratio=b["area"]/max(1.,a["area"]),raw_centroid_nm=a["centroid"],
                            fit_centroid_nm=b["centroid"],time_corr=float(np.corrcoef(x[clean,p],pred[clean,p])[0,1]),
                            contrast_time_corr=float(np.corrcoef(contrast(x),contrast(pred))[0,1]))
    result["doublet_separation_nm"] = {k:v["K770"]["wavelength"]-v["K766"]["wavelength"]
                                       for k,v in (("raw",raw),("fit",rec))}
    return result


@njit
def adjacent_correlation(z,keep,seg,di,dj):
    n = 0
    sx = sy = sxx = syy = sxy = 0.
    for i in range(z.shape[0]-di):
        if seg[i] != seg[i+di]:
            continue
        for j in range(z.shape[1]-dj):
            if keep[i,j] and keep[i+di,j+dj]:
                x,y = z[i,j],z[i+di,j+dj]
                n += 1
                sx += x
                sy += y
                sxx += x*x
                syy += y*y
                sxy += x*y
    if n<=2:
        return None
    variance = (sxx-sx*sx/n)*(syy-sy*sy/n)
    if variance<=0:
        return None
    return (sxy-sx*sy/n)/np.sqrt(variance)


def residual_metrics(h,m,s0,g,continuum_only=False):
    x,w = h.intensity,h.wavelengths
    z = (x-m["reconstructed"])/scale(x.astype(float),s0,g)
    sat = x>=65535
    margins = maximum_filter1d(sat.astype(np.uint8),25,axis=1)>0
    valid = (m["flags"]&(1|HARD_COLUMNS|16))==0
    emission = ((w>=584)&(w<=594))|((w>=762)&(w<=773))
    report = {}
    for region,rows in (("unclipped",~sat.any(1)[:,None]),("clip_margin",margins&~sat)):
        for band,cols in (("emission",emission),("continuum",~emission)):
            if continuum_only and (region!="unclipped" or band!="continuum"):
                continue
            keep = valid&rows&cols
            item = {}
            if not continuum_only:
                vals = z[keep]
                med = float(np.median(vals)) if len(vals) else None
                item.update(n=len(vals),z_med=med,z_mad=float(1.5*np.median(abs(vals-med))) if len(vals) else None)
            item["ac1_time"] = adjacent_correlation(z,keep,h.segment_id,1,0)
            item["ac1_wl"] = adjacent_correlation(z,keep,h.segment_id,0,1)
            report[region+"_"+band] = item
    return report


def common_centroids(h,m):
    w = h.wavelengths
    keep = ~np.any(h.intensity[:,(w>=584)&(w<=773)]==65535,axis=1)
    # Same observed frames, same physical wavelength coordinates in both groups.
    clean = h.intensity[keep]
    observed = np.median([np.interp(COMMON,w,row) for row in clean],axis=0)
    fitted = np.median(m["common_grid_I"][keep],axis=0)
    raw_shapes,fit_shapes = line_shapes(COMMON,observed),line_shapes(COMMON,fitted)
    return {k:dict(raw_centroid_nm=v["centroid"],fit_centroid_nm=fit_shapes[k]["centroid"])
            for k,v in raw_shapes.items()}


def saturation_sensitivity(h,m,meta,state):
    s0,g = meta["noise"]["sigma0"],meta["noise"]["g"]
    report = {}
    worst_frame = max(meta["saturated_frames"],key=lambda d:d["post_stepB_max"])["frame_idx"]
    prior_spectra = []
    clipped_rows = np.flatnonzero((h.intensity==65535).any(axis=1))
    row_position = {int(i):j for j,i in enumerate(clipped_rows)}
    strengths = (.5,1.,2.,"unconditioned") if h.att_idx==6 else (.5,1.,2.)
    for strength in strengths:
        scores = state["scores"].copy()
        for i,wt,sig,ok,censor in state["saturated"]:
            if strength!=1.:
                scores[i],_ = project_scores(h.intensity[i],state["V"],np.zeros(len(h.wavelengths)),
                                             state["score_sd"],sig,wt,ok,censor,scores[i],
                                             sigma_c=scale(65535.,s0,g),
                                             prior_strength=1. if strength=="unconditioned" else strength,
                                             conditioned=strength!="unconditioned")
        if strength==1.:
            pred = m["reconstructed"][clipped_rows]
        else:
            alt = dict(m)
            temporal(alt,scores,h.t_phys,h.segment_id,m["lam_t"],"B")
            pred = np.empty((len(clipped_rows),len(h.wavelengths)))
            for s in np.unique(h.segment_id[clipped_rows]):
                use = h.segment_id[clipped_rows]==s
                pred[use] = evaluate_routeB(alt,h.t_phys[clipped_rows[use]],h.wavelengths,s)
        if strength != "unconditioned":
            prior_spectra.append(pred[row_position[worst_frame]].copy())
        rows = []
        for i,_,_,_,c in state["saturated"]:
            vals = pred[row_position[i],c]
            rows.append(dict(frame_idx=i,post_max=float(vals.max()),post_min=float(vals.min()),
                             pre_max=float((state["V"][c]@scores[i]).max()),
                             sub_threshold_count=int((vals<65535).sum())))
        vals = pred[h.intensity[clipped_rows]==65535]
        report[str(strength)] = dict(frames=rows,max=float(vals.max()),min=float(vals.min()),
                                     pct_ge_threshold=float(100*np.mean(vals>=65535)))
    m.update(worst_sat_frame_idx=worst_frame,worst_sat_prior_strengths=np.array([.5,1.,2.]),
             worst_sat_prior_spectra=np.stack(prior_spectra))
    return report


def ablations(h,m,meta,state,prepared):
    out = {}
    if state["saturated"]:
        out["real_saturation_priors"] = saturation_sensitivity(h,m,meta,state)
        worst = max(meta["saturated_frames"],key=lambda d:d["post_stepB_max"])
        out["worst_saturation_frame"] = worst
    if h.heat_no.startswith("6C"):
        # Repeat the fit with one excluded column at a time. The healthy
        # negative control is close in wavelength, clear of the flagged pixel.
        reference = h.intensity.astype(float)
        for j,tag in ((1150,"secondary1150"),(1143,"healthy1143")):
            alt,_,_ = fit_routeB_rflr_bspline(h.intensity,h.wavelengths,h.t_phys,h.segment_id,
                                               prepared=prepared,mask_secondary=j==1150,
                                               exclude_cols=() if j==1150 else (j,),common=False,
                                               lam_t=m["lam_t"],nodal_only=True)
            good = np.all(reference[:,j-1:j+2]<65535,axis=1)
            neighbor = .5*(reference[good,j-1]+reference[good,j+1])
            obs = reference[good,j]
            fitted = alt["reconstructed"][good,j]
            out[tag] = dict(raw_neighbor_excess=float(np.median(obs-neighbor)),
                            default_neighbor_excess=float(np.median(m["reconstructed"][good,j]-neighbor)),
                            masked_neighbor_excess=float(np.median(fitted-neighbor)),
                            masked_minus_observed_median=float(np.median(fitted-obs)),
                            masked_minus_observed_mae=float(np.mean(abs(fitted-obs))))
        out["spill119_median_counts"] = meta["sensor"]["spill119_median_counts"]
    if h.att_idx==5:
        use = h.segment_id==0
        ref = m["reconstructed"][use]
        alt_nom = dict(m)
        temporal(alt_nom,state["scores"][use],h.t_nominal[use],h.segment_id[use],m["lam_t"],"B")
        y_nom = evaluate_routeB(alt_nom,h.t_nominal[use],h.wavelengths,0)
        alt_o2 = dict(m)
        temporal(alt_o2,state["scores"][use],h.t_o2_clock[use],h.segment_id[use],m["lam_t"],"B")
        y_o2 = evaluate_routeB(alt_o2,h.t_o2_clock[use],h.wavelengths,0)
        alt_cont = dict(m)
        temporal(alt_cont,state["scores"][use],h.t_phys_continuous[use],h.segment_id[use],m["lam_t"],"B")
        y_cont = evaluate_routeB(alt_cont,h.t_phys_continuous[use],h.wavelengths,0)
        rel_nom = float(np.linalg.norm(y_nom-ref)/np.linalg.norm(ref))
        rel_o2 = float(np.linalg.norm(y_o2-ref)/np.linalg.norm(ref))
        rel_cont = float(np.linalg.norm(y_cont-ref)/np.linalg.norm(ref))
        out["clock"] = dict(
            n=int(use.sum()),
            phys_seconds=float(h.t_phys[use][-1]),
            phys_continuous_seconds=float(h.t_phys_continuous[use][-1]),
            phys_lo_seconds=float(h.t_phys_lo[use][-1]),
            phys_hi_seconds=float(h.t_phys_hi[use][-1]),
            o2_seconds=float(h.t_o2_clock[use][-1]),
            nominal_seconds=float(h.t_nominal[use][-1]),
            relative_l2=rel_nom,
            relative_l2_vs_nominal=rel_nom,
            relative_l2_vs_o2_clock=rel_o2,
            relative_l2_vs_continuous_q0=rel_cont,
        )
    return out


def triggers(metrics,baseline):
    bounds = []
    clean = metrics["blind"]["hold"]
    if clean["medre_pct"]>3 or clean["rmse_over_sigma"]>baseline["blind"]["hold"]["rmse_over_sigma"]:
        bounds.append("clean")
    for line in ("Na","K766","K770"):
        p = metrics["peaks"][line]
        if not .9<=p["prom_ratio"]<=1.1 or p["time_corr"]<.99:
            bounds.append(line)
    if metrics["sat_max"] is not None and metrics["sat_max"]>2.5*65535:
        bounds.append("saturation")
    return bounds


def q3_fold(heats,h,mode,sample_cache=None):
    train = [v for v in heats if v.att_idx!=h.att_idx and (mode=="shared" or v.heat_no[:2]==h.heat_no[:2])]
    model = CausalSpectralProjector().fit(train,sample_cache=sample_cache)
    k = 31
    rng = np.random.default_rng(h.att_idx)
    changed = h.intensity.copy()
    changed[k+1:] = rng.integers(0,65536,changed[k+1:].shape,dtype=np.uint16)
    altered = replace(h,intensity=changed,co=rng.normal(size=len(changed)),co2=rng.normal(size=len(changed)))
    def replay(stream):
        scores,common,diag = [],[],[]
        for row in stream.intensity[:k+1]:
            u,y,d = model.transform_frame(row,stream.wavelengths,stream.heat_no[:2])
            scores.append(u)
            common.append(y)
            diag.append([d["usable_band_coverage"],float(d["low_confidence"])])
        return np.hstack((scores,common,diag))
    full = replay(h)
    truncated = replace(h,intensity=h.intensity[:k+1],co=h.co[:k+1],co2=h.co2[:k+1])
    diff = max(float(np.max(abs(full-replay(v)))) for v in (truncated,altered))
    assert diff<1e-10, (h.att_idx,mode,diff)
    sat = np.count_nonzero(h.intensity==65535,axis=1)
    _,_,diag = model.transform_frame(h.intensity[np.argmax(sat)],h.wavelengths,h.heat_no[:2])
    payload = model.payload()
    restored = CausalSpectralProjector.from_payload(payload)
    original = model.transform_frame(h.intensity[k],h.wavelengths,h.heat_no[:2])
    restored_frame = restored.transform_frame(h.intensity[k],h.wavelengths,h.heat_no[:2])
    reload_diff = max(float(np.max(abs(original[i]-restored_frame[i]))) for i in (0,1))
    assert reload_diff<1e-10
    return dict(train_ids=model.train_ids,cutoff_idx=k,n_prefix=k+1,max_absolute_difference=diff,
                fold_restore_difference=reload_diff,most_clipped_frame=int(np.argmax(sat)),diagnostic=diag),payload

