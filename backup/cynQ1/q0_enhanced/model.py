"""Segment-aware offline reconstruction on the observed rows of a Q0 half-second grid.

The candidate score uses a robust whole-heat spectral reference (HYX Route B).
Only independently supported defects are imputed; all other recorded readings,
including ADC ceilings, are copied unchanged. The second fit never sees the
measurements identified for replacement.
"""
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import median_filter
from threadpoolctl import threadpool_limits


POLICIES = {"tight": (5.5, 3.0), "balanced": (4.2, 2.3), "wide": (3.2, 1.8)}
MAX_ADJACENT_S = 2.0
FLAG_BITS = {1:"invalid",2:"strict_cyn",4:"relaxed_cyn_plus_rank",8:"rank_plus_local",16:"confirmed_block"}
QUALITY_BITS = {1:"ceiling",2:"duplicate_edge",4:"recurrent_channel",8:"secondary_channel",32:"frame_advisory"}


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=4)
def engines(repo):
    base = Path(repo) / "src"
    for folder in ("backup/cynQ1", "Q1"):
        sys.path.insert(0,str(base/folder/"scripts"))
    cyn = _load_file("_q0up_cyn", base/"backup/cynQ1/scripts/reconstruct.py")
    hyx = _load_file("_q0up_hyx", base/"Q1/scripts/reconstruct.py")
    return cyn,hyx


def reference_fit(hyx, data, w, t, seg, prepared):
    model,meta,_ = hyx.fit_routeB_rflr_bspline(data,w,t,seg,rank=20,lam_t=.0001,lam_w=.03,
                                               prepared=prepared,repair_patches=False,
                                               common=False,nodal_only=True)
    return model["reconstructed"].astype(np.float32),meta["noise"]


def _fit(x,w,t,seg,repo,policy):
    cyn,hyx = engines(str(repo))
    rank_cut,local_cut = POLICIES[policy]
    x = np.asarray(x,dtype=np.float32)
    w,t,seg = np.asarray(w,float),np.asarray(t,float),np.asarray(seg)
    if x.shape!=(len(t),len(w)) or len(seg)!=len(t) or np.any(np.diff(w)<=0):
        raise ValueError("Invalid optical axes")
    if not np.all(np.isfinite(t)) or any(np.any(np.diff(t[seg==s])<=0) for s in np.unique(seg)):
        raise ValueError("Time must be finite and strictly increasing inside each stage")
    if np.any((np.diff(seg)!=0) & (np.diff(seg)<0)):
        raise ValueError("Stage rows must be sorted")
    invalid = ~np.isfinite(x)|(x<0)
    if invalid.all(axis=1).any():
        raise ValueError("Remove wholly unobserved rows before fitting; interpolate their times only within their segment")
    y=x.copy()
    y[invalid]=np.nan
    split = np.r_[True,(np.diff(seg)!=0)|(np.diff(t)>MAX_ADJACENT_S)]
    runs=np.cumsum(split)-1
    prepared=hyx.prepare(y,w,runs)
    quality=prepared[0].copy()
    reference,noise=reference_fit(hyx,y,w,t,seg,prepared)
    # Use the published 6B advisory independently of the hard channels selected by HYX.
    suspect=np.argmin(abs(w-(835.887 if w[0]>340 else 383.293)))
    quality[:,suspect] |= 4
    eligible=(~invalid)&(x<65535)&((quality & 2)==0)
    ok_for_blocks=eligible & ((quality & 4)==0)
    init=hyx.fill_rows(y,ok_for_blocks,w)
    blocks=hyx.confirmed_patches(init,ok_for_blocks,runs,noise["sigma0"],noise["g"])
    flags=np.zeros(x.shape,np.uint8)
    flags[invalid] |= 1
    flags[blocks] |= 16
    resid=np.where(eligible,x-reference,0.)
    sigma=np.sqrt(noise["sigma0"]**2 + noise["g"]*np.maximum(reference,0.) + (.006*np.maximum(reference,0.))**2)
    sigma=np.maximum(sigma,1.)
    # A high model disagreement alone is insufficient: constrain the spectral
    # width or corroborate it with both nearby scaled temporal neighbours.
    short_resid=resid-median_filter(resid,size=(1,5),mode="nearest")
    local_score=np.sign(resid)*short_resid/sigma
    rank_score=np.abs(resid)/sigma
    temporal_score=np.zeros_like(rank_score)
    # Signed raw temporal innovations after removing common changes of frame brightness.
    # Linear interpolation in wavelength serves only for computing neighbourhood statistics.
    optical=hyx.fill_rows(y,~invalid,w)
    bright=np.maximum(np.median(optical,axis=1),1.)
    normalized=optical/bright[:,None]
    strict=np.zeros_like(eligible)
    relaxed=np.zeros_like(eligible)
    for s in np.unique(seg):
        idx=np.flatnonzero(seg==s)
        if len(idx)>=3:
            strict[idx]=cyn.detect(y[idx],threshold=6)==2
    for k in np.unique(runs):
        idx=np.flatnonzero(runs==k)
        if len(idx)<3:continue
        relaxed[idx]=cyn.detect(y[idx],threshold=4.5)==2
        mid=idx[1:-1]
        direction=np.sign(resid[mid])
        before=direction*(normalized[mid]-normalized[idx[:-2]])*bright[mid,None]
        after=direction*(normalized[mid]-normalized[idx[2:]])*bright[mid,None]
        temporal_score[mid]=np.minimum(before,after)/sigma[mid]
    prev_next=np.zeros(len(t),bool)
    prev_next[1:-1]=(runs[1:-1]==runs[:-2])&(runs[1:-1]==runs[2:])
    flags[strict&eligible&prev_next[:,None]] |= 2
    flags[relaxed&eligible&(rank_score>=local_cut)] |= 4
    # At recurring instrument channels a static high signal is not a transient.
    # On other channels with weak temporal support require stronger spatial evidence.
    persistent_risk=(quality & (4|8))!=0
    corroborated=((local_score>=local_cut)&((temporal_score>=local_cut)|
                  ((local_score>=rank_cut)&~persistent_risk))) | (
                    (temporal_score>=rank_cut)&(local_score>=1.)&~persistent_risk)
    flags[eligible&(rank_score>=rank_cut)&corroborated] |= 8
    mask=flags!=0
    if not mask.any():
        return dict(nodes=x.copy(),mask=mask,flags=flags,quality=quality,legacy=strict,lowrank=reference)
    missing=y.copy()
    missing[mask]=np.nan
    if (~np.isfinite(missing)).all(axis=1).any():
        raise ValueError("Entire observed row marked: manual check required")
    fixed,_=reference_fit(hyx,missing,w,t,seg,prepared)
    nodes=x.copy()
    nodes[mask]=np.clip(fixed[mask],0,65535)
    if (not np.isfinite(nodes).all() or np.any(nodes<0) or
            not np.array_equal(nodes[~mask],x[~mask]) or np.any(mask & (x==65535))):
        raise RuntimeError("Reconstruction invariant failed")
    return dict(nodes=nodes,mask=mask,flags=flags,quality=quality,legacy=strict,lowrank=reference)


def fit_heat(x,w,t,seg,repo=None,policy="balanced"):
    """Return repaired measurement nodes, repair evidence bits and separate quality bits."""
    repo=Path.home()/"Desktop/APMCM2026" if repo is None else Path(repo)
    with threadpool_limits(limits=2):
        return _fit(x,w,t,seg,repo,policy)
