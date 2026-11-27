"""Validate published fitter and support guards on genuine hidden observations and signed injected pulses."""
import hashlib
import json
import argparse
from rank6_confirm import FRACTIONS,SEED,peak_targets
from low_rank import OUT,ROOT,np,pd,repair,make_masks,interior
from reconstruct import detect
from validate import CENTRES,SEED as PRIMARY_SEED,choose_sites,window_bounds
from rank_repair import fit_block_bases,apply_block_repair


def run(extra=False):
    rows, pulses, checks=[],[],[]
    fractions=(.26,.60) if extra else FRACTIONS
    prefix="published_rank_external" if extra else "published_rank"
    for h in range(1,11):
        with np.load(ROOT/"data"/f"heat{h:02}.npz") as raw:
            x=raw["intensity"].astype(float)
            t,w=raw["t"],raw["wavelength"]
        natural=detect(x)!=0
        new_windows=[]
        for f in fractions:
            centre=round(f*(len(t)-1))
            new_windows.append(slice(centre-10,centre+11))
        if extra:
            used_windows=[(f,r) for f,r in
                          [(0.1,20),(0.4,20),(0.9,20),(.2,16),(.5,16),(.8,16),(.3,12),(.65,12),
                           (.35,12),(.73,12),(.16,16),(.56,16),(.86,16),(.06,10),(.46,10),(.96,10)]]
            for old_fraction,radius in used_windows:
                c=round(old_fraction*(len(t)-1))
                for sl in new_windows:
                    if max(c-radius,sl.start) < min(c+radius+1,sl.stop):
                        raise ValueError("Extra holdout overlaps an earlier diagnostic window")
        old_windows=[window_bounds(t,f) for f in CENTRES]
        # Use three disjoint unseen intervals per suite, plus an 8-frame margin. The two
        # suites are separate experiments; each test spectrum is unseen by its own basis.
        def fit_for_windows(windows):
            extra_unseen=natural.copy()
            for sl in windows:
                extra_unseen[max(0,sl.start-8):min(len(t),sl.stop+8)]=True
            return fit_block_bases(x,extra_unseen)
        bundle=fit_for_windows(new_windows)
        for k,(frac,win) in enumerate(zip(fractions,new_windows)):
            rng=np.random.default_rng([SEED,h,k] + ([2] if extra else []))
            raw=x[win]
            valid=(raw>=0)&(raw<65535)
            masks=list(make_masks(raw,valid,rng))
            masks.extend([("random_2pct",(rng.random(raw.shape)<.02)&valid&interior(raw.shape)),
                          ("target_persistent_peak",peak_targets(raw,valid,rng))])
            # Test deliberate failures of bilateral support inside the heat and endpoints of wavelengths.
            edges=np.zeros(raw.shape,dtype=bool)
            edges[0,100]=True; edges[-1,100]=True; edges[10,0]=True; edges[10,-1]=True
            masks.append(("window_or_band_edge",edges))
            for kind,mask in masks:
                target=valid&mask
                if not target.any(): continue
                observed=raw.copy(); observed[mask]=np.nan
                local=repair(t[win],w,observed,mask)
                out,used=apply_block_repair(observed,mask,local,bundle,start_row=win.start)
                if not np.array_equal(observed[~mask],out[~mask]) or not np.isfinite(out).all():
                    raise ValueError("An observed node changed, or prediction was not finite")
                if kind in ("full_frame","window_or_band_edge") and used.any():
                    raise ValueError("Unexpected rank repair without bilateral support")
                checks.append(dict(heat=h,window=frac,pattern=kind,unmasked=int((~mask).sum()),
                                   unmasked_ceiling=int(((raw==65535)&~mask).sum()),
                                   scored=int(target.sum()),used=int((used&target).sum())))
                for method,pred in (("local_only",local),("published_fusion",out)):
                    err=pred[target]-raw[target]
                    rows.append(dict(heat=h,window=frac,pattern=kind,method=method,n=len(err),sae=np.abs(err).sum(),
                                     sse=err@err,used=int((used&target).sum()) if method=="published_fusion" else 0))
        if extra:
            print("extra held-out windows",h,flush=True)
            continue
        bundle=fit_for_windows(old_windows)
        for k,(f,sl) in enumerate(zip(CENTRES,old_windows)):
            raw=x[sl]
            valid=np.isfinite(raw)&(raw>=0)
            rng=np.random.default_rng([PRIMARY_SEED,h,k,1])
            rr,cc=choose_sites(valid & (raw<65535),rng).T
            signs=np.repeat([1,-1], len(rr)//2);rng.shuffle(signs)
            lo,hi=np.quantile(raw[valid],[.05,.95])
            for size in (.02,.1):
                amp=(hi-lo)*size
                value=raw[rr,cc]+signs*amp
                eligible=(value>=0)&(value<65535)
                ri,cj=rr[eligible],cc[eligible]
                contaminated=raw.copy()
                contaminated[ri,cj]=value[eligible]
                mask=detect(contaminated)!=0
                local=repair(t[sl],w,contaminated,mask)
                new,used=apply_block_repair(contaminated,mask,local,bundle,start_row=sl.start)
                for method,y in (("uncorrected",contaminated),("local_only",local),("published_fusion",new)):
                    err=y[ri,cj]-raw[ri,cj]
                    pulses.append(dict(heat=h,window=f,amplitude=size,method=method,n=len(err),
                                       flagged=int(mask[ri,cj].sum()),rank_used=int(used[ri,cj].sum()),
                                       sae=abs(err).sum(),sse=err@err))
        print("published rank confirmation",h,flush=True)
    for name,records in (("holdout",rows),("pulse",pulses)):
        if not records:
            continue
        frame=pd.DataFrame(records)
        frame.to_csv(OUT/f"{prefix}_{name}.csv",index=False)
        group="pattern" if name=="holdout" else "amplitude"
        summary=frame.groupby([group,"method"]).sum(numeric_only=True).drop(columns=["heat","window"])
        summary["mae"]=summary.sae/summary.n
        summary["rmse"]=np.sqrt(summary.sse/summary.n)
        for key in ("sae","sse"):
            pvt=frame.groupby([group,"heat","method"])[key].sum().unstack("method")
            wins=pvt.lt(pvt.local_only,axis=0).groupby(level=0).sum().stack()
            summary["heat_"+key+"_wins_vs_local"]=wins.reindex(summary.index)
        summary.to_csv(OUT/f"{prefix}_{name}_summary.csv")
        print(summary)
    pd.DataFrame(checks).to_csv(OUT/f"{prefix}_checks.csv",index=False)
    hashes={s:hashlib.sha256((ROOT/"scripts"/s).read_bytes()).hexdigest() for s in ["reconstruct.py","rank_repair.py"]}
    (OUT/f"{prefix}_code_hashes.json").write_text(json.dumps(hashes,indent=2),encoding="utf8")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--extra",action="store_true",help="Run only the later unretuned 26% and 60% windows")
    run(extra=ap.parse_args().extra)
