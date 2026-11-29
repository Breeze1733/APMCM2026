import sys
sys.dont_write_bytecode = True

import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import json
import hashlib
import platform
from importlib.metadata import version
import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from data_bridge_q3 import (IDS,CACHE,RESULTS,ROOT,LINEAGE,OfflineAlignment,load_contracts,
                            raw_streams,snapshot,projector)
from features_q3 import NativeSpectrum,oxygen_features,uv_audit,trajectory,COMPACT_V2
from models_q3 import (A_BASE,A_MAIN,A_BLEND,B_O2,B_BASE,B_MAIN,MOE,PERIODS,OnlinePredictor,
                       schedules,observe_per_gas,persistence,masked_gas,SOFT_MODE,OBSERVER_PERIODS,
                       hgb,ridge,stack)
from training_q3 import FoldTraining,OxygenFits,combine_linear
from numba import njit
import complementarity_q3


def save_csv(name,rows):
    frame=pd.DataFrame(rows)
    frame.to_csv(RESULTS/f"q3_{name}.csv",index=False)
    return frame


def metrics(y,p):
    if not len(y):
        return dict(rmse=np.nan,mae=np.nan,bias=np.nan,r2=np.nan)
    error=p-y
    var=np.sum((y-y.mean())**2)
    return dict(rmse=np.sqrt(np.mean(error**2)),mae=np.mean(abs(error)),bias=np.mean(error),
                r2=1-np.sum(error**2)/var if var>1e-12 else np.nan)


def score(h,seg,labels,pred,model,**extra):
    ok=labels["ok"]
    pred=pred[labels["idx"]]
    valid=ok & np.isfinite(pred).all(axis=1)
    return [dict(heat=h,segment=seg,gas=gas,model=model,source=len(ok),in_range=int(labels["inside"].sum()),
                 target_sd_m3_s=np.std(labels["y"][valid,g]) if valid.any() else np.nan,
                 supported=int(ok.sum()),scored=int(valid.sum()),**extra,
                 **metrics(labels["y"][valid,g],pred[valid,g])) for g,gas in enumerate(("CO2","CO"))]


def source_error(s,j,exact):
    idx=s["idx"]; q=j[idx]
    valid=(q>=idx[0])&(q<=idx[-1])&np.isfinite(exact)
    delta=np.full(len(q),np.nan)
    delta[valid]=np.interp(q[valid],idx,s["t"])-exact[valid]
    return delta


def summarize(frame):
    subset=frame[frame.segment==0]
    output=[]
    for cohort,part in [("all_10_heats",subset),("att02_to_10_subtotal",subset[subset.heat!=1])]:
        for (model,gas),group in part.groupby(["model","gas"]):
            best=group.loc[group.rmse.idxmin()]
            worst=group.loc[group.rmse.idxmax()]
            output.append(dict(cohort=cohort,model=model,gas=gas,heats=len(group),
                min_rmse=best.rmse,min_heat=int(best.heat),worst_rmse=worst.rmse,worst_heat=int(worst.heat),
                worst2_rmse=group.rmse.nlargest(2).mean(),median_rmse=group.rmse.median(),
                macro_rmse=group.rmse.mean(),macro_mae=group.mae.mean(),macro_bias=group.bias.mean(),
                macro_r2=group.r2.mean()))
    return pd.DataFrame(output)


@njit
def ou_sensitivity(soft,measured,reads,source):
    # Fixed sensitivity, in units of measurement variance (R=1).
    # dX=-X/D dt+sqrt(q) dW, with stationary prior variance q*D/2.
    decay=np.exp(-.5/80.)
    stationary=.25*80./2
    variance=stationary
    bias=np.zeros(2)
    forecast=np.empty_like(soft)
    for k,j in enumerate(source):
        bias*=decay
        variance=decay**2*variance+(1-decay**2)*stationary
        if reads[k] and 0<=j<=k and np.isfinite(measured[k]).all():
            i=int(j)
            old=soft[i]+(j-i)*(soft[min(k,i+1)]-soft[i])
            gain=variance/(1.+variance)
            bias+=gain*(measured[k]-old-bias)
            variance*=1.-gain
        forecast[k]=np.maximum(0.,soft[k]+bias)
    return forecast


def observer_experiment(fold,bundle,preds,alignment,main,records,trace,abl):
    h=fold.outer
    raw=fold.raw[h]; gas=raw["gas"]; n=len(gas); nom=np.arange(n)*.5
    for mode,soft_id in SOFT_MODE.items():
        source=fold.source[h][mode];soft=preds[soft_id]
        enabled=np.logical_and.accumulate(raw["oxygen"]<2900) if mode=="B+C" else nom<600
        for p,stop in [(p,False) for p in (*PERIODS,np.inf)]+[(30.,True)]:
            for phase,mask in schedules(n,p,enabled if stop else None):
                sampled=masked_gas(gas,mask)
                forecast,age=observe_per_gas(soft,sampled,mask,source,bundle.observer[mode])
                if mode=="B+C" and not stop and p in OBSERVER_PERIODS:
                    ou=ou_sensitivity(soft,sampled,mask,source)
                    for method,yp in [("InnerTD",forecast),("OU_Kalman",ou)]:
                        abl.extend(score(h,0,main[0],yp,method,experiment="observer_sensitivity",
                                         mode=mode,period=p,phase=phase))
                persist=persistence(sampled,mask,np.zeros(2))
                if p==30. and phase==0 and not stop:
                    preds[mode]=forecast
                    trace[mode+"_age"]=age
                    trace[mode+"_source"]=source
                for seg in (0,1):
                    if (h,seg) not in alignment.segments:continue
                    s=alignment.segments[h,seg];t=main[seg]
                    idx=t["idx"];ok=t["ok"]
                    err=source_error(s,source,alignment.inverse(h,seg,bundle.plug))
                    used=mask[idx]&np.isfinite(err)
                    for role,yp in [("observer",forecast),("same_persistence",persist),
                                    ("full_persistence",gas),("no_probe_soft",soft)]:
                        for r in score(h,seg,t,yp,role):
                            g=int(r["gas"]=="CO")
                            extra={}
                            for comparator,yy in [("full",gas),("same",persist),("soft",soft)]:
                                ref=metrics(t["y"][ok,g],yy[idx[ok],g])
                                for metric in ("rmse","r2"):
                                    extra[f"delta_{metric}_vs_{comparator}"]=r[metric]-ref[metric]
                            for lo,hi in [(0,15),(15,60),(60,np.inf)]:
                                sub=ok&(age[idx]>=lo)&(age[idx]<hi)
                                extra[f"age_{lo}_n"]=int(sub.sum())
                                extra[f"age_{lo}_rmse"]=metrics(t["y"][sub,g],yp[idx[sub],g])["rmse"]
                            never=ok & np.isinf(age[idx])
                            extra["no_valid_update_yet_n"]=int(never.sum())
                            extra["no_valid_update_yet_rmse"]=metrics(t["y"][never,g],yp[idx[never],g])["rmse"]
                            records.append(dict(**r,mode=mode,period=p,phase=phase,shutoff=stop,
                                available=len(idx),reads=int(mask[idx].sum()),fraction=mask[idx].mean(),
                                valid_source_reads=int(used.sum()),shutoff_triggered=bool(stop and (~enabled[idx]).any()),
                                nominal_end_s=nom[idx[-1]],source_mae_s=np.mean(abs(err[used])) if used.any() else np.nan,
                                source_bias_s=np.mean(err[used]) if used.any() else np.nan,**extra))


def benchmark(bundle,raw,n=100):
    times={}
    for m in (A_BASE,A_MAIN,A_BLEND,B_O2,B_BASE,B_MAIN,*SOFT_MODE,MOE):
        model=OnlinePredictor(bundle,m,raw["wl"],raw["group"])
        sample=[]
        for k in range(n+12):
            v=raw["oxygen"][k] if m.startswith("B+") or m.startswith("Q3-B") else None
            then=time.perf_counter_ns()
            obs=raw["gas"][k] if model.wants_read(v) else None
            model.step(raw["frames"][k],v,obs)
            dt=(time.perf_counter_ns()-then)*1e-6
            if k>=12:sample.append(dt)
        times[m]=dict(mean_ms=np.mean(sample),p95_ms=np.percentile(sample,95),max_ms=max(sample),n=n)
    return times


def clean(obj):
    if isinstance(obj,np.ndarray):return clean(obj.tolist())
    if isinstance(obj,dict):return {str(k):clean(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [clean(v) for v in obj]
    if isinstance(obj,(float,np.floating)) and not np.isfinite(obj):return str(obj)
    return obj


FAMILIES = {
    "bands_20": range(20), "color_centroid_spread": range(20,24),
    "na_k_lines": (24,25), "loge_rele_sat": (26,27,28),
    "ewma_trends": range(29,66), "flame_flicker": range(66,74),
    "o2_bspline": range(14), "o2_flow_q6_qratio": (14,15)}
PHASE_NAMES = ("Early_Ignition","Main_Decarb","Late_EndBlow")


def diagnostics(fold,bundle,preds,target,selected,abl,importance,phases):
    h,ids=fold.outer,fold.train
    spectral={i:trajectory(fold.bases[i],bundle.bounds) for i in (*ids,h)}
    x,weights=fold.block(spectral,ids)
    raw_gas={i:r["gas"] for i,r in fold.raw.items()}
    lag0,_=fold.block(raw_gas,ids)
    # Hold architecture, penalties, training rows and outer support fixed.
    lag_tree=hgb(x,lag0,weights)
    def lag_oxygen(train):
        ox,w=fold.block(fold.o,train)
        yy,_=fold.block(raw_gas,train)
        alphas=selected["oxygen"]
        return combine_linear({a:ridge(ox,yy,w,a) for a in set(alphas)},alphas)
    residual=[]
    for i in ids:
        model=lag_oxygen(tuple(j for j in ids if j!=i))
        rows=fold.rows[i]
        residual.append(raw_gas[i][rows]-model.predict(fold.o[i][rows]))
    alphas=selected["residual"]
    errs=np.vstack(residual)
    corr=combine_linear({a:ridge(x[:,COMPACT_V2],errs,weights,a) for a in set(alphas)},alphas)
    lag_b=np.maximum(0.,lag_oxygen(ids).predict(fold.o[h])+corr.predict(spectral[h][:,COMPACT_V2]))
    for model,lag in [(A_MAIN,lag_tree.predict(spectral[h])),(B_MAIN,lag_b)]:
        for label,yp in [("aligned",preds[model]),("lag0",lag)]:
            abl.extend(score(h,0,target,yp,model,experiment="unaligned_refit",training_target=label))

    rows=target["idx"]
    keep=rows if h==5 else rows[::2]
    thin_o=oxygen_features(fold.raw[h]["oxygen"][keep])
    matched=dict(target,ok=target["ok"] & np.isin(rows,keep))
    splines={i:o[:,:14] for i,o in fold.o.items()}
    spline=OxygenFits(splines,fold.y,fold.rows,fold.allrows).tuned(ids)
    for name,model,size in [("B_spline_only",spline,14),("B_spline_q6_qratio",bundle.oxygen,16)]:
        conditions=[("att5_native" if h==5 else "native_matched",fold.o[h][keep])]
        if h!=5:
            conditions.append(("regular_2x",thin_o))
        for condition,features in conditions:
            yp=np.full_like(raw_gas[h],np.nan)
            yp[keep]=np.maximum(0.,model.predict(features[:,:size]))
            abl.extend(score(h,0,matched,yp,name,experiment="thinning",condition=condition))

    spec=spectral[h][rows]
    oxygen=fold.o[h][rows]
    mask=target["ok"]
    y=target["y"][mask]
    rng=np.random.default_rng([2026,h])
    blocks=[np.arange(j,min(j+40,len(rows))) for j in range(0,len(rows),40)]
    for repeat in range(5):
        order=np.concatenate([blocks[j] for j in rng.permutation(len(blocks))])
        for family,columns in FAMILIES.items():
            sp,ox=spec,oxygen
            if family.startswith("o2_"):
                ox=oxygen.copy()
                ox[:,columns]=oxygen[order][:,columns]
            else:
                sp=spec.copy()
                sp[:,columns]=spec[order][:,columns]
            ap=preds[A_MAIN][rows] if sp is spec else bundle.trees.predict(sp)
            bp=np.maximum(0.,bundle.oxygen.predict(ox)+bundle.residual.predict(sp[:,COMPACT_V2]))
            for model,yp in [(A_MAIN,ap),(B_MAIN,bp)]:
                delta=np.sqrt(((yp[mask]-y)**2).mean(axis=0))-np.sqrt(((preds[model][rows[mask]]-y)**2).mean(axis=0))
                for g,gas in enumerate(("CO2","CO")):
                    importance.append(dict(heat=h,model=model,gas=gas,family=family,repeat=repeat,delta_rmse=delta[g]))
    bands=np.digitize(fold.raw[h]["oxygen"][rows],[600.,2400.])
    for j,phase in enumerate(PHASE_NAMES):
        for model in (A_MAIN,MOE,B_MAIN,*SOFT_MODE):
            for r in score(h,0,dict(target,ok=mask & (bands==j)),preds[model],model):
                phases.append(dict(heat=h,gas=r["gas"],model=model,phase=phase,row_count=r["scored"],
                                   **{k:r[k] for k in ("rmse","mae","bias")}))


def save_diagnostics(importance,phases):
    imp=pd.DataFrame(importance)
    keys=["model","gas","family"]
    macro=imp.groupby(keys+["repeat"],as_index=False).delta_rmse.mean().assign(heat=0)
    both=pd.concat([imp,macro]).groupby(["heat",*keys]).delta_rmse.agg(["mean","std"]).reset_index()
    both=both.rename(columns={"mean":"delta_rmse","std":"delta_rmse_std"})
    both["aggregation"]=np.where(both.heat==0,"ten_heat_macro","per_heat")
    save_csv("feature_importance",both)
    frame=pd.DataFrame(phases)
    frame["heat_count"]=(frame.row_count>0).astype(int)
    macro=frame.groupby(["model","gas","phase"],as_index=False).agg(
        rmse=("rmse","mean"),mae=("mae","mean"),bias=("bias","mean"),
        row_count=("row_count","sum"),heat_count=("heat_count","sum")).assign(heat=0)
    save_csv("phase_diagnostics",pd.concat([frame.assign(aggregation="per_heat"),macro.assign(aggregation="ten_heat_macro")]))


def run():
    begin=time.perf_counter()
    CACHE.mkdir(parents=True,exist_ok=True);RESULTS.mkdir(parents=True,exist_ok=True)
    (RESULTS/"q3_independent_verification.json").write_text(json.dumps(
        {"status":"PENDING","reason":"New training run requires independent verification."}))
    before=snapshot()
    (CACHE/"run_upstream_before.json").write_text(json.dumps(before))
    raw=raw_streams(); plugs=load_contracts(); a=OfflineAlignment(raw)
    fixtures=a.fixtures(plugs)
    bases={h:NativeSpectrum(r["wl"],r["group"]).batch(r["frames"]) for h,r in raw.items()}
    oxygen={h:oxygen_features(r["oxygen"]) for h,r in raw.items()}
    per=[];transfer=[];combo=[];abl=[];probe=[];choices={};quality={};latencies={}
    importance=[];phases=[]
    complement,turn,mechanism=complementarity_q3.run(a,plugs)
    for h in IDS:
        tick=time.perf_counter()
        fold=FoldTraining(raw,bases,oxygen,a,h,plugs[h])
        selected=fold.select()
        bundle,preds,w,spread=fold.fit(fold.train,h,selected)
        choices[h]=selected
        with (CACHE/f"fold_{h:02d}.pkl").open("wb") as f:pickle.dump(bundle,f)
        same=[i for i in fold.train if raw[i]["group"]==raw[h]["group"]]
        like={1,2,3,4,6}
        for label,ids in [("Administrative",same),("Cross_group",[i for i in fold.train if i not in same]),
                           ("posthoc_explanatory_only",[i for i in fold.train if (i in like)==(h in like)])]:
            preds[label]=fold.grouped(ids,h)
        main={seg:a.target(h,seg,plugs[h]) for i,seg in a.segments if i==h}
        t=main[0];ok=t["ok"]; ii=t["idx"][ok]
        neff=1/(w*w).sum(axis=2)
        for i in IDS:
            for fam,yp in zip(("HGB","Ridge"),fold.expert_output(i,h)):
                transfer.extend(score(h,0,t,yp,fam,source_heat=i,kind="cell",in_sample=(h==i)))
        for name in (A_MAIN,"Administrative","Cross_group","Unweighted",MOE,"posthoc_explanatory_only"):
            for r in score(h,0,t,preds[name],name):
                g=int(r["gas"]=="CO")
                error=abs(preds[name][ii,g]-t["y"][ok,g])
                combo.append(dict(**r,N_eff=neff[ii,g].mean() if name==MOE else np.nan,
                    spread_mean=spread[ii,g].mean() if name==MOE else np.nan,
                    spread_error_spearman=spearmanr(spread[ii,g],error).statistic if name==MOE else np.nan))
        variations,q=fold.ablate(bundle,projector(h))
        quality[h]=dict(mean_coverage=q[:,0].mean(),low_confidence=int(q[:,1].sum()),
                        supported_low_confidence=int(q[ii,1].sum()))
        variations["with_bounded_logE"]=preds[A_MAIN]
        for name,yp in variations.items():
            abl.extend(score(h,0,t,yp,name,experiment="feature"))
        for variant in ("steady","spline","hold","half_step"):
            other=a.target(h,0,plugs[h],variant)
            common=ok&other["ok"]
            for model in (A_MAIN,B_MAIN):
                for target,label in [(t,"integral"),(other,variant)]:
                    abl.extend(score(h,0,dict(target,ok=common),preds[model],model,experiment="target",
                                     sensitivity=variant,target=label,native_supported=int(target["ok"].sum())))
        trace=dict(physical=a.segments[h,0]["t"],target=t["y"],mask=ok,base=bases[h],
                   gas=raw[h]["gas"],weights=w,experts=np.array(fold.train),spread=spread,neff=neff,
                   mechanism=mechanism[h],q1_quality=q)
        observer_experiment(fold,bundle,preds,a,main,probe,trace,abl)
        diagnostics(fold,bundle,preds,main[0],selected,abl,importance,phases)
        for name,yp in preds.items():
            for seg,tg in main.items():per.extend(score(h,seg,tg,yp,name))
        trace.update(preds)
        for seg,tg in main.items():
            trace[f"target{seg}"]=tg["y"];trace[f"rows{seg}"]=tg["idx"]
            trace[f"grid_seconds{seg}"]=a.segments[h,seg]["t"]
        np.savez(CACHE/f"trace_{h:02d}.npz",**trace)
        latencies[h]=benchmark(bundle,raw[h],32)
        print(f"Heat {h:02d} completed in {time.perf_counter()-tick:.1f} s",flush=True)
    save_diagnostics(importance,phases)
    per=save_csv("loho_per_heat",per)
    summary=save_csv("loho_summary",summarize(per))
    transfer=pd.DataFrame(transfer)
    group=transfer[~transfer.in_sample].groupby(["heat","model","gas"])
    dest=group[["rmse","mae","bias","r2"]].mean().join(
        group[["segment","source","in_range","supported","scored","target_sd_m3_s"]].first()).reset_index()
    dest["kind"]="off_diagonal_destination_mean"
    save_csv("single_heat_transfer_matrix",pd.concat([transfer,dest],ignore_index=True))
    singles=dest[dest.model=="HGB"].copy()
    singles["model"]="Single_heat_off_diagonal_mean"
    combo.extend(singles.to_dict("records"))
    save_csv("combination_strategies",combo);save_csv("ablations_and_sensitivities",abl)
    probe=pd.DataFrame(probe)
    probe["aggregation"]="phase"
    keys=["heat","segment","gas","model","mode","period","shutoff"]
    means=probe.groupby(keys,as_index=False).mean(numeric_only=True)
    means["aggregation"]="heat_phase_mean"
    macro=means[means.segment==0].groupby(keys[2:],as_index=False).mean(numeric_only=True)
    macro["heat"]=0;macro["aggregation"]="ten_heat_macro"
    subtotal=means[(means.segment==0)&(means.heat!=1)].groupby(keys[2:],as_index=False).mean(numeric_only=True)
    subtotal["heat"]=0;subtotal["aggregation"]="att02_to_10_macro_subtotal"
    save_csv("probe_downsampling",pd.concat([probe,means,macro,subtotal],ignore_index=True))
    lookup=per[per.segment==0].set_index(["heat","gas","model"])
    for name,soft,adjusted in [("oxygen_to_spectral",B_O2,B_MAIN),("soft_to_AC",A_MAIN,"A+C"),
                               ("soft_to_BC",B_MAIN,"B+C")]:
        complement[name+"_delta_rmse"]=[lookup.at[(r.heat,r.gas,adjusted),"rmse"]-
                                          lookup.at[(r.heat,r.gas,soft),"rmse"] for r in complement.itertuples()]
    save_csv("complementarity_metrics",complement);save_csv("turning_points",turn)
    provenance={"training_scripts":{},"raw_and_Q1":{},"tables":{}}
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if path.name not in ("plotting_q3.py","verify_q3.py"):
            provenance["training_scripts"][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    for path in sorted(RESULTS.glob("q3_*.csv")):
        provenance["tables"][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    upstream_cache=ROOT/".cache/q1-hyx"
    for path in [*sorted((upstream_cache/"raw").glob("att*.npz")),
                 *sorted((upstream_cache/"models").glob("*_routeB.npz")),
                 upstream_cache/"models/q3_causal_demo_folds.npz"]:
        provenance["raw_and_Q1"][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    boundaries={}
    for mode in SOFT_MODE:
        params=np.stack([s["observer"][mode] for s in choices.values()])
        boundaries[mode]={gas:dict(T_lower=int((params[:,g,0]==.5).sum()),T_upper=int((params[:,g,0]==12.).sum()),
                                   D_lower=int((params[:,g,1]==35.).sum()),D_upper=int((params[:,g,1]==240.).sum()))
                          for g,gas in enumerate(("CO2","CO"))}
    manifest=dict(outer_folds=10,fixtures=fixtures,input_lineage=LINEAGE,selected=choices,observer_boundary_hits=boundaries,
        software={"python":platform.python_version(),**{k:version(k) for k in
                  ("numpy","scipy","pandas","scikit-learn","numba","matplotlib")}},
        sha256=provenance,
        upstream_boundary="Q2 outer-trained delay defines all labels in each outer split. Q1 outer shared projection only in fixed ablation. Q3 fits exclude validation heats.",
        settings=dict(training_stride=2,projector_training_stride_relative_to_main=6,hgb_iterations=50,
            observer_selection_periods=OBSERVER_PERIODS,observer_selection_phase=0,
            ou_sensitivity=dict(q=.25,r=1.,decay_s=80.,prior="stationary"),
            no_probe_startup_persistence_m3_s=0,observer_main_table_period_s=30,observer_main_table_phase=0,
            turning_prominence_logE_color_CO2_CO=[.22,.10,1,3],turning_match_window_s=12,
            dormant_TCN="3-fold probe only; estimated nested runtime 1170 s"),
        latency_ms=latencies,uv_audit={h:uv_audit(bases[h]) for h in IDS},q1_quality=quality,
        kpis=summary.to_dict("records"),runtime_s=time.perf_counter()-begin)
    (RESULTS/"q3_summary.json").write_text(json.dumps(clean(manifest),indent=2,allow_nan=False))
    print(f"10-fold pipeline: {manifest['runtime_s']:.2f} s",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
