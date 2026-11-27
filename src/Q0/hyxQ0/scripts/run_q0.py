"""Run with python -B src/Q0/hyxQ0/scripts/run_q0.py. The supervisor measures the worker lifecycle."""
import sys
import os
import json
import time
import subprocess
from pathlib import Path

ENTRY_TIME=time.perf_counter()
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
PACKAGE=HERE.parent
RESULTS=PACKAGE/"results"
SUMMARY="q0_benchmark_summary.json"


def jsonable(value):
    import numpy as np
    if isinstance(value,dict):
        return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):
        return [jsonable(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer):
        return int(value)
    if isinstance(value,np.bool_):
        return bool(value)
    return value


def dump(path,data):
    path.write_text(json.dumps(jsonable(data),allow_nan=False,separators=(",",":")),encoding="utf-8")


def supervisor():
    import psutil
    start=ENTRY_TIME
    launcher=psutil.Process()
    previous={}
    if (RESULTS/SUMMARY).exists():
        previous=json.loads((RESULTS/SUMMARY).read_bytes())
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    child=subprocess.Popen([sys.executable,"-B",__file__,"--worker",*sys.argv[1:]],env=env)
    target=psutil.Process(child.pid)
    peak=tree_peak=0
    while child.poll() is None:
        try:
            mem=target.memory_info()
            peak=max(peak,mem.rss,getattr(mem,"peak_wset",0))
            tree_peak=max(tree_peak,mem.rss+launcher.memory_info().rss)
        except psutil.NoSuchProcess:
            break
        time.sleep(.025)
    if child.wait():
        raise SystemExit(child.returncode)
    worker_finished=time.perf_counter()-start
    s=json.loads((RESULTS/SUMMARY).read_bytes())
    history=previous.get("timings",{}) if previous.get("code_sha256")==s["code_sha256"] and previous.get("source_hashes")==s["source_hashes"] else {}
    key="cold" if s["cache_rebuilt"] else "warm"
    tmp=RESULTS/(SUMMARY+".tmp")
    # Stamp the budget after writing the full numeric payload. Only the small
    # timing footer and atomic rename remain outside this end-to-end measurement.
    with tmp.open("w",encoding="utf-8") as out:
        out.write(json.dumps(s,allow_nan=False,separators=(",",":"))[:-1])
        out.flush()
        tree_peak=max(tree_peak,launcher.memory_info().rss)
        history[key]=dict(worker_lifecycle_s=worker_finished,end_to_end_s=time.perf_counter()-start,
                          peak_rss_bytes=peak,sampled_tree_peak_rss_bytes=tree_peak,
                          max_alignment_s=s["max_alignment_s"])
        passed={k:v["end_to_end_s"]<120 and max(v["peak_rss_bytes"],v["sampled_tree_peak_rss_bytes"])<1_000_000_000
                and v["max_alignment_s"]<3 for k,v in history.items()}
        out.write(',"timings":'+json.dumps(history)+',"budget_pass":'+json.dumps(passed)+'}')
    tmp.replace(RESULTS/SUMMARY)
    print(key,history[key], "budget_pass",passed,flush=True)


if __name__=="__main__" and "--worker" not in sys.argv:
    # One producer owns the manifest/CSV generation at a time. The OS
    # releases this advisory lock if the supervisor exits unexpectedly.
    lock_dir=PACKAGE.parents[2]/".cache/q0-hyx"
    lock_dir.mkdir(parents=True,exist_ok=True)
    with (lock_dir/"q0_run.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        supervisor()
    raise SystemExit

from concurrent.futures import ThreadPoolExecutor
import shutil
from functools import lru_cache
import numpy as np
import pandas as pd
from align_q0 import CONFIG, align_all, blind_align, dtw, p0_clock_with_audit
from benchmark_q0 import Case, cases, synthetic_heat, alias_cases
from features_q0 import CHANNELS, BlindQueryInput, FullQueryInput, smooth_supported, transform
from io_q0 import CACHE, verified_heats, digest, atomic_npz
from templates_q0 import DENSE, build, pool
from score_q0 import prepare, score, labels, landmarks, paired


def score_case(case,tpl):
    q=case.query()
    fits,scales=align_all(q,tpl)
    prepared=prepare(case)
    truth=case.truth
    keep=case.keep
    n=len(keep)
    ratio=n/(1+np.count_nonzero(np.diff(q.cum_o2)>0))
    # Fixed thirds of the undeleted parent heat, including endpoint-loss cases.
    thirds=np.bincount(np.minimum(2,(3*truth/case.heat.t_phys[-1]).astype(int)),minlength=3)
    common=dict(heat=case.heat.id,campaign=case.heat.group,suite=case.suite,pattern=case.pattern,
                rep=case.rep,case_id=case.key,truth_kind="synthetic_wall" if case.heat.id>=100 else "dense_P0",
                n_keep=n,rows_per_update=ratio,tertile_rows="|".join(map(str,thirds)),
                row_kind="replicate",training_ids="|".join(map(str,tpl.train)),config=CONFIG)
    rows=[]
    injection,native=labels(case)
    audit=p0_clock_with_audit(q)[1]
    common.update(rows_per_update=float(ratio),update_count=int(np.count_nonzero(np.diff(q.cum_o2)>0)),
                  surviving_single_fraction=audit.single.mean() if audit is not None and len(audit.single) else None,
                  tertile_density="|".join(f"{v/(case.heat.t_phys[-1]/1.5):.5f}" for v in thirds),
                  observed_start_s=truth[0],observed_end_s=truth[-1],parent_end_s=case.heat.t_phys[-1])
    for name,fit in fits.items():
        rows.append(dict(common,method=name,status=fit.status,runtime_s=fit.seconds,**score(case,fit,prepared)))
    arrays=dict(keep=keep,truth=truth,paths=np.stack([f.path if f.path is not None else
                            np.full(n,np.nan) for f in fits.values()]),
                inj=injection,native=native,signals=np.column_stack((q.cum_o2,q.blind.co2,q.blind.co,
                                               q.blind.r_na_tot,q.blind.r_k_tot)))
    for name,fit in fits.items():
        if fit.raw is not None:
            arrays["pre_"+name]=fit.raw
    return rows,arrays,list(fits),scales


def permuted_landmarks(q,tpl,fits,seed):
    rng=np.random.default_rng(seed)
    idx=np.arange(len(q.co))
    for section in np.split(idx,[int(.30*len(idx)),int(.72*len(idx))]):
        rng.shuffle(section)
    x,_=transform(q,tpl.scales)
    expanded=dict(fits)
    for name,sl,rc in [("Gas_DTW",slice(0,2),slice(1,3)),("Opt_DTW",slice(2,4),slice(3,5))]:
        expanded[name+"_permuted"]=dtw(x[idx,sl],tpl.x[:,rc],tpl.var[rc],tpl.t,.005)
    return landmarks(q,tpl,expanded)


def inventory(h,fits):
    clock=p0_clock_with_audit(h.raw)[1]
    rows=[]
    for j,(left,right) in enumerate(zip(clock.updates[:-1],clock.updates[1:])):
        if clock.single[j]:
            continue
        dv=h.raw.cum_o2[right]-h.raw.cum_o2[left]
        for edge in range(left,right):
            plateau=310.<=.5*(clock.time[edge]+clock.time[edge+1])<=560.
            row=dict(heat=h.id,heat_no=h.name,plc_update_id=j,update_left=left,update_right=right,
                     row_edge_id=edge,row_left=edge,row_right=edge+1,delta_volume_m3=dv,
                     burst_gt15=bool(dv>15),p0_update_s=clock.dt[j],p0_update_lo_s=clock.dt_lo[j],
                     p0_update_hi_s=clock.dt_hi[j],p0_edge_s=clock.time[edge+1]-clock.time[edge],
                     p0_edge_lo_interpolated_s=clock.dt_lo[j]/(right-left),
                     p0_edge_hi_interpolated_s=clock.dt_hi[j]/(right-left),
                     p0_t_before=clock.time[edge],p0_t_after=clock.time[edge+1],
                     attribution="held_row_interpolated" if right-left>1 else "single_row_interval",
                     blind_resolution="unresolved_plateau" if plateau else "coarse_window_only")
            for method in ["O2_Template_Inv","P2b_Full","B0_RowLinear","P2a_COW_Anchored","P2b_Blind"]:
                t=fits[method].path
                row[method+"_update_s"]=t[right]-t[left] if t is not None else None
                row[method+"_edge_s"]=t[edge+1]-t[edge] if t is not None else None
            rows.append(row)
    return rows


def summarize(rows):
    # First reduce repeat masks within each heat. Aggregate with equal heat weights.
    df=pd.DataFrame(rows)
    keys=["truth_kind","suite","pattern","method"]
    metrics=[c for c in df.select_dtypes("number") if c not in ["heat","suite"]]
    means=df.groupby(keys+["heat"],as_index=False)[metrics].mean()
    means["row_kind"]="heat_mean"
    summary=means.groupby(keys,as_index=False)[metrics].mean()
    summary["row_kind"]="heat_balanced_mean"
    merged=pd.concat([df,means,summary],ignore_index=True)
    comparisons={}
    for (truth,pattern),part in means.groupby(["truth_kind","pattern"]):
        if truth!="dense_P0":
            continue
        comparisons[pattern]={m:paired(part,m,"B0_RowLinear") for m in
                              ["P1_Blind","P2a_COW_Pure","P2a_COW_Anchored","P2b_Blind","Gas_DTW","Opt_DTW"]}
    s=summary[summary.truth_kind=="dense_P0"].pivot(index="pattern",columns="method",values="rmse_abs")
    clean=s.loc["sensor_clean"]
    fusion={}
    for p in ["sensor_gain_varying","sensor_low_singles","sensor_gain_constant"]:
        fusion[p]={}
        for ref in ["O2_Template_Inv","O2_Only_DTW"]:
            gain=1-s.loc[p,"P2b_Full"]/s.loc[p,ref]
            penalty=clean.P2b_Full-clean[ref]
            part=means[(means.pattern==p)&(means.truth_kind=="dense_P0")]
            detail=paired(part,"P2b_Full",ref)
            fusion[p][ref]=dict(gain=gain,clean_penalty_s=penalty,passed=gain>=.15 and penalty<=.5,
                                delta_s_by_heat=detail["delta_s_by_heat"])
    p0={}
    for pattern,g in means[(means.method=="P0_IVS_Clock")&(means.truth_kind=="dense_P0")].groupby("pattern"):
        f=g.inj4_f1.mean()
        totals=g[["inj4_tp","inj4_fp","inj4_fn"]].sum()
        denominator=2*totals.inj4_tp+totals.inj4_fp+totals.inj4_fn
        p0[pattern]=dict(mean_rmse_s=g.rmse_abs.mean(),worst_rmse_s=g.rmse_abs.max(),
                         below_5s=int((g.rmse_abs<5).sum()),mean_injected_f1_4=f,
                         pooled_injected_f1_4=2*totals.inj4_tp/denominator if denominator else None,
                         heats_with_injected_events=int((g.inj4_tp+g.inj4_fn>0).sum()),
                         passed=g.rmse_abs.mean()<=2.5 and (g.rmse_abs<5).sum()>=8 and f>=.8)
    return merged,summary,dict(blind= comparisons,full_fusion=fusion,p0_reference_stability=p0)


def interface_checks(case,tpl):
    """Producer-side regression guards for the estimator/evaluator boundary."""
    from dataclasses import fields, replace
    from align_q0 import _asymmetric, _cow
    blind=case.query().blind
    fits,_=blind_align(blind,tpl)
    hidden=np.ones(len(case.heat.t_phys),dtype=bool)
    hidden[case.keep]=False
    def poison(x):
        y=x.copy()
        y[hidden]=1e8
        return y
    orig=case.heat.raw.blind
    perturbed=BlindQueryInput(*(poison(x) for x in (orig.co2,orig.co,orig.r_na_tot,orig.r_k_tot)))
    # Change every O2 reading and evaluator-only timestamp; preserve frozen mask.
    bad_heat=replace(case.heat,raw=FullQueryInput(perturbed,np.zeros(len(hidden))),
                     t_phys=np.arange(len(hidden),dtype=float)*7.)
    other,_=blind_align(replace(case,heat=bad_heat).query().blind,tpl)
    flat=np.zeros((3,2))
    weights=np.array([.5,.5])
    unreachable=_asymmetric(flat,np.zeros((60,2)),weights,1.,90.,1.,.005)
    cow_fail=_cow(np.zeros((30,2)),np.zeros((3,2)),weights,1.,2.5)
    result=dict(typed_fields=[f.name for f in fields(blind)],
                fresh_contiguous_indices=np.array_equal(blind.index,np.arange(len(case.keep))),
                max_blind_change_s=max(float(np.max(abs(f.path-other[m].path))) for m,f in fits.items()),
                dtw_rejects_unreachable=not len(unreachable),
                cow_rejects_unreachable=not len(cow_fail))
    if not (result["fresh_contiguous_indices"] and result["max_blind_change_s"]<=1e-9 and
            result["dtw_rejects_unreachable"] and result["cow_rejects_unreachable"]):
        raise AssertionError(result)
    return result


def main():
    start=time.perf_counter()
    heats,cold,key=verified_heats("--cold" in sys.argv)
    synthetic=[synthetic_heat(i) for i in range(1,4)]
    @lru_cache(None)
    def template(ids,phase="t_phys",duration="t_phys",grid=1.,scaling="query",smooth=False):
        return build(heats,ids,phase,duration,grid,scaling,smooth)
    def primary(h):
        return template(pool(heats,h.id,h.group,"all"))
    # Compile every numerical kernel before timing individual alignments.
    warmcase=Case(heats[1],0,"warmup","0",np.arange(0,len(heats[1].t_phys),4))
    before_jit=time.perf_counter()
    align_all(warmcase.query(),primary(heats[1]))
    initialization_s=time.perf_counter()-before_jit
    designed=[c for h in [*(heats[a] for a in DENSE),*synthetic] for c in cases(h,heats[5])]
    designed.extend(alias_cases())
    # Build immutable templates serially and share them across folds.
    jobs=[(c,primary(c.heat)) for c in designed]
    arrays,manifest,records,scaling_log={},{},[],{}
    workers=min(5,os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for c,(rows,art,methods,scales) in zip(designed,executor.map(lambda job:score_case(*job),jobs)):
            records.extend(rows)
            arrays.update({c.key+"_"+k:v for k,v in art.items()})
            manifest[c.key]=dict(method_order=methods,arrays=list(art),heat=c.heat.id,
                                 training_ids=primary(c.heat).train,case=c.pattern,rep=c.rep,sensor=c.sensor)
            scaling_log[c.key]=scales
    print("Benchmark finished",len(designed),"cases",round(time.perf_counter()-start,2),"s",flush=True)
    inventory_rows,actual,cross,sensitivity,grid_checks=[],{}, {},[],[]
    max_runtime=max(r["runtime_s"] for r in records)
    for h in heats.values():
        tpl=primary(h)
        fits,scale=align_all(h.raw,tpl)
        max_runtime=max(max_runtime,max(f.seconds for f in fits.values()))
        k=f"h{h.id}_observed"
        arrays[k+"_paths"]=np.stack([f.path for f in fits.values()])
        arrays[k+"_truth"]=h.t_phys
        arrays[k+"_raw_signals"]=np.column_stack([h.raw.cum_o2,h.raw.blind.co2,h.raw.blind.co,
                                                h.raw.blind.r_na_tot,h.raw.blind.r_k_tot])
        manifest[k]=dict(method_order=list(fits),training_ids=tpl.train,arrays=["paths","truth","raw_signals"],
                         signal_order=["cum_o2","co2","co","r_na_tot","r_k_tot"])
        for name,fit in fits.items():
            if fit.raw is not None:
                arrays[k+"_pre_"+name]=fit.raw
                manifest[k]["arrays"].append("pre_"+name)
        inventory_rows.extend(inventory(h,fits))
        p0,clock=p0_clock_with_audit(h.raw)
        actual[h.id]=dict(**h.meta,training_ids=tpl.train,phase_axis=tpl.phase,duration_source=tpl.duration,
                          template_duration_s=tpl.t[-1],config=CONFIG,
                          operational=None if p0.status.startswith("unresolved") else "P0_IVS_Clock",
                          operational_duration_source="within_heat_local_tick_envelope",
                          p0_status=p0.status,p0_lo=clock.bracket_time("lo"),p0_hi=clock.bracket_time("hi"),
                          paths={name:f.path for name,f in fits.items()},statuses={name:f.status for name,f in fits.items()})
        cross[h.id]=dict(landmarks=permuted_landmarks(h.raw.blind,tpl,fits,999+h.id),scaling=scale)
        if h.id==5:
            ix=np.array([0,248,467,751])
            axes={"Nominal":h.t_nom,**{m:f.path for m,f in fits.items()}}
            gas=h.raw.blind.co2+.5*h.raw.blind.co
            cross[5]["comparison"]={m:dict(tertile_s=np.diff(t[ix]),indices=ix,
                         o_ratio=np.trapezoid(gas,t)/np.ptp(h.raw.cum_o2),
                         rmse_to_P0=np.sqrt(np.mean((t-h.t_phys)**2)),dt47_s=t[48]-t[47]) for m,t in axes.items()}
        for kind in ("all","same","size_matched"):
            ids=pool(heats,h.id,h.group,kind)
            for phase in ("t_phys","t_nom"):
                for dur in ("t_phys","t_nom"):
                    ref=template(ids,phase,dur)
                    ff,_=blind_align(h.raw.blind,ref)
                    skey=f"h{h.id}_template_{kind}_{phase}_{dur}"
                    arrays[skey+"_paths"]=np.stack([fit.path for fit in ff.values()])
                    manifest[skey]=dict(method_order=list(ff),arrays=["paths"],training_ids=ids)
                    max_runtime=max(max_runtime,max(f.seconds for f in ff.values()))
                    sensitivity.append(dict(heat=h.id,pool=kind,ids=ids,phase=phase,duration=dur,
                         campaign=h.group,T_ref=ref.t[-1],rmse={m:float(np.mean((f.path-h.t_phys)**2)**.5)
                                                        for m,f in ff.items()}))
    # Repeat the four suites on the fine grid. The 1 s reference scores are
    # reused verbatim, with the same held-out data, masks and endpoint semantics.
    coarse={(r["case_id"],r["method"]):r for r in records}
    observed=[]
    for h in heats.values():
        c=Case(h,0,"observed","0",np.arange(len(h.t_phys)))
        observed.append(c)
        prepared=prepare(c)
        for method,fit in align_all(c.query(),primary(h))[0].items():
            coarse[c.key,method]=score(c,fit,prepared)
    def grid_control(c):
        high,_=align_all(c.query(),template(primary(c.heat).train,grid=.5))
        prep=prepare(c)
        pairs=[]
        for method,fit in high.items():
            a=coarse[c.key,method]
            b=score(c,fit,prep)
            common=dict(heat=c.heat.id,case_id=c.key,pattern=c.pattern,method=method,
                        truth_kind="synthetic_wall" if c.heat.id>=100 else "dense_P0")
            if "rmse_abs" not in a or not b:
                pairs.append(dict(common,status=fit.status,passed=None))
                continue
            dr=b["rmse_abs"]-a["rmse_abs"]
            df=b["inj4_f1"]-a["inj4_f1"]
            pairs.append(dict(common,delta_rmse_s=dr,delta_f1=df,
                        delta_slope={f"{prefix}w{w}_{metric}":b[f"{prefix}w{w}_{metric}"]-a[f"{prefix}w{w}_{metric}"]
                                     for prefix in ("","pre_") for w in (5,10,20)
                                     for metric in ("under","over","log50","log95","longest_s")
                                     if b[f"{prefix}w{w}_{metric}"] is not None and a[f"{prefix}w{w}_{metric}"] is not None},
                        passed=abs(dr)<=1 and abs(df)<=.05))
        fine_arrays=dict(paths=np.stack([f.path if f.path is not None else np.full(len(c.keep),np.nan)
                                        for f in high.values()]))
        fine_arrays.update({"pre_"+m:f.raw for m,f in high.items() if f.raw is not None})
        return pairs,list(high),fine_arrays,max(f.seconds for f in high.values())
    grid_cases=designed+observed
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for c,(rows,names,art,mt) in zip(grid_cases,executor.map(grid_control,grid_cases)):
            grid_checks.extend(rows)
            skey=c.key+"_grid05"
            arrays.update({skey+"_"+k:v for k,v in art.items()})
            manifest[skey]=dict(method_order=names,arrays=list(art),training_ids=primary(c.heat).train,
                                evaluator_entry=f"h{c.heat.id}_observed" if c.suite==0 else c.key)
            max_runtime=max(max_runtime,mt)
    # Support-aware smoothing is an evaluator-labelled sensitivity. The
    # headline blind estimator never receives these extra boundary labels.
    controls=[c for c in designed if c.heat.id<100 and
              ((c.pattern=="att5_rhythm_realistic" and c.rep=="0") or
               c.pattern=="contiguous_blackout_plateau" or
               (c.pattern=="stage_uneven_sparse_forward" and c.rep=="2026"))]
    controls.append(Case(heats[5],0,"observed","0",np.arange(len(heats[5].t_phys))))
    controls_out=[]
    def control(c):
        tpl=primary(c.heat)
        q=c.query()
        u=np.linspace(0,1,len(c.keep))
        breaks=(np.diff(c.keep)>1)|(np.diff(c.truth)>.75)
        variants,artifacts=[],{}
        mt=0.
        for scaling in ("query","train"):
            for smoothing in (False,True):
                ref=template(tpl.train,scaling=scaling,smooth=smoothing)
                blind=smooth_supported(q.blind,u,breaks) if smoothing else q.blind
                ff,diagnostics=blind_align(blind,ref)
                label=f"{c.key}_{scaling}_{'supported' if smoothing else 'raw'}"
                artifacts[label]=np.stack([f.path for f in ff.values()])
                mt=max(mt,max(f.seconds for f in ff.values()))
                variants.append(dict(heat=c.heat.id,pattern=c.pattern,scaling=scaling,
                                 artifact=label,method_order=list(ff),support_oracle=smoothing,scales=diagnostics,
                                 rmse={m:np.mean((f.path-c.truth)**2)**.5 for m,f in ff.items()}))
        base,_=blind_align(q.blind,tpl)
        return variants,artifacts,mt,permuted_landmarks(q.blind,tpl,base,517+c.heat.id)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for c,(vv,art,mt,landmark) in zip(controls,executor.map(control,controls)):
            arrays.update(art)
            for v in vv:
                manifest[v["artifact"]]=dict(method_order=v["method_order"],exact_array_key=v["artifact"])
            cross[c.heat.id].setdefault("deletion_landmarks",{})[c.key]=landmark
            controls_out.extend(vv)
            max_runtime=max(max_runtime,mt)
    frame,agg,gates=summarize(records)
    grid_df=pd.DataFrame(grid_checks)
    gate_grid=grid_df.groupby(["truth_kind","pattern","method","heat"])[["delta_rmse_s","delta_f1"]].mean()
    gate_grid=gate_grid.groupby(level=[0,1,2]).mean()
    gates["grid"]=[dict(truth_kind=t,pattern=p,method=m,mean_delta_rmse_s=r.delta_rmse_s,mean_delta_f1=r.delta_f1,
                        passed=bool(abs(r.delta_rmse_s)<=1 and abs(r.delta_f1)<=.05) if pd.notna(r.delta_rmse_s) else None)
                   for (t,p,m),r in gate_grid.iterrows()]
    gates["selection"]="Fixed methods evaluated separately. No adaptive switching policy deployed."
    alias=[r for r in records if r["heat"]>=201 and r["method"]=="P0_IVS_Clock"]
    gates["alias_abstention"]=all(r["status"].startswith("unresolved:") for r in alias)
    gates["interfaces"]=interface_checks(designed[0],primary(designed[0].heat))
    def primary_path(a,pattern,method):
        entry=f"h{a}_{pattern}_0"
        return arrays[entry+"_paths"][manifest[entry]["method_order"].index(method)]
    gates["scale_invariance_max_path_delta_s"]=max(np.max(abs(
        primary_path(a,"sensor_clean","P0_IVS_Clock")-primary_path(a,"sensor_gain_constant","P0_IVS_Clock")))
        for a in DENSE)
    p0rows=frame[(frame.row_kind=="replicate")&(frame.method=="P0_IVS_Clock")]
    gates["p0_audit_by_pattern"]=[dict(truth_kind=t,pattern=p,queries=len(g),
           unresolved=int(g.status.str.startswith("unresolved").sum()),
           uncertain=int(g.status.str.startswith("uncertain").sum()),
           mean_diagnostic_rmse_s=g.rmse_abs.mean(),
           conditional_only_rmse_s=g.rmse_abs[g.status.str.startswith("conditional")].mean())
           for (t,p),g in p0rows.groupby(["truth_kind","pattern"])]
    summary=dict(config=CONFIG,source_hashes=key["sources"],code_sha256={p.name:digest(p) for p in HERE.glob("*.py")},
                 cache_rebuilt=cold,case_count=len(designed),workers=workers,max_alignment_s=max_runtime,
                 initialization_s=initialization_s,
                 timing_protocol="Separate processes; cold rebuilds raw verified cache, warm rechecks all raw hashes. Both include imports, JIT, scoring and exports. Alignment latency after JIT; fusion includes component alignment costs.",
                 truth_kinds={"dense_P0":"Undeleted P0 estimator; deletion stability only.",
                              "synthetic_wall":"Independent simulator or analytic hardware timestamps."},
                 thresholds_missing_seconds=[3,4,6,10],match_tolerance_midpoint_s=2,
                 alias_policy="An unresolved P0 numeric path is exported for failure measurement only; it is ineligible for operational use.",
                 configurations=dict(primitive_gas=["co2","co"],raw_optics=True,band_s=90,jump_cap_s=42,
                     blind_optical_weight=.25,full_gas_weight_range=[0,.2],cow_segments=24,cow_alpha=[0,2.5],
                     seeds=[2026,3091,4177],outer_fold="one heat",calibration="training heat median endpoint"),
                 event_policy="One-to-one per label family. Candidate excess over 0.5 s; injected exposure from first removed sample to next retained. Native PLC excess above nominal row span. Empty/empty F1=1; TP/FP/FN retained.",
                 windows="Disjoint equal-duration truth bins. Slope excludes bracketing spans >2 window widths; log floor 1e-9. Window20 missing duration includes complete unsupported bins.",
                 sensitivity_scope="Pool x phase x duration on all ten intact queries. Paired grids on all masks and intact heats. Scaling and support oracle on three representative masks per outer heat plus intact Att5.",
                 gates=gates,template_sensitivity=sensitivity,grid_pairs=grid_checks,preprocessing_sensitivity=controls_out,
                 channels=CHANNELS,scaling_diagnostics=scaling_log,
                 synthetic_and_degraded=agg[agg.suite==4][["truth_kind","pattern","method","rmse_abs","end_error_s","inj4_f1"]].to_dict("records"))
    RESULTS.mkdir(exist_ok=True)
    stage=CACHE/f"stage_{os.getpid()}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True,exist_ok=True)
    try:
        frame.to_csv(stage/"q0_blind_deletion_benchmark.csv",index=False,float_format="%.9g")
        frame[frame.pattern.str.startswith("endpoint_loss")].to_csv(stage/"q0_endpoint_loss.csv",index=False,float_format="%.9g")
        inv=pd.DataFrame(inventory_rows)
        for name,table in [("all10",inv),("att5",inv[inv.heat==5])]:
            table.to_csv(stage/f"q0_{name}_gap_inventory.csv",index=False,float_format="%.10g")
        dump(stage/"q0_cross_modal_corroboration.json",dict(config=CONFIG,heats=cross,
             permutation="Shuffle fitting modality within fixed row-progress [0,.30,.72,1] stages; held-out landmark unchanged.",
             calibration="Supplied oxygen-assisted seg0; training axes use dense P0. O_ratio includes target oxygen."))
        dump(stage/"q0_timebase_handoff.json",dict(offline_only=True,
             q3_online_prohibition="Q3 online inference must not consume Q0 paths, full-heat scales, endpoints or two-sided clocks.",
             segment_provenance="Q1 oxygen and gas break map checked by Q2 extract_segments; all paths restricted to seg0.",
             p0_brackets="Conditional jump-envelope sensitivity; not confidence intervals.",heats=actual))
        from timebase_q0 import export_segments
        export_segments(stage/"q0_preprocessed_segments.npz")
        atomic_npz(stage/"q0_run_artifacts.npz",arrays)
        dump(stage/"q0_run_artifacts_manifest.json",dict(config=CONFIG,source_hashes=key["sources"],
             npz_sha256=digest(stage/"q0_run_artifacts.npz"),entries=manifest,
             signal_order=["cum_o2","co2","co","r_na_tot","r_k_tot"],
             event_columns=["left_native_row","right_native_row","missing_seconds"],grid="seconds from parent segment origin"))
        dump(stage/SUMMARY,summary)
        for path in stage.iterdir():
            if path.name!=SUMMARY:
                path.replace((CACHE if path.name.startswith("q0_run_artifacts") else RESULTS)/path.name)
        (stage/SUMMARY).replace(RESULTS/SUMMARY)
    finally:
        shutil.rmtree(stage,ignore_errors=True)
    print("Worker outputs ready",round(time.perf_counter()-start,2),"s",flush=True)


if __name__=="__main__":
    main()
