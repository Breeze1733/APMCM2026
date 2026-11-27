import sys
sys.dont_write_bytecode = True

import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import hashlib
import json
import pickle
import subprocess
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from models_q3 import A_BASE,A_MAIN,A_BLEND,B_O2,B_BASE,B_MAIN,MOE,OnlinePredictor

PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT.parents[2]
CACHE=ROOT/".cache/q3-hyx"
RESULTS=PROJECT/"results"
MODES=(A_BASE,A_MAIN,A_BLEND,B_O2,B_BASE,B_MAIN,"A+C","MoE+C","B+C",MOE)
SOFT={"A+C":A_MAIN,"MoE+C":MOE,"B+C":B_MAIN}


def replay(bundle,mode,wl,group,frames,volume,gas,phase=0.,period=30.,stop=False,benchmark=False):
    model=OnlinePredictor(bundle,mode,wl,group,period,phase,stop)
    n=len(frames)
    y=np.empty((n,2));valid=np.empty(n,bool);read=np.empty(n,bool)
    weights=np.empty((n,2,len(bundle.experts)) if mode in (MOE,"MoE+C") else (n,0));timing=[]
    oxygen_legal=mode.startswith("Q3-B") or mode=="B+C"
    for k,frame in enumerate(frames):
        start=time.perf_counter_ns() if benchmark else 0
        v=volume[k] if oxygen_legal else None
        sample=gas[k] if model.wants_read(v) else None
        y[k],valid[k],read[k],weights[k]=model.step(frame,v,sample)
        if benchmark and k>=16:timing.append((time.perf_counter_ns()-start)*1e-6)
    return (y,valid,read,weights),timing


def same(a,b):
    maximum=0.
    for x,y in zip(a,b):
        if x.size:
            maximum=max(maximum,float(np.max(np.abs(x.astype(float)-y.astype(float)))))
        np.testing.assert_array_equal(x,y)
    return maximum


def worker():
    # The worker receives raw rows and frozen coefficients. Reject scorer imports
    # and attempts to open offline mappings, labels, results or cached predictions.
    forbidden=("data_bridge_q3","training_q3","complementarity_q3","run_q3")
    def guard(event,args):
        if event=="import" and args[0] in forbidden:
            raise RuntimeError(f"scorer import during replay: {args[0]}")
        if event=="open" and isinstance(args[0],(str,bytes,os.PathLike)):
            path=os.fsdecode(args[0]).replace("\\","/").lower()
            if any(marker in path for marker in ("/q0/","/q1/results","/q2/","/results/q3_","/trace_")):
                raise RuntimeError("offline access during isolated replay")
    sys.addaudithook(guard)
    assert not set(forbidden).intersection(sys.modules)
    rng=np.random.default_rng(2718)
    audits={};latency={};tested=0;maximum=0.;no_probe=0.
    for h in range(1,11):
        with (CACHE/f"fold_{h:02d}.pkl").open("rb") as f:bundle=pickle.load(f)
        path,=(ROOT/".cache/q1-hyx/raw").glob(f"att{h:02d}_*.npz")
        with np.load(path) as z:
            wl,frames,vol=z["wavelengths"],z["intensity"],z["cum_o2"]
            gas=np.column_stack((z["co2"],z["co"]))
        group=path.stem.split("_")[1][:2];n=len(frames)
        out={}
        for mode in MODES:
            original,durations=replay(bundle,mode,wl,group,frames,vol,gas,benchmark=True)
            y,valid,reads,weights=original
            # Independent scheduler oracle expressed in integer receipt rows.
            expect=(np.arange(n)%60==0) if mode.endswith("+C") else np.zeros(n,bool)
            np.testing.assert_array_equal(expect,reads)
            assert np.all(valid) and np.isfinite(y).all() and y.min()>=0
            if mode in (MOE,"MoE+C"):
                np.testing.assert_allclose(weights.sum(axis=2),1.,atol=1e-12,rtol=0.)
            changed_gas=gas.copy()
            changed_gas[~reads]=rng.normal(800,100,(int((~reads).sum()),2))
            changed_vol=vol if mode.startswith("Q3-B") or mode=="B+C" else rng.normal(-500,200,n)
            modified,_=replay(bundle,mode,wl,group,frames,changed_vol,changed_gas)
            maximum=max(maximum,same(original,modified))
            for m in (11,n//2,n-9):
                # A short appended suffix changes every future channel, including spectra.
                count=min(7,n-m)
                altered=np.concatenate((frames[:m],np.bitwise_xor(frames[m:m+count],65535)))
                vv=changed_vol[:m+count].copy(); vv[m:]+=321
                gg=changed_gas[:m+count].copy(); gg[m:]-=432
                suffix,_=replay(bundle,mode,wl,group,altered,vv,gg)
                maximum=max(maximum,same(tuple(a[:m] for a in original),tuple(a[:m] for a in suffix)))
                tested+=1
            # Also demonstrate prefix replay with a literal truncated input.
            prefix,_=replay(bundle,mode,wl,group,frames[:73],vol[:73],gas[:73])
            maximum=max(maximum,same(tuple(a[:73] for a in original),prefix))
            if mode.endswith("+C") and h in (5,6):
                for period,phase,stop in [(0.5,0.125,False),(15.,3.75,False),
                                           (60.,15.,False),(120.,90.,False),
                                           (30.,7.5,True),(np.inf,0.,False)]:
                    args=dict(period=period,phase=phase,stop=stop)
                    reference,_=replay(bundle,mode,wl,group,frames,vol,gas,**args)
                    corrupted=gas.copy()
                    skipped=~reference[2]
                    corrupted[skipped]=rng.normal(800,100,(int(skipped.sum()),2))
                    trial,_=replay(bundle,mode,wl,group,frames,changed_vol,corrupted,**args)
                    maximum=max(maximum,same(reference,trial))
            latency.setdefault(mode,[]).extend(durations)
            out[mode]=y
            if mode==MOE:out["weights"]=weights
        for mode,soft in SOFT.items():
            (pred,valid,reads,_),_=replay(bundle,mode,wl,group,frames,vol,gas,period=np.inf)
            assert valid.all() and not reads.any()
            no_probe=max(no_probe,same((pred,),(out[soft],)))
        np.savez(CACHE/f"independent_{h:02d}.npz",**out)
        audits[h]=dict(rows=n,modes=len(MODES))
    assert maximum==no_probe==0.
    result=dict(tested_suffixes=tested,heats=audits,max_abs_diff=maximum,no_probe_max_abs_diff=no_probe,latency_ms={
        m:dict(n=len(x),mean=float(np.mean(x)),p95=float(np.percentile(x,95)),maximum=float(np.max(x)))
        for m,x in latency.items()})
    (CACHE/"isolated_replay.json").write_text(json.dumps(result))


def verify():
    from PIL import Image
    import pandas as pd
    from data_bridge_q3 import snapshot,PROTECTED
    checks={}
    detail={}
    def check(name,callback):
        try:
            detail[name]=callback()
            checks[name]="PASS"
        except Exception as exc:
            checks[name]="FAIL"
            detail[name]=f"{type(exc).__name__}: {exc}"
    def require(condition,message):
        if not condition:raise AssertionError(message)
    manifest=json.loads((RESULTS/"q3_summary.json").read_text())
    per=pd.read_csv(RESULTS/"q3_loho_per_heat.csv")
    summary=pd.read_csv(RESULTS/"q3_loho_summary.csv")

    def offline_fixtures():
        # Independent integral map via Brent root finding on the exact primitive.
        from scipy.optimize import brentq
        from data_bridge_q3 import OfflineAlignment,raw_streams,load_contracts,FIXTURES
        a=OfflineAlignment(raw_streams());plugs=load_contracts();result={}
        for (h,seg),expected in FIXTURES.items():
            s=a.segments[h,seg];t=s["t"];p=plugs[h];flow=s["fit"].o2
            end=t[-1]-p["tau0"]
            def F(x):return float(flow.volume(x)+p["q0"]*x)
            count=0;inside=0
            for start in t:
                goal=F(start)+p["V_eff"]
                if start>end or F(end)<goal:continue
                d=p["tau0"]+brentq(lambda q:F(q)-goal,start,end)
                j=np.searchsorted(t,d)
                inside+=1
                count+=int(np.min(abs(t-d))<1e-9 or (0<j<len(t) and t[j]-t[j-1]<=2.5))
            require((count,len(t))==expected,f"{h}/{seg}: {count}/{len(t)}")
            subset=per[(per.heat==h)&(per.segment==seg)]
            require((subset.supported==count).all() and (subset.in_range==inside).all(),"CSV support mismatch")
            result[f"{h}/{seg}"]=[count,len(t),inside]
        return result

    def run_worker():
        subprocess.run([sys.executable,"-B",__file__,"--online-worker"],check=True,cwd=ROOT)
        return json.loads((CACHE/"isolated_replay.json").read_text())

    def feature_fixtures():
        from scipy.interpolate import BSpline
        from features_q3 import trajectory,oxygen_features,CausalOxygenFeatureExtractor
        rng=np.random.default_rng(408)
        raw=rng.normal(size=(100,29))
        bounds=np.array([-.6,.8,0.,1.,.1])
        values=raw[:,[27,20,24,25]].copy()
        values[:,0]=np.clip(values[:,0],*bounds[:2])
        want=np.zeros((len(raw),2,4))
        # Direct weighted population variance, including the first observation's
        # surviving mass; independent of the recursive mean/variance implementation.
        for n in range(len(raw)):
            for j,half in enumerate((10,40)):
                decay=2**(-1/half)
                w=(1-decay)*decay**np.arange(n,-1,-1)
                w[0]=decay**n
                x=values[:n+1]
                want[n,j]=np.sqrt(np.average((x-np.average(x,axis=0,weights=w))**2,axis=0,weights=w))
        actual=trajectory(raw,bounds)
        assert actual.shape==(len(raw),74)
        np.testing.assert_allclose(actual[:,66:],want.reshape(-1,8),atol=2e-14,rtol=0.)
        knots=np.r_[np.zeros(4),np.linspace(0,3700,12)[1:-1],np.full(4,3700.)]
        v=np.r_[-2.,0.,1.,1.,np.arange(2.,35.),np.linspace(35,3800,51),0.,0.,2.,np.arange(2.,28.),1700.]
        oxygen=oxygen_features(v)
        basis=BSpline(knots,np.eye(14),3)(np.clip(v,0,3700))
        np.testing.assert_allclose(oxygen[:,:14],basis,atol=2e-14,rtol=0.)
        for k in range(len(v)):
            resets=np.flatnonzero(np.diff(v[:k+1])<0)+1
            start=int(resets[-1]) if len(resets) else 0
            left=max(start,k-12)
            q=(v[k]-v[left])*2/(k-left) if k-left>=2 else 0.
            above=np.flatnonzero(v[start:k+1]>1.)
            dt=(k-start-above[0])/2 if len(above) else 0.
            ratio=min(2.5,q/max(v[k]/dt,.5)) if dt>5 and v[k]>1 else float(q>0)
            np.testing.assert_allclose(oxygen[k,14:],[q,ratio],atol=1e-14,rtol=0.)
        extractor=CausalOxygenFeatureExtractor()
        elapsed=[]
        for volume in np.tile(v,8):
            start=time.perf_counter_ns()
            extractor.step(volume)
            elapsed.append((time.perf_counter_ns()-start)*1e-6)
        require(max(elapsed)<.5,f"oxygen feature maximum {max(elapsed):.4f} ms")
        return dict(flicker_frames=len(raw),oxygen_frames=len(v),oxygen_feature_max_ms=max(elapsed),flicker_max_error=float(
            np.max(abs(actual[:,66:]-want.reshape(-1,8)))),spline_max_error=float(np.max(abs(oxygen[:,:14]-basis))))

    def compare():
        maximum=0.;regimes={};weight_error=0.;flat_intervals=[];clamped_zero_startup=[]
        for h in range(1,11):
            with np.load(CACHE/f"trace_{h:02d}.npz") as tr,np.load(CACHE/f"independent_{h:02d}.npz") as ind:
                base=tr["base"];idx=np.arange(len(base))
                t0=tr["target0"];r0=tr["rows0"]
                t0_full=np.full((len(base),2),np.nan);t0_full[r0]=t0
                masks={"startup":idx<120,"dim":base[:,27]<=np.quantile(base[:,27],.1),
                       "saturated":base[:,26]>0,"tail":idx>=len(tr["physical"])}
                for mode in MODES:
                    delta=np.max(abs(ind[mode]-tr[mode])); maximum=max(maximum,delta)
                    require(delta<1e-8,f"Batch vs raw frame: heat {h}, {mode}, {delta}")
                    full_span=np.ptp(ind[mode],axis=0)
                    require(np.all(full_span>1e-6),f"flat full-heat predictor: {mode}, heat {h}")
                    for name,m in masks.items():
                        if not m.any():continue
                        regimes.setdefault((mode,name),[]).append(ind[mode][m])
                        if m.sum()>=2:
                            span=np.ptp(ind[mode][m],axis=0)
                            for j in np.flatnonzero(span<=1e-6):
                                if mode in (A_MAIN,B_MAIN,*SOFT,MOE):
                                    pred_win=ind[mode][m,j]
                                    tgt_win=t0_full[m,j]
                                    all_supported=bool(np.isfinite(tgt_win).all())
                                    tgt_max=float(np.max(tgt_win)) if all_supported else float("inf")
                                    if name=="startup" and float(np.max(pred_win))==0. and all_supported and tgt_max<1.:
                                        clamped_zero_startup.append(dict(heat=h,model=mode,gas=("CO2","CO")[j],
                                            supported_rows=int(m.sum()),target_max_m3_s=tgt_max,
                                            full_heat_span_m3_s=float(full_span[j])))
                                    else:
                                        raise AssertionError(f"flat main predictor: {mode}, heat {h}, {name}, {('CO2','CO')[j]}")
                                else:
                                    flat_intervals.append(dict(heat=h,model=mode,regime=name,
                                        gas=("CO2","CO")[j],frames=int(m.sum())))
                    for seg in [0,1]:
                        if f"target{seg}" not in tr:continue
                        yy=tr[f"target{seg}"];rows=tr[f"rows{seg}"];ok=np.isfinite(yy).all(axis=1)
                        sub=per[(per.heat==h)&(per.segment==seg)&(per.model==mode)].set_index("gas")
                        require((sub.scored==ok.sum()).all(),"CSV scored rows")
                        if not ok.any():continue
                        for g,gasname in enumerate(("CO2","CO")):
                            residual=ind[mode][rows[ok],g]-yy[ok,g]
                            np.testing.assert_allclose(np.sqrt(np.mean(residual**2)),sub.loc[gasname,"rmse"],atol=1e-8)
                weight_error=max(weight_error,np.max(abs(tr["weights"]-ind["weights"])))
        require(weight_error<1e-10,"gate weights differ")
        ranges={}
        for (mode,name),parts in regimes.items():
            arr=np.vstack(parts);span=np.ptp(arr,axis=0)
            require(np.all(span>1e-6),f"constant output: {mode}/{name}")
            ranges[f"{mode}/{name}"]=dict(n=len(arr),minimum=arr.min(axis=0).tolist(),range=span.tolist())
        return dict(max_batch_frame_error=maximum,max_weight_difference=weight_error,regimes=ranges,
                    flat_baseline_heat_intervals=flat_intervals,
                    physically_clamped_zero_startup=clamped_zero_startup)

    def tables():
        for section,directory in [("training_scripts",PROJECT/"scripts"),("tables",RESULTS)]:
            for name,digest in manifest["sha256"][section].items():
                require(hashlib.sha256((directory/name).read_bytes()).hexdigest()==digest,f"changed {name}")
        for r in summary.itertuples():
            sub=per[(per.model==r.model)&(per.gas==r.gas)&(per.segment==0)]
            if r.cohort=="att02_to_10_subtotal":
                sub=sub[sub.heat!=1]
            else:
                assert r.cohort=="all_10_heats"
            assert r.heats==len(sub)==(10 if r.cohort=="all_10_heats" else 9)
            assert r.min_heat==sub.loc[sub.rmse.idxmin(),"heat"] and r.worst_heat==sub.loc[sub.rmse.idxmax(),"heat"]
            np.testing.assert_allclose([r.macro_rmse,r.worst2_rmse,r.macro_r2,r.min_rmse,r.worst_rmse,
                r.median_rmse,r.macro_mae,r.macro_bias],[sub.rmse.mean(),sub.rmse.nlargest(2).mean(),
                sub.r2.mean(),sub.rmse.min(),sub.rmse.max(),sub.rmse.median(),sub.mae.mean(),sub.bias.mean()])
        pd.testing.assert_frame_equal(summary,pd.DataFrame(manifest["kpis"]),check_dtype=False)
        matrix=pd.read_csv(RESULTS/"q3_single_heat_transfer_matrix.csv")
        assert len(matrix[matrix.kind=="cell"])==400
        for h,sel in manifest["selected"].items():
            for v,ids in sel["inner_train_ids"].items():
                assert set(ids)==set(range(1,11))-{int(h),int(v)}
            assert len(sel["oxygen"])==len(sel["residual"])==len(sel["gate"])==2
            assert all(a in (.5,2.,10.,50.,200.) for a in sel["oxygen"])
            assert all(float(a) in (300.,1000.,3000.,10000.,30000.,np.inf) for a in sel["residual"])
            assert all(t in (.5,1.,2.) and w in (0.,.2,.35,.5) for t,w in sel["gate"])
            assert set(sel["observer"])==set(SOFT)
        for mode in SOFT:
            for g,gas in enumerate(("CO2","CO")):
                td=np.array([s["observer"][mode][g] for s in manifest["selected"].values()])
                assert np.isin(td[:,0],[.5,1,2.5,6,12]).all() and np.isin(td[:,1],[35,60,100,150,240]).all()
                hits=dict(T_lower=int(sum(td[:,0]==.5)),T_upper=int(sum(td[:,0]==12)),
                          D_lower=int(sum(td[:,1]==35)),D_upper=int(sum(td[:,1]==240)))
                assert hits==manifest["observer_boundary_hits"][mode][gas]
        ablations=pd.read_csv(RESULTS/"q3_ablations_and_sensitivities.csv")
        refit=ablations[ablations.experiment=="unaligned_refit"]
        assert len(refit)==80 and set(refit.training_target)=={"aligned","lag0"}
        paired=refit.pivot(index=["heat","model","gas"],columns="training_target",values="scored")
        np.testing.assert_array_equal(paired.aligned,paired.lag0)
        control=refit[refit.training_target=="aligned"].merge(per[per.segment==0],on=["heat","model","gas"],validate="1:1")
        np.testing.assert_allclose(control.rmse_x,control.rmse_y)
        assert len(ablations[ablations.model=="without_flicker"])==20
        thinner=ablations[ablations.experiment=="thinning"]
        assert set(thinner.condition)=={"att5_native","native_matched","regular_2x"}
        matched=thinner[thinner.heat!=5].pivot(index=["heat","model","gas"],columns="condition",values="scored")
        np.testing.assert_array_equal(matched.native_matched,matched.regular_2x)
        observers=ablations[ablations.experiment=="observer_sensitivity"]
        assert set(observers.model)=={"InnerTD","OU_Kalman"} and set(observers.period)=={.5,30.,60.,120.}
        assert (observers.groupby(["heat","gas","period","phase"]).model.nunique()==2).all()
        comp=pd.read_csv(RESULTS/"q3_complementarity_metrics.csv")
        assert len(comp)==120 and comp.groupby(["heat","gas"]).size().eq(6).all()
        probe=pd.read_csv(RESULTS/"q3_probe_downsampling.csv")
        assert set(summary.cohort)=={"all_10_heats","att02_to_10_subtotal"}
        assert set(probe["mode"])==set(SOFT)
        keys=["segment","gas","model","mode","period","shutoff"]
        phase=probe[(probe.segment==0)&(probe.aggregation=="phase")]
        heat_mean=phase.groupby(keys+["heat"]).rmse.mean().reset_index()
        for aggregation,part in [("ten_heat_macro",heat_mean),
                                 ("att02_to_10_macro_subtotal",heat_mean[heat_mean.heat!=1])]:
            expected=part.groupby(keys).rmse.mean()
            observed=probe[probe.aggregation==aggregation].set_index(keys).rmse.sort_index()
            pd.testing.assert_series_equal(observed,expected,check_dtype=False)
        r=probe[(probe.aggregation=="phase")&(probe.segment==0)&(probe.model=="observer")]
        for row in r.itertuples():
            if not row.shutoff and np.isfinite(row.period):
                n=row.available
                schedule=np.unique(np.ceil((row.phase+np.arange(0,n*.5+row.period,row.period))/.5).astype(int))
                assert row.reads==sum(schedule<n)
        shut=r[(r.heat==5)&r.shutoff&(r["mode"]=="A+C")]
        assert len(shut)>0 and not shut.shutoff_triggered.any() and (shut.nominal_end_s==375.5).all()
        return dict(summary_rows=len(summary),transfer_cells=400,probe_phase_rows=len(r))

    def diagnostic_tables():
        from data_bridge_q3 import raw_streams
        from features_q3 import trajectory,oxygen_features
        phases=pd.read_csv(RESULTS/"q3_phase_diagnostics.csv")
        importance=pd.read_csv(RESULTS/"q3_feature_importance.csv")
        imp=importance.set_index(["heat","model","gas","family"]).sort_index()
        phase=phases.set_index(["heat","model","gas","phase"]).sort_index()
        assert len(imp)==11*2*2*8 and len(phase)==11*6*2*3
        assert imp.index.is_unique and phase.index.is_unique
        families=["bands_20","color_centroid_spread","na_k_lines","loge_rele_sat","ewma_trends",
                  "flame_flicker","o2_bspline","o2_flow_q6_qratio"]
        compact=[20,21,22,23,24,25,26,28,29,33,38,*range(66,74)]
        bounds=[(0,20),(20,24),(24,26),(26,29),(29,66),(66,74),(74,88),(88,90)]
        repeats={}
        for h,raw in raw_streams().items():
            with np.load(CACHE/f"trace_{h:02d}.npz") as trace, (CACHE/f"fold_{h:02d}.pkl").open("rb") as f:
                b=pickle.load(f)
                rows=trace["rows0"];y=trace["target0"];ok=np.isfinite(y).all(axis=1)
                volume=raw["oxygen"][rows]
                for name,mask in [("Early_Ignition",volume<600),("Main_Decarb",(volume>=600)&(volume<2400)),
                                  ("Late_EndBlow",volume>=2400)]:
                    for model in (A_MAIN,MOE,B_MAIN,*SOFT):
                        error=trace[model][rows[ok&mask]]-y[ok&mask]
                        for j,gas in enumerate(("CO2","CO")):
                            r=phase.loc[h,model,gas,name]
                            assert r.row_count==len(error) and r.heat_count==int(bool(len(error)))
                            if len(error):
                                e=error[:,j]
                                np.testing.assert_allclose([r.rmse,r.mae,r.bias],[np.sqrt(np.mean(e*e)),
                                                           np.mean(abs(e)),np.mean(e)],atol=1e-12)
                x=np.column_stack((trajectory(trace["base"],b.bounds)[rows],oxygen_features(volume)))
                rng=np.random.default_rng([2026,h])
                blocks=np.array_split(np.arange(len(rows)),np.arange(40,len(rows),40))
                for rep in range(5):
                    order=np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
                    for name,(lo,hi) in zip(families,bounds):
                        z=x[ok].copy()
                        z[:,lo:hi]=x[order[ok],lo:hi]
                        for model in (A_MAIN,B_MAIN):
                            yp=(b.trees.predict(z[:,:74]) if model==A_MAIN else
                                np.maximum(0.,b.oxygen.predict(z[:,74:])+b.residual.predict(z[:,compact])))
                            diff=np.sqrt(np.mean((yp-y[ok])**2,axis=0))-np.sqrt(np.mean(
                                (trace[model][rows[ok]]-y[ok])**2,axis=0))
                            for j,gas in enumerate(("CO2","CO")):
                                repeats.setdefault((h,model,gas,name),[]).append(diff[j])
        for model in (A_MAIN,B_MAIN):
            for gas in ("CO2","CO"):
                for name in families:
                    repeats[0,model,gas,name]=np.mean([repeats[h,model,gas,name] for h in range(1,11)],axis=0)
        for key,values in repeats.items():
            r=imp.loc[key]
            np.testing.assert_allclose([r.delta_rmse,r.delta_rmse_std],[np.mean(values),np.std(values,ddof=1)],atol=1e-10)
        for key,part in phases[phases.heat>0].groupby(["model","gas","phase"]):
            r=phase.loc[(0,*key)]
            assert r.row_count==part.row_count.sum() and r.heat_count==part.heat_count.sum()
            np.testing.assert_allclose(r[["rmse","mae","bias"]].to_numpy(float),part[["rmse","mae","bias"]].mean(),atol=1e-12)
        return dict(importance_rows=len(imp),phase_rows=len(phase))

    def probe_scores():
        # Reconstruct bias analytically between valid observations. This uses
        # independent raw-frame soft outputs and does not call the training observer.
        from data_bridge_q3 import raw_streams,load_contracts
        raw=raw_streams();plugs=load_contracts()
        tab=pd.read_csv(RESULTS/"q3_probe_downsampling.csv")
        phase=tab[(tab.aggregation=="phase")&(tab.model=="observer")]
        maximum=0.;tested=0
        for h,r in raw.items():
            t=np.arange(len(r["gas"]))/2
            plug=plugs[h];v=r["oxygen"];F=v+plug["q0"]*t
            assert np.all(np.diff(F)>=0)
            with np.load(CACHE/f"trace_{h:02d}.npz") as z,np.load(CACHE/f"independent_{h:02d}.npz") as ind:
                for mode,soft_id in SOFT.items():
                    soft=ind[soft_id]
                    if mode!="B+C":
                        src=t-(plug["tau0"]+plug["V_eff"]/(4.74+plug["q0"]))
                    else:
                        shifted=t-plug["tau0"]
                        desired=np.interp(shifted,t,F,left=np.nan)-plug["V_eff"]
                        src=np.interp(desired,F,t,left=np.nan,right=np.nan)
                    old=np.column_stack([np.interp(src,t,col,left=np.nan,right=np.nan) for col in soft.T])
                    T,D=np.array(manifest["selected"][str(h)]["observer"][mode]).T
                    subset=phase[(phase.heat==h)&(phase["mode"]==mode)]
                    for (p,offset,stop),group in subset.groupby(["period","phase","shutoff"]):
                        reads=np.zeros(len(t),bool)
                        if np.isfinite(p):
                            ix=np.ceil((np.arange(0,t[-1]+p,p)+offset)*2).astype(int)
                            reads[ix[ix<len(t)]]=True
                        if stop:
                            reads &= np.logical_and.accumulate(v<2900) if mode=="B+C" else t<600
                        valid=np.flatnonzero(reads & np.isfinite(old).all(axis=1) & np.isfinite(r["gas"]).all(axis=1))
                        yh=soft.copy();bias=np.zeros(2);last=-1
                        for k,end in zip(valid,np.r_[valid[1:],len(t)]):
                            dt=(k-last)*.5
                            bias*=np.exp(-dt/D)
                            bias+=(-np.expm1(-dt/T))*(r["gas"][k]-old[k]-bias)
                            yh[k:end]+=np.exp(-(t[k:end]-t[k])[:,None]/D)*bias
                            last=k
                        yh=np.maximum(0,yh)
                        for row in group.itertuples():
                            seg_i=int(row.segment)
                            yy=z[f"target{seg_i}"];idx=z[f"rows{seg_i}"]
                            j=int(row.gas=="CO");ok=np.isfinite(yy[:,j])
                            assert row.reads==reads[idx].sum()
                            if ok.any():
                                err=yh[idx[ok],j]-yy[ok,j]
                                maximum=max(maximum,abs(np.sqrt(np.mean(err**2))-row.rmse))
                            tested+=1
        require(maximum<1e-8,f"independent observer error: {maximum}")
        return dict(per_heat_phase_gas_segment_rows=tested,max_rmse_difference=maximum)

    def visuals():
        figures=sorted((PROJECT/"figures").glob("fig_q3_*.png"))
        assert [p.name.split("_")[2] for p in figures]==[f"{i:02}" for i in range(1,8)]
        meta={}
        for p in figures:
            with Image.open(p) as im:
                im.load();dpi=im.info["dpi"]
                require(min(im.size)>=1000 and min(dpi)>299 and max(dpi)<301,str(p))
                rgb=np.array(im.convert("RGB").resize((200,100)))
                require(np.std(rgb)>15,"empty rendering")
                meta[p.name]=[list(im.size),list(dpi)]
        return meta

    def protected():
        current=snapshot()
        before=json.loads((CACHE/"run_upstream_before.json").read_text())
        require(current==before,"upstream size, timestamp, file list or SHA changed")
        status=subprocess.check_output(["git","status","--porcelain","--",*PROTECTED],cwd=ROOT).decode()
        require(not status.strip(),"protected git status changed")
        denied=[k for k,v in before.items() if v[-1]=="access_denied"]
        require(len(before)==474 and not denied,f"SHA-256 verified {len(before)-len(denied)}/{len(before)}; access_denied={denied}")
        return dict(files=len(before),sha256_files=len(before)-len(denied),metadata_and_git_only=denied,
                    git_status=status)
    check("independent_support",offline_fixtures)
    check("causal_feature_fixtures",feature_fixtures)
    check("scorer_disconnected_mutations",run_worker)
    if checks["scorer_disconnected_mutations"]=="PASS":
        check("normal_entrypoint_parity_and_regimes",compare)
        check("all_observer_schedules_and_scores",probe_scores)
        def speed():
            latency=detail["scorer_disconnected_mutations"]["latency_ms"]
            require(max(max(v["mean"],v["p95"]) for v in latency.values())<10,"mean/p95 exceeds 10 ms")
            return {"maximum_ms":max(v["maximum"] for v in latency.values()),"decision_gate":"DEC-Q3-06 mean and p95"}
        check("warm_single_frame_latency",speed)
        def maximum_latency():
            latency=detail["scorer_disconnected_mutations"]["latency_ms"]
            worst=max(v["maximum"] for v in latency.values())
            require(worst<10.,f"observed maximum {worst:.4f} ms exceeds 10 ms")
            return {"observed_maximum_ms":worst,"limit_ms":10.}
        check("observed_single_frame_maximum",maximum_latency)
    check("tables_and_contracts",tables);check("v2_diagnostic_tables",diagnostic_tables)
    check("figure_integrity",visuals)
    check("upstream_integrity",protected)
    check("runtime",lambda: require(manifest["runtime_s"]<=300,f"{manifest['runtime_s']} s"))
    report=dict(status="PASS" if all(v=="PASS" for v in checks.values()) else "FAIL",checks=checks,details=detail)
    report["sha256"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                      (Path(__file__),PROJECT/"scripts/plotting_q3.py",RESULTS/"q3_summary.json")}
    (RESULTS/"q3_independent_verification.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(checks));print(report["status"])
    return 0 if report["status"]=="PASS" else 1


if __name__=="__main__":
    with threadpool_limits(limits=1):
        if "--online-worker" in sys.argv:worker()
        else:sys.exit(verify())
