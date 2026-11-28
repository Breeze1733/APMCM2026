import sys
sys.dont_write_bytecode = True

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from math import lcm
from types import SimpleNamespace
import json
import common_q3 as c
import observer_q3 as s3
import fusion_q3 as b
import spectrum_q3 as a
import numpy as np
import pandas as pd
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from features_q3 import (CausalOxygenFeatureExtractor, CausalSpectralFeatureExtractor,
                         NativeSpectrum, calibration, trajectory, NIR, COLOR, CENTROID, NA, K)
from models_q3 import ridge, source_at, COMPACT_V2

OUT = c.PROJECT / "results/validation"
MODES = {"Mode A":("a","A+C","S","stage4_mode_a_soft","stage4_AC"),
         "Clockless MoE":("a","MoE+C","Hierarchical","stage4_moe_soft","stage4_MoEC"),
         "Mode B":("b","BC_final","SO","stage4_final_b_soft","stage4_final_BC")}
REGIMES = [(label,np.inf) for label in MODES] + [
    (label,p) for label,periods in (("B+C",(60.,30.,15.,.5)),("A+C",(30.,.5)),("MoE+C",(30.,.5)))
    for p in periods]
SOFT_PARENT = {"A+C":"Mode A","MoE+C":"Clockless MoE","B+C":"Mode B"}
AUDIT_PERIODS = (30.,.5)
METRICS = ("measured_mae","measured_rmse","tail5_mae","early_mae","middle_mae","late_mae",
           "stop18_mae","native_r2_aux")


def require(condition,message):
    if not condition:
        raise ValueError(message)


def phase_indices(configs,period,model=None):
    phases = [0.] if np.isinf(period) else np.arange(4)*period/4
    indices=[]
    for phase in phases:
        found=[i for i,item in enumerate(configs) if float(item["period"])==period
               and item["phase"]==phase and not item["shutoff"] and (model is None or item["model"]==model)]
        require(len(found)==1,f"Expected one configuration for {model}, {period}, phase {phase}")
        indices.append(found[0])
    return indices


def empirical_q90(blocks):
    """Exact equal-heat empirical CDF. Each block is (nominal phases, issues, gases)."""
    require(bool(blocks),"Empty calibration set")
    order=[]
    for block in blocks:
        require(block.ndim==3 and block.shape[2]==2 and block.size and np.isfinite(block).all(),
                "Invalid OOF error block")
        order.append(np.sort(abs(block.reshape(-1,2)),axis=0))
    # Integer weights resolve a CDF exactly equal to .90 without a rounding tie.
    unit=lcm(*(len(x) for x in order))
    result=[]
    for g in range(2):
        values=np.unique(np.concatenate([x[:,g] for x in order]))
        lo,hi=0,len(values)-1
        while lo<hi:
            mid=(lo+hi)//2
            mass=sum(int(np.searchsorted(x[:,g],values[mid],side="right"))*(unit//len(x)) for x in order)
            if 10*mass>=9*len(order)*unit:
                hi=mid
            else:
                lo=mid+1
        result.append(values[lo])
    return np.array(result)


def band(pred,q,truth):
    lower=np.maximum(0.,pred-q)
    upper=pred+q
    covered=(truth>=lower)&(truth<=upper)
    return lower,upper,covered.mean(axis=(0,1)),(upper-lower).mean(axis=(0,1))


def diag_rows(h,source,label,period,stream,z):
    metrics=[c.score_predictions(p,z) for p in stream]
    out={}
    for key in METRICS:
        field={"stop18_mae":"stop_mae","native_r2_aux":"r2"}.get(key,key)
        out[key]=np.mean([m[field] for m in metrics],axis=0)
    measured=(z["segment"]==0)&(z["match"]>=0)
    constant=np.ptp(z["gas"][z["match"][measured]],axis=0)==0
    out["native_r2_aux"][constant]=np.nan
    for key in ("measured_n","early_n","middle_n","late_n","stop_n"):
        out[key]=metrics[0][key]
    return [dict(heat=h,version=source,regime=label,period=period,gas=gas,phases=len(stream),
                 **{k:(v[g] if isinstance(v,np.ndarray) else v) for k,v in out.items()})
            for g,gas in enumerate(c.GASES)]


def calibration_blocks(h,mode,period,cache,indices,targets):
    blocks=[]
    for v in b.without(c.IDS,h):
        prefix=f"h{h:02}_v{v:02}_"
        seq=targets[f"{v}_sequence"]
        mask=targets[f"{v}_measured_mask"]
        np.testing.assert_array_equal(cache[prefix+"sequence"],seq[mask])
        np.testing.assert_array_equal(cache[prefix+"match"],targets[f"{v}_match"][mask])
        if np.isinf(period):
            # *_soft holds full predictions; *_soft_residual holds signed measured errors.
            block=cache[prefix+mode+"_soft_residual"][None]
            truth=targets[f"{v}_measured_gas"][mask]
            np.testing.assert_array_equal(block[0],truth-cache[prefix+mode+"_soft"][mask])
        else:
            block=cache[prefix+mode+"_probe_residual"][indices]
        require(block.shape==(len(indices),mask.sum(),2),f"OOF dimensions disagree for {prefix}{mode}")
        blocks.append(block)
    return blocks


def read_selection(kind):
    return json.loads((b.OUT/f"mode_{kind}_selected.json").read_text(encoding="utf8"))


def tables():
    intervals=[]; counts=[]
    with ExitStack() as stack:
        def archive(path):
            return stack.enter_context(np.load(path,allow_pickle=False))
        frames={k:archive(b.OUT/f"frames_mode_{k}.npz") for k in ("a","b")}
        oof={k:archive(b.CACHE/f"mode_{k}_inner_oof.npz") for k in frames}
        selected={k:read_selection(k) for k in frames}
        cfg={k:json.loads(str(z["configs"])) for k,z in frames.items()}
        for k,z in oof.items():
            require(json.loads(str(z["configs"]))==cfg[k],"OOF phase ordering differs from outer replay")
        for h in c.IDS:
            prefix=f"h{h:02}_"
            with c.frozen_frame(h) as frozen,np.load(b.CACHE/f"targets_{h}.npz") as targets:
                z={k:frozen[k] for k in ("match","sequence","segment","dest","inside","gas","volume")}
                for k,frame in frames.items():
                    for key in ("match","sequence","segment","dest","inside"):
                        np.testing.assert_array_equal(frame[prefix+key],z[key])
                    for v in b.without(c.IDS,h):
                        require(set(selected[k][str(h)][str(v)]["train"])==set(c.IDS)-{h,v},"OOF lineage mismatch")
                mask=(z["segment"]==0)&(z["match"]>=0)
                truth=z["gas"][z["match"][mask]]
                counts.append(int(mask.sum()))
                require(((z["segment"]==1)&(z["match"]>=0)).sum()==(18 if h==7 else 0),"Stop row mismatch")
                for label,p in REGIMES:
                    kind,cache_mode,legacy_soft,soft_key,probe_key=MODES[SOFT_PARENT.get(label,label)]
                    ix=phase_indices(cfg[kind],p)
                    stream=(frames[kind][prefix+soft_key][None] if np.isinf(p) else frames[kind][prefix+probe_key][ix])
                    require(np.isfinite(stream).all(),"Invalid outer predictions")
                    q=empirical_q90(calibration_blocks(h,cache_mode,p,oof[kind],ix,targets))
                    lower,upper,coverage,width=band(stream[:,mask],q,truth)
                    for g,gas in enumerate(c.GASES):
                        intervals.append(dict(heat=h,regime=label,period=p,gas=gas,phases=len(ix),n=int(mask.sum()),
                                              q_90=q[g],coverage=coverage[g],mean_width=width[g]))
    require(sum(counts)==12538,"Frozen primary coverage mismatch")
    by=pd.DataFrame(intervals)
    keys=["regime","period","gas"]
    groups=by.groupby(keys,sort=False)
    summary=groups.agg(coverage=("coverage","mean"),mean_width=("mean_width","mean"),
                       mean_q90=("q_90","mean"),heats=("heat","size")).reset_index()
    worst=by.loc[groups.coverage.idxmin(),keys+["heat","coverage"]].rename(
        columns={"heat":"worst_heat","coverage":"worst_heat_coverage"})
    summary.merge(worst,on=keys,validate="one_to_one").to_csv(c.PROJECT/"results/q3_coverage.csv",index=False)
# Deployed artifacts

class TrainingFold(b.Fold):
    """Only the nine fitting heats are materialized. Test data enter at receipt time."""
    def __init__(self,h):
        self.h=h
        self.train=b.without(c.IDS,h)
        with np.load(b.CACHE/f"targets_{h}.npz") as z:
            self.t={i:{key:z[f"{i}_{key}"] for key in
                       ("volume","ok","segment","y","measured_mask","measured_gas")} for i in self.train}
        from features_q3 import oxygen_features
        self.y={i:t["y"] for i,t in self.t.items()}
        self.eligible={i:np.flatnonzero(t["ok"]&(t["segment"]==0)) for i,t in self.t.items()}
        self.oxy={i:oxygen_features(t["volume"]) for i,t in self.t.items()}
        self.oxygen=b.Oxygen(self)


def training_representation(f,recipe):
    clean,bands,diffs,proj=recipe
    with np.load(b.CACHE/("cleaned.npz" if clean else "base.npz")) as z:
        bases={i:z[str(i)] for i in f.train}
    bounds=calibration(list(bases.values()))
    with ExitStack() as stack:
        scores=stack.enter_context(np.load(a.QDIR/(a.subset_key(f.train)+".npz"))) if proj else None
        out={}
        for i,base in bases.items():
            x=trajectory(base,bounds)
            parts=[x]
            if bands: parts.append(np.log1p(1000*x[:,:20]))
            if diffs:
                summaries=x[:,[27,COLOR,NIR,CENTROID,NA,K]]
                for lag in (4,20):
                    d=np.zeros_like(summaries)
                    d[lag:]=summaries[lag:]-summaries[:-lag]
                    parts.append(d)
            if proj: parts.append(scores[str(i)])
            out[i]=np.column_stack(parts)
    return bounds,out


def fit_projector(ids,raw):
    sys.path.insert(0,str(c.ROOT/"src/Q1/scripts"))
    try:
        from causal_q3 import CausalSpectralProjector
    finally:
        sys.path.pop(0)
    heats=[SimpleNamespace(att_idx=i,heat_no=raw[i]["group"],sequence=raw[i]["sequence"],
            wavelengths=raw[i]["wl"],intensity=raw[i]["frames"],provenance={"source_sha256":str(i)})
           for i in ids]
    result=CausalSpectralProjector().fit(heats)
    require(tuple(result.train_ids)==ids,"Q1 fold mismatch")
    return result


@njit
def eval_forest(x,table,roots,baseline):
    y=baseline
    for root in roots:
        node=root
        while table[node,0]>=0:
            col=int(table[node,0])
            node=int(table[node,2] if x[col]<=table[node,1] else table[node,3])
        y+=table[node,1]
    return y


def tree_predictor(model):
    tables=[]; roots=[]; offset=0
    for trees in model._predictors:
        nodes=trees[0].nodes
        roots.append(offset)
        tables.append(np.column_stack((np.where(nodes["is_leaf"],-1,nodes["feature_idx"].astype(int)),
                      np.where(nodes["is_leaf"],nodes["value"],nodes["num_threshold"]),
                      nodes["left"]+offset,nodes["right"]+offset)))
        offset+=len(nodes)
    table=np.vstack(tables); offsets=np.array(roots); baseline=float(model._baseline_prediction.item())
    return lambda x: eval_forest(x,table,offsets,baseline)


def fit_learner(x,y,w,key,signed=False):
    """Freeze a fitted learner as a single-receipt prediction function."""
    target="raw" if signed else key[-1]
    labels=np.log1p(y) if target=="log" else y
    if key[0]=="rbf":
        scale,alpha=key[1:3]
        mean=np.average(x,axis=0,weights=w)
        sd=np.sqrt(np.average((x-mean)**2,axis=0,weights=w)).clip(1e-8)
        basis=(x-mean)/sd
        kernel=b.Kernel(x,w,x[:1])
        gram=kernel.root[:,None]*np.exp(-scale/kernel.band*kernel.train)*kernel.root
        gram.flat[::len(gram)+1]+=alpha
        coef=cho_solve(cho_factor(gram,overwrite_a=True,check_finite=False),kernel.root*labels,
                       check_finite=False)
        band=kernel.band; root=kernel.root
        def predict(row):
            d=cdist(((row-mean)/sd)[None],basis,"sqeuclidean")[0]
            return (np.exp(-scale/band*d)*root)@coef
    elif key[0]=="hgb":
        if signed:
            _,depth,leaf,l2,it=key
        else:
            _,_,leaf,it,_=key
            depth,l2=4,10.
        model=b.regressor(depth,leaf,l2,it,"absolute_error" if target=="L1" else "squared_error")
        model.fit(x,labels,sample_weight=w)
        predict=tree_predictor(model)
    else:
        require(signed and key[0]=="ridge","Unknown learner")
        if np.isinf(key[1]): return lambda row: 0.
        linear=ridge(x,np.column_stack((labels,labels)),w,key[1])
        predict=lambda row: row@linear.coef[:,0]+linear.offset[0]
    if signed: return predict
    return lambda row: float(a.inverse(predict(row),target))


def fit_spectral_models(f,x,keys,ids):
    models=[]
    for g,key in enumerate(keys):
        kernel=key[0]=="rbf"
        train,y,w=f.data(ids,6 if kernel else key[1],x,f.y,cap=kernel)
        models.append(fit_learner(train,y[:,g],w,key))
    return models


class OpticalGate:
    def __init__(self,ids,x):
        energies=[x[i][:,27] for i in ids]
        self.threshold=b.quantile(np.concatenate(energies),b.weights(list(map(len,energies))),np.array([.2]))[0]
        proto=[]; self.pca=[]
        for i in ids:
            active=x[i][:,27]>self.threshold
            signature,_=a.envelope(x[i][:,[NIR,CENTROID,COLOR]],active)
            rows=active if active.any() else np.ones(len(active),bool)
            proto.append(signature[rows].mean(axis=0))
            sample=x[i][rows]
            mu=sample.mean(axis=0); sd=sample.std(axis=0).clip(1e-6)
            z=(sample-mu)/sd
            _,vectors=np.linalg.eigh(z.T@z)
            basis=vectors[:,-min(4,vectors.shape[1]):]
            error=np.maximum(0.,(z*z).mean(axis=1)-((z@basis)**2).sum(axis=1)/z.shape[1])
            self.pca.append((mu,sd,basis,max(error.mean(),1e-8)))
        proto=np.array(proto)
        self.scale=proto.std(axis=0).clip(.001)
        self.train=proto/self.scale
        self.center=self.train.mean(axis=0)
        self.dispersion=max(((self.train-self.center)**2).mean(),1e-6)

    def distances(self,x,envelope):
        val=envelope/self.scale
        dist=((val-self.train)**2).mean(axis=1)/self.dispersion
        dev=np.sqrt(((val-self.center)**2).mean()/self.dispersion)
        pca=[]
        for mu,sd,basis,denom in self.pca:
            z=(x-mu)/sd
            pca.append(max(0.,(z*z).mean()-((z@basis)**2).sum()/len(z))/denom)
        return dict(distance=dist[None],pca=np.array(pca)[None],dev=np.array([dev]))


class Deployment:
    def __init__(self,h,raw):
        f=TrainingFold(h); ids=f.train
        ac=read_selection("a")[str(h)][str(h)]
        bc=read_selection("b")[str(h)][str(h)]
        require(tuple(ac["train"])==tuple(bc["train"])==ids,"Outer selection lineage mismatch")
        bonus=bc["stage4_1b_plus_4_2e"]
        self.a_recipe=tuple(ac["features"])
        self.b_recipes=[tuple(bonus["features"]) if take else a.ANCHOR for take in bonus["adopted"]]
        self.bounds={}; reps={}
        for recipe in dict.fromkeys([self.a_recipe,*self.b_recipes]):
            self.bounds[recipe],reps[recipe]=training_representation(f,recipe)
        self.projector=fit_projector(ids,raw) if any(r[3] for r in reps) else None
        x=reps[self.a_recipe]
        self.global_models=fit_spectral_models(f,x,ac["learner"],ids)
        self.experts=[fit_spectral_models(f,x,ac["learner"],(i,)) for i in ids]
        self.gate=OpticalGate(ids,x); self.gate_keys=ac["gate"]
        self.params={m:np.asarray(sel["params"]) for m,sel in (
            ("A+C",ac["A+C"]),("MoE+C",ac["MoE+C"]),("B+C",bonus["observer"]))}
        for sel in (ac["A+C"],ac["MoE+C"],bonus["observer"]):
            require(tuple(sel["train"])==ids,"Observer selection lineage mismatch")
        self.plug=c.load_contracts()[h]
        self.oxygen=[]
        residuals={i:f.y[i]-f.oxygen.predict(b.without(ids,i),i)[0] for i in ids}
        self.residual=[]
        for g,((family,(gate,cap)),recipe) in enumerate(zip(a.decode_choice(bc["residual"]),self.b_recipes)):
            structure,alpha=bc["oxygen"][g]
            coef,offset=f.oxygen.fits(ids,structure)[s3.WIDE_OXY.index(alpha)]
            self.oxygen.append((structure,coef[:,g],offset[g]))
            x=reps[recipe]
            energies=[x[i][:,27] for i in ids]
            q=b.quantile(np.concatenate(energies),b.weights(list(map(len,energies))),np.array([.2,.8]))
            columns=list(COMPACT_V2)+list(range(74,x[ids[0]].shape[1]))
            fn=None
            if cap:
                design={i:(x[i][:,columns] if family[0]=="ridge" else np.c_[x[i],f.oxy[i][:,:14]]) for i in ids}
                kernel=family[0]=="rbf"
                train,y,w=f.data(ids,6 if kernel else 2,design,residuals,cap=kernel)
                fn=fit_learner(train,y[:,g],w,family,signed=True)
            self.residual.append((family[0],fn,columns,gate,cap,q))
        # Drop training-only caches before the next fold in the same worker.
        for method in (f.oxygen.fits,f.oxygen.losses,f.oxygen.select): method.cache_clear()

    def mode_b(self,features,oxygen):
        output=[]
        for g,(kind,coef,offset) in enumerate(self.oxygen):
            design=oxygen if kind=="add" else np.r_[oxygen[-1]*oxygen[:14],oxygen[:14]]
            pred=design@coef+offset
            family,fn,columns,gate,cap,(lo,hi)=self.residual[g]
            if fn is not None:
                x=features[self.b_recipes[g]]
                weight=np.clip((x[27]-lo)/(hi-lo),0.,1.) if gate=="brightness" and hi>lo+1e-9 else 1.
                pred+=cap*weight*fn(x[columns] if family=="ridge" else np.r_[x,oxygen[:14]])
            output.append(max(0.,pred))
        return np.array(output)

# Online replay

class ReceiptFeatures:
    def __init__(self,model,raw):
        self.model=model
        self.wl,self.group=raw["wl"],raw["group"]
        self.native=NativeSpectrum(self.wl,self.group)
        self.extractors={r:CausalSpectralFeatureExtractor(self.wl,self.group,bounds)
                         for r,bounds in model.bounds.items()}
        self.prior=deque(maxlen=7)
        self.summaries={r:deque(maxlen=20) for r in self.extractors}

    def cleaned(self,frame):
        spec=self.native
        raw=frame[spec.keep].astype(float)
        corrected=raw
        if len(self.prior)>=3:
            prev=np.stack(self.prior)
            med=np.median(prev,axis=0)
            mad=1.4826*np.median(abs(prev-med),axis=0)
            corrected=np.where((mad>0)&(abs(raw-med)>5*mad),med,raw)
        self.prior.append(raw)
        valid=np.isfinite(corrected)&(raw<65535.)
        uv=corrected[spec.uv&valid]
        floor=np.median(uv) if len(uv) else np.median(corrected[spec.uv])
        net=np.where(valid,np.maximum(0.,corrected-floor),0.)
        energy=net@spec.integration[:,:26]
        bands=energy[:20]
        total,first,second,blue,red,nir=energy[20:]
        center=first/max(total,1.)
        w=spec.integration[:,26:]
        denom=valid.astype(float)@w
        lines=np.divide(net@w,denom,out=np.zeros(4),where=denom>1e-12)
        na,naw,k,kw=lines
        return np.r_[bands/max(bands.sum(),1.),np.log((red+1)/(blue+1)),np.log((nir+1)/(red+1)),
                     center,np.sqrt(max(0.,second/max(total,1.)-center**2)),np.log((na+1)/(naw+1)),
                     np.log((k+1)/(kw+1)),(raw>=65535).mean(),np.log1p(total),floor]

    def step(self,frame):
        bases={}; features={}
        score=(self.model.projector.transform_frame(frame,self.wl,self.group)[0]
               if self.model.projector is not None else None)
        for recipe,extractor in self.extractors.items():
            clean,bands,diffs,proj=recipe
            if clean not in bases:
                bases[clean]=self.cleaned(frame) if clean else self.native.measure(frame[None])[0]
            x=extractor.from_base(bases[clean])
            parts=[x]
            if bands: parts.append(np.log1p(1000*x[:20]))
            if diffs:
                values=x[[27,COLOR,NIR,CENTROID,NA,K]]
                prior=self.summaries[recipe]
                for lag in (4,20):
                    parts.append(values-prior[-lag] if len(prior)>=lag else np.zeros_like(values))
                prior.append(values)
            if proj: parts.append(score)
            features[recipe]=np.concatenate(parts)
        return features


class BiasObserver:
    def __init__(self,params):
        self.first,self.second,self.eps,ou,kappa=np.asarray(params).T
        require(np.all(kappa==0),"Final observer unexpectedly contains OOD gain")
        self.ou=ou.astype(bool)
        self.decay=np.exp(-.5/np.where(self.ou,self.first,self.second))
        self.prior=self.second*self.first/2
        self.variance=self.prior.copy()
        self.bias=np.zeros(2); self.last=-1

    def step(self,k,history,j,read,measurement):
        self.bias*=self.decay
        self.variance=self.decay**2*self.variance+(1-self.decay**2)*self.prior
        valid=bool(read and 0<=j<=k and np.isfinite(measurement).all())
        if valid:
            i=int(j)
            old=history[i]+(j-i)*(history[min(k,i+1)]-history[i])
            gain=np.where(self.ou,self.variance/(1+self.variance),-np.expm1(-.5*(k-self.last)/self.first))
            self.variance*=np.where(self.ou,1-gain,1.)
            self.bias+=gain*(measurement-old-self.bias)
            self.last=k
        soft=history[k]
        scale=np.divide(soft,soft+self.eps,out=np.ones(2),where=self.eps!=0)
        age=.5*(k-self.last) if self.last>=0 else np.inf
        return np.maximum(0.,soft+scale*self.bias),valid,age


def online(model,raw,spectrum_only=False,limit=None):
    """Each step consumes one raw receipt. Every invocation constructs fresh stream state."""
    n=len(raw["frames"]) if limit is None else limit
    spatial=ReceiptFeatures(model,raw)
    ox=CausalOxygenFeatureExtractor()
    modes=("A+C","MoE+C") if spectrum_only else ("A+C","MoE+C","B+C")
    observers={(m,p):BiasObserver(model.params[m][c.PERIODS.index(p)]) for m in modes for p in AUDIT_PERIODS}
    trace={}; history={m:np.empty((n,2)) for m in modes}
    volumes=np.empty(n); flux=np.empty(n); start=0
    mean=np.zeros(3); var=np.zeros(3); seen=False; rate=1.-2.**(-1./12.)
    plug=model.plug
    def record(name,value,k):
        if name not in trace:
            element=np.asarray(value)
            trace[name]=np.empty((n,*element.shape),dtype=element.dtype)
        trace[name][k]=value
    for k in range(n):
        features=spatial.step(raw["frames"][k])
        for recipe,x in features.items():
            parent="clean" if recipe[0] else "raw"
            record(parent+"_spectral_74",x[:74],k)
            offset=74
            for enabled,width,name in zip(recipe[1:],(20,12,16),("bands","backward_differences","Q1")):
                if enabled:
                    record(parent+"_"+name,x[offset:offset+width],k)
                    offset+=width
            require(offset==len(x),"Spectral feature layout mismatch")
        x=features[model.a_recipe]
        active=x[27]>model.gate.threshold
        values=x[[NIR,CENTROID,COLOR]]
        if active:
            if seen:
                delta=values-mean
                mean+=rate*delta
                var=(1.-rate)*(var+rate*delta**2)
            else:
                mean=values.copy(); seen=True
        sig=np.r_[mean,np.sqrt(var)]
        distances=model.gate.distances(x,sig)
        global_pred=np.array([fn(x) for fn in model.global_models])
        experts=np.array([[fn(x) for fn in pair] for pair in model.experts])
        weights=np.array([a.gate_weight(distances,key)[0] for key in model.gate_keys])
        mix=(experts.T*weights).sum(axis=1)
        lam=np.array([key[2] for key in model.gate_keys])
        moe=global_pred+lam*(mix-global_pred) if seen else global_pred
        history["A+C"][k]=global_pred; history["MoE+C"][k]=moe
        for name,value in (("active",active),("seen",seen),("envelope",sig),("weights",weights),
                           ("soft_A",global_pred),("soft_MoE",moe)):
            record(name,value,k)
        # The spectrum-only path has no oxygen dependency, including its source clock.
        fixed=k-2*(plug["tau0"]+plug["V_eff"]/(4.74+plug["q0"]))
        record("source_A",fixed,k)
        source_b=None
        if not spectrum_only:
            volumes[k]=raw["oxygen"][k]
            if k and volumes[k]<volumes[k-1]: start=k
            flux[k]=volumes[k]+plug["q0"]*.5*k
            source_b=source_at(k,volumes,flux,start,plug["tau0"],plug["V_eff"],plug["q0"],True)
            oxy=ox.step(volumes[k])
            history["B+C"][k]=model.mode_b(features,oxy)
            for name,value in (("oxygen_features",oxy),("source_B",source_b),("soft_B",history["B+C"][k])):
                record(name,value,k)
        for (mode,p),obs in observers.items():
            read=k%int(2*p)==0
            measurement=raw["gas"][k] if read else None
            j=source_b if mode=="B+C" else fixed
            pred,valid,age=obs.step(k,history[mode],j,read,measurement)
            for tag,value in (("read",read),("update",valid),("age",age),("pred",pred)):
                record(f"{mode}_{p}_{tag}",value,k)
    return trace


def cutoffs(segment,valid):
    main=np.flatnonzero(segment==0)
    stop=np.flatnonzero(segment==1)
    received=np.flatnonzero(valid&(segment==0))
    require(len(main)>=7 and len(received)>0,"Insufficient startup or feedback support")
    last=min(len(segment)-2,int(stop[0]) if len(stop) else int(main[int(.95*(len(main)-1))]))
    proposed=(("startup",int(main[min(8,len(main)-1)])),("first_valid_BC30_plus_two",int(received[0])+2),
              ("mid",int(main[int(.5*(len(main)-1))])),("late",int(main[int(.85*(len(main)-1))])),
              ("stop_or_late_boundary",last))
    used=set(); result=[]
    for name,index in proposed:
        candidates=(k for k in range(len(segment)-1) if k not in used)
        chosen=min(candidates,key=lambda k:(abs(index-k),k))
        used.add(chosen); result.append((name,chosen))
    return result


def tamper(raw,k,seed):
    rng=np.random.default_rng(seed)
    frames=raw["frames"].copy()
    suffix=frames[k+1:]
    suffix[:]=rng.integers(10,5000,size=suffix.shape,dtype=np.uint16)
    suffix[:,::17]=65535
    oxy=raw["oxygen"].copy(); oxy[k+1:]=np.resize([1e5,0.],len(suffix))
    gas=raw["gas"].copy(); gas[k+1:]=[1e5,-1e4]
    return dict(raw,frames=frames,oxygen=oxy,gas=gas)


def difference(left,right):
    left,right=map(np.asarray,(left,right))
    if left.shape!=right.shape or left.dtype.kind!=right.dtype.kind:
        return np.inf
    if left.dtype.kind in "biu":
        return 0. if np.array_equal(left,right) else np.inf
    for func in (np.isnan,np.isposinf,np.isneginf):
        if not np.array_equal(func(left),func(right)): return np.inf
    finite=np.isfinite(left)
    return float(np.max(abs(left[finite]-right[finite]),initial=0.))


def audit_fold(h):
    rows=[]
    def compare(test,name,left,right,tol,index=-1,label="full_heat"):
        diff=difference(left,right)
        rows.append(dict(heat=h,test=test,component=name,cutoff=index,location=label,
                         max_abs_diff=diff,tolerance=tol,passed=diff==0 if tol==0 else diff<tol))
    try:
        raw=c.raw_streams()
        fitted=Deployment(h,raw)
        stream=raw[h]
        clean=online(fitted,stream)
        with c.frozen_frame(h) as z:
            segment=z["segment"]
            for raw_key,frozen_key in (("sequence","sequence"),("oxygen","volume"),("gas","gas")):
                np.testing.assert_array_equal(stream[raw_key],z[frozen_key])
        for mode,(kind,_,_,soft_key,probe_key) in MODES.items():
            soft_tag={"Mode A":"A","Mode B":"B","Clockless MoE":"MoE"}[mode]
            probe=soft_tag+"+C"
            with np.load(b.OUT/f"frames_mode_{kind}.npz") as z:
                cfg=json.loads(str(z["configs"]))
                prefix=f"h{h:02}_"
                soft=clean["soft_"+soft_tag]
                compare("archive",soft_key,soft,z[prefix+soft_key],1e-10)
                archived=z[prefix+probe_key]
                for p in AUDIT_PERIODS:
                    j=phase_indices(cfg,p)[0]
                    compare("archive",f"{probe}_{p}_online",clean[f"{probe}_{p}_pred"],archived[j],1e-10)
                source=clean["source_B" if probe=="B+C" else "source_A"]
                ctx=dict(soft=soft,gas=stream["gas"],source=source,excess=np.zeros(len(soft)))
                # Also check all phases, shutoff, and the no-probe identity against the archive.
                replay=s3.replay(h,probe,dict(gas=stream["gas"],volume=stream["oxygen"]),
                                 ctx,fitted.params[probe])
                compare("archive",probe_key,replay,archived,1e-10)
        if not all(r["passed"] for r in rows): return rows
        for name,k in cutoffs(segment,clean["B+C_30.0_update"]):
            changed=tamper(stream,k,100*h+k)
            perturbed=online(fitted,changed)
            for component in clean:
                compare("future",component,clean[component][:k+1],perturbed[component][:k+1],1e-12,k,name)
            gas=stream["gas"].copy()
            unread=~clean["B+C_30.0_read"][:k+1]
            gas[np.flatnonzero(unread)]=9999.
            unread_trace=online(fitted,dict(stream,gas=gas),limit=k+1)
            for mode in c.MODES:
                key=f"{mode}_30.0_pred"
                compare("unread_gas",key,clean[key][:k+1],unread_trace[key],0.,k,name)
        for fill in (np.nan,1e9):
            changed=dict(stream,oxygen=np.full(len(segment),fill))
            spectral=online(fitted,changed,spectrum_only=True)
            for component,value in spectral.items():
                compare("zero_oxygen",component,clean[component],value,0.,label=str(fill))
    except Exception as exc:
        rows.append(dict(heat=h,test="exception",component=type(exc).__name__,cutoff=-1,
                         location=str(exc),max_abs_diff=np.inf,tolerance=0.,passed=False))
    return rows

# Entry points

def unit_tests():
    # Longer heats must not dominate. An exact 90% CDF boundary selects the lower value.
    zeros=np.zeros((4,90,2)); ones=np.ones((4,1,2))
    np.testing.assert_array_equal(empirical_q90([zeros,ones]),[1.,1.])
    np.testing.assert_array_equal(empirical_q90([ones*0]*9+[ones]),[0.,0.])
    phases=np.array([0.,0.,0.,4.])[:,None,None]*np.ones((1,3,2))
    np.testing.assert_array_equal(empirical_q90([phases]*9),[4.,4.])
    lower,upper,coverage,width=band(np.array([[[0.,3.]]]),np.array([2.,1.]),np.array([[2.,4.]]))
    np.testing.assert_array_equal(lower,[[[0.,2.]]]); np.testing.assert_array_equal(upper,[[[2.,4.]]])
    np.testing.assert_array_equal(coverage,[1.,1.]); np.testing.assert_array_equal(width,[2.,2.])
    cfg=[dict(period=p,phase=ph,shutoff=s) for p,ph,s in s3.CONFIGS]
    require(len(phase_indices(cfg,.5))==4 and len(phase_indices(cfg,np.inf))==1,"Phase multiplicity")
    # Archive-shaped fixtures use a noncontiguous issued-row mask and distinct phase slices.
    targets={}; cache={}
    for v in range(2,11):
        key=f"h01_v{v:02}_"
        seq=np.arange(4)+v*10
        mask=np.array([True,False,True,False])
        match=np.array([1,-1,3,-1])
        targets.update({f"{v}_sequence":seq,f"{v}_measured_mask":mask,f"{v}_match":match,
                        f"{v}_measured_gas":np.ones((4,2))})
        cache.update({key+"sequence":seq[mask],key+"match":match[mask],
                      key+"A+C_soft":np.zeros((4,2)),key+"A+C_soft_residual":np.ones((2,2)),
                      key+"A+C_probe_residual":np.arange(len(cfg))[:,None,None]*np.ones((1,2,2))})
    for p in (30.,np.inf):
        ix=phase_indices(cfg,p)
        blocks=calibration_blocks(1,"A+C",p,cache,ix,targets)
        np.testing.assert_array_equal(empirical_q90(blocks),np.full(2,1 if np.isinf(p) else max(ix)))
    for left,right,passed in (([np.inf],[np.inf],True),([np.inf],[-np.inf],False),
                              ([np.nan],[0.],False),([True],[False],False)):
        require((difference(left,right)==0)==passed,"Nonfinite or mask comparison")
    sample=np.arange(22,dtype=float)
    truth=np.c_[sample,np.ones_like(sample)]
    diag=dict(segment=np.r_[np.zeros(20,int),1,1],match=np.arange(22),gas=truth,
              volume=np.r_[np.zeros(10),np.full(8,600.),np.full(4,2400.)])
    out=diag_rows(7,"stage4","test",np.inf,(truth+1.)[None],diag)
    require(out[0]["tail5_mae"]==out[0]["stop18_mae"]==1 and np.isnan(out[1]["native_r2_aux"]),
            "Tail, segment or constant-target R2")
    # Exercise reconstructed numerical learners independently of Stage 4 files.
    rng=np.random.default_rng(47)
    x=rng.normal(size=(96,7)); y=1+x[:,0]**2; weights=np.linspace(.6,1.4,len(x))
    val=rng.normal(size=(8,7))
    for target in ("log","L1"):
        key=("hgb",2,4,12,target)
        fn=fit_learner(x,y,weights,key)
        model=b.regressor(4,4,10.,12,"absolute_error" if target=="L1" else "squared_error")
        model.fit(x,np.log1p(y) if target=="log" else y,sample_weight=weights)
        np.testing.assert_allclose([fn(row) for row in val],a.inverse(model.predict(val),target),atol=1e-12,rtol=0)
    fn=fit_learner(x,y,weights,("rbf",.25,1.,"log"))
    expected=b.Kernel(x,weights,val).predict(np.log1p(y[:,None]),[(.25,1.)])[.25,1.]
    np.testing.assert_allclose([fn(row) for row in val],a.inverse(expected[:,0],"log"),atol=1e-12,rtol=0)
    # Stateful receipt simulation includes cleaning, 4/20 lags, spectral scores, PCA,
    # both observer families, a volume reset, withheld gas, and both probe schedules.
    n=96; wl=np.linspace(330.,1030.,1500)
    intensity=rng.integers(30,1300,size=(n,len(wl)),dtype=np.uint16)
    intensity[12,850]=65535
    raw=dict(wl=wl,group="6B",frames=intensity,oxygen=np.r_[np.arange(75)*2.,np.arange(n-75)*2.],
             gas=np.c_[sample.take(np.arange(n)%len(sample)),4+np.cos(np.arange(n))])
    recipe=(True,True,True,True); ids=(1,2,3)
    base=a.clean_native_batch(intensity,wl,"6B"); bounds=calibration([base])
    class Projector:
        def transform_frame(self,frame,wl,group):
            return frame[:16].astype(float)/1000,None,None
    model=SimpleNamespace(bounds={recipe:bounds},a_recipe=recipe,projector=Projector(),
        plug=dict(tau0=1.,V_eff=2.,q0=1.),global_models=[lambda x:2+x[0],lambda x:1+x[1]],
        experts=[[lambda x:2+x[24],lambda x:2+x[25]] for _ in ids],
        gate_keys=[("envelope",1.,.5,0.),("envelope_pca",2.,.2,.5)])
    raw_features=ReceiptFeatures(model,raw)
    features=np.stack([raw_features.step(frame)[recipe] for frame in intensity])
    ref=trajectory(base,bounds)
    # Matrix vs single-frame integration can differ in the last digits of the centroid/spread.
    np.testing.assert_allclose(features[:,:74],ref,rtol=1e-11,atol=1e-10)
    for j,lag in enumerate((4,20)):
        actual=features[:,94+6*j:100+6*j]
        np.testing.assert_array_equal(actual[:lag],0.)
        np.testing.assert_array_equal(actual[lag:],features[lag:,[27,COLOR,NIR,CENTROID,NA,K]]-
                                      features[:-lag,[27,COLOR,NIR,CENTROID,NA,K]])
    train={i:features*(1+i*.001) for i in ids}
    model.gate=OpticalGate(ids,train)
    model.mode_b=lambda features,o: np.array([2+o[-1],3+features[recipe][0]])
    params=np.array([[2.,35.,0.,0.,0.],[80.,.25,1.,1.,0.]])
    model.params={m:np.tile(params[None],(5,1,1)) for m in c.MODES}
    clean=online(model,raw)
    target=dict(gas=raw["gas"],volume=raw["oxygen"])
    from models_q3 import lookbacks
    for mode,soft_name in (("A+C","A"),("MoE+C","MoE"),("B+C","B")):
        use=mode=="B+C"
        src=lookbacks(raw["oxygen"] if use else np.zeros(n),1.,2.,1.,use)
        np.testing.assert_array_equal(src,clean["source_B" if use else "source_A"])
        ctx=dict(soft=clean["soft_"+soft_name],gas=raw["gas"],source=src,excess=np.zeros(n))
        replay=s3.replay(0,mode,target,ctx,model.params[mode])
        for p in AUDIT_PERIODS:
            ix=phase_indices(cfg,p)[0]
            np.testing.assert_allclose(clean[f"{mode}_{p}_pred"],replay[ix],rtol=0,atol=1e-12)
    positions=cutoffs(np.r_[np.zeros(75,int),np.ones(n-75,int)],clean["B+C_30.0_update"])
    require(len(set(k for _,k in positions))==5,"Cutoff resolution")
    k=positions[2][1]
    changed=online(model,tamper(raw,k,11))
    for key in clean:
        require(difference(clean[key][:k+1],changed[key][:k+1])==0,"Synthetic future leakage: "+key)
    require(not np.array_equal(clean["oxygen_features"][k+1:],changed["oxygen_features"][k+1:]),"Tamper ineffective")
    altered=raw["gas"].copy()
    altered[~clean["B+C_30.0_read"]]=9999.
    changed=online(model,dict(raw,gas=altered),limit=k+1)
    for mode in c.MODES:
        key=f"{mode}_30.0_pred"
        np.testing.assert_array_equal(changed[key],clean[key][:k+1])
    for value in (np.nan,1e9):
        spectral=online(model,dict(raw,oxygen=np.full(n,value)),spectrum_only=True)
        for key in spectral: np.testing.assert_array_equal(spectral[key],clean[key])
    print("Synthetic checks passed: weighted intervals, endpoints, diagnostics, schedules, numerical learners, "
          "cleaned features and lags, mixed observer parity, unique cutoffs, future/unread/oxygen isolation.")


def run(workers):
    require(workers>=1,"--workers must be positive")
    marker=b.OUT/"parity_check.json"
    require(marker.is_file(),"Model parity_check.json is required")
    verified=json.loads(marker.read_text(encoding="utf8"))
    require(verified["primary_rows"]==12538 and verified["checked_inner_splits"]==180
            and verified["no_probe_identity"]==0,
            "Model parity checks are incomplete")
    OUT.mkdir(parents=True,exist_ok=True)
    tables()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records=[row for heat in pool.map(audit_fold,c.IDS) for row in heat]
    detail=pd.DataFrame(records)
    detail.to_csv(OUT/"causal_audit_detail.csv",index=False)
    counts={test:len(detail.loc[detail.test==test,["heat","cutoff"]].drop_duplicates())
            for test in ("future","unread_gas","zero_oxygen")}
    maxima=detail.groupby(["test","component"]).max_abs_diff.max()
    passed=bool(detail.passed.all() and counts==dict(future=50,unread_gas=50,zero_oxygen=10))
    # JSON null denotes a non-comparable shape, mask or nonfinite pattern; the failed rows retain infinity.
    b.dump(OUT/"causal_audit.json",dict(passed=passed,cutoff_count=counts["future"],tested=counts,
           workers=workers,archive_tolerance=1e-10,future_tolerance=1e-12,unread_and_oxygen_tolerance=0.,
           max_abs_diff={test:{k:(float(x) if np.isfinite(x) else None) for k,x in vals.droplevel(0).items()}
                         for test,vals in maxima.groupby(level=0)},
           failed_rows=int((~detail.passed).sum()),total_rows=len(detail)))
    require(passed,"Causal audit failed; see causal_audit_detail.csv")
    print("Validation finished. See",OUT)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--unit-test",action="store_true")
    args=parser.parse_args()
    if args.unit_test: unit_tests()
    else: run(args.workers)
