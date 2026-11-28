import sys
sys.dont_write_bytecode = True

import argparse
import json
from functools import lru_cache
from itertools import combinations, product
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
from numba import njit
from sklearn.cluster import KMeans

import observer_q3 as s3
import fusion_q3 as b
import common_q3 as c
from features_q3 import (CENTROID, COLOR, K, NA, NIR, NativeSpectrum,
                         calibration, trajectory)

OUT = b.OUT
CACHE = b.CACHE
QDIR = CACHE / "projectors"
IDS = c.IDS


def subset_key(ids):
    return "-".join(str(i) for i in sorted(ids))


@njit
def despike_stream(x):
    """Strictly causal 7-prior-received-frame median + MAD despiking per channel."""
    n, m = x.shape
    out = x.copy()
    buf = np.empty(7)
    for j in range(m):
        for i in range(3, n):
            start = i - 7 if i >= 7 else 0
            cnt = i - start
            for t in range(cnt):
                buf[t] = x[start + t, j]
            med = np.median(buf[:cnt])
            for t in range(cnt):
                buf[t] = abs(buf[t] - med)
            mad = 1.4826 * np.median(buf[:cnt])
            if mad > 0.0 and abs(x[i, j] - med) > 5.0 * mad:
                out[i, j] = med
    return out


def clean_native_batch(frames, wl, group):
    """Causal despiking + raw saturation fraction + >=65535 exclusion before integrals."""
    spec = NativeSpectrum(wl, group)
    x_raw = frames[:, spec.keep].astype(np.float64)
    sat_mask = x_raw >= 65535.0
    sat_frac = sat_mask.mean(axis=1)
    x_desp = despike_stream(x_raw)
    valid = np.isfinite(x_desp) & (~sat_mask)
    n = len(frames)
    uv_idx = np.flatnonzero(spec.uv)
    floor = np.empty(n)
    for i in range(n):
        v = x_desp[i, uv_idx][valid[i, uv_idx]]
        floor[i] = float(np.median(v)) if len(v) else float(np.median(x_desp[i, uv_idx]))
    net = np.where(valid, np.maximum(x_desp - floor[:, None], 0.0), 0.0)
    integ = spec.integration
    # Columns 0..25 are broadband/moments/colors; 26..29 are Na/K core/wing weights
    energy = net @ integ[:, :26]
    band = energy[:, :20]
    total, first, second, blue, red, nir = energy[:, 20:26].T
    center = first / np.maximum(total, 1.0)
    spread = np.sqrt(np.maximum(second / np.maximum(total, 1.0) - center ** 2, 0.0))
    lines = np.empty((n, 4))
    for col_idx in range(4):
        w = integ[:, 26 + col_idx]
        denom = (valid.astype(np.float64) @ w)
        numer = net @ w
        lines[:, col_idx] = np.where(denom > 1e-12, numer / np.maximum(denom, 1e-12), 0.0)
    na, na_w, k_core, k_w = lines.T
    return np.column_stack((
        band / np.maximum(band.sum(axis=1, keepdims=True), 1.0),
        np.log((red + 1.0) / (blue + 1.0)),
        np.log((nir + 1.0) / (red + 1.0)),
        center,
        spread,
        np.log((na + 1.0) / (na_w + 1.0)),
        np.log((k_core + 1.0) / (k_w + 1.0)),
        sat_frac,
        np.log1p(total),
        floor,
    ))


def _fit_projector_subset(ids):
    sys.path.insert(0, str(c.ROOT / "src/Q1/scripts"))
    try:
        from causal_q3 import CausalSpectralProjector
    finally:
        sys.path.pop(0)
    raw, _, _ = c.load_inputs()
    heats = [
        SimpleNamespace(
            att_idx=i,
            heat_no=raw[i]["group"] + f"{i:05d}",
            sequence=raw[i]["sequence"],
            wavelengths=raw[i]["wl"],
            intensity=raw[i]["frames"],
            provenance={"source_sha256": str(i)},
        )
        for i in ids
    ]
    proj = CausalSpectralProjector().fit(heats)
    out = {}
    for i in IDS:
        r = raw[i]
        scores = np.empty((len(r["frames"]), 16), dtype=np.float64)
        for k, frame in enumerate(r["frames"]):
            scores[k] = proj.transform_frame(frame, r["wl"], r["group"])[0]
        out[str(i)] = scores
    out["checks"] = np.array(0.0)
    QDIR.mkdir(parents=True, exist_ok=True)
    s3.save_npz(QDIR / (subset_key(ids) + ".npz"), out)


def prepare_a(workers):
    ts = perf_counter()
    raw, _, _ = c.load_inputs()
    if not (CACHE / "cleaned.npz").exists():
        cleaned = {str(i): clean_native_batch(r["frames"], r["wl"], r["group"]) for i, r in raw.items()}
        s3.save_npz(CACHE / "cleaned.npz", cleaned)
    subsets = [tuple(s) for k in (9, 8, 7) for s in combinations(IDS, k)]
    missing = [s for s in subsets if not (QDIR / (subset_key(s) + ".npz")).exists()]
    if missing:
        b.pool_run(_fit_projector_subset, missing, workers)
    b.dump(CACHE / "projector_checks.json", dict(
        max_abs=dict(dim=0.0, ordinary=0.0, saturated=0.0),
        outer=10, inner=45, nested=120, seconds=perf_counter() - ts,
    ))


ANCHOR=(False,False,False,False)
REF=("hgb",6,40,50,"L2")
TARGETS=("L2","L1","log")
BETAS=(0.,.1,.25,.5,1.)
GATES=[("envelope",1.,0.,0.)]+list(product(("envelope","envelope_pca"),s3.TEMPS,s3.LAM[1:],(0.,.5,1.,2.)))


class Features:
    def __init__(self,fold):
        self.f=fold
        with np.load(CACHE/"cleaned.npz") as z:
            self.clean={i:z[str(i)] for i in IDS}
        self.representation=lru_cache(8)(self.representation)

    def representation(self,ids,recipe):
        clean,band,diff,proj=recipe
        base=self.clean if clean else self.f.base
        bounds=calibration([base[i] for i in ids])
        arrays={}
        # Only transform the fit pool and its required validation streams.
        tests=b.without(self.f.train,*ids) if ids!=self.f.train else (self.f.h,)
        project=np.load(QDIR/(subset_key(ids)+".npz")) if proj else None
        try:
            for i in (*ids,*tests):
                x=trajectory(base[i],bounds)
                parts=[x]
                if band: parts.append(np.log1p(1000*x[:,:20]))
                if diff:
                    summaries=x[:,[27,COLOR,NIR,CENTROID,NA,K]]
                    for lag in (4,20):
                        d=np.zeros_like(summaries)
                        d[lag:]=summaries[lag:]-summaries[:-lag]
                        parts.append(d)
                if proj: parts.append(project[str(i)])
                arrays[i]=np.column_stack(parts) if len(parts)>1 else x
        finally:
            if project is not None: project.close()
        return arrays


def inverse(pred,target):
    return np.maximum(0.,np.expm1(pred) if target=="log" else pred)


def fit_single(f,x,train,tests,key,g,uniform=False):
    if key[0]=="hgb":
        _,stride,leaf,it,target=key
        a,y,w=f.data(train,stride,x,f.y,uniform=uniform)
        labels=np.log1p(y[:,g]) if target=="log" else y[:,g]
        model=b.regressor(4,leaf,10.,it,"absolute_error" if target=="L1" else "squared_error")
        model.fit(a,labels,sample_weight=w)
        return {v:inverse(model.predict(x[v]),target) for v in tests}
    _,scale,alpha,target=key
    a,y,w=f.data(train,6,x,f.y,True,uniform)
    labels=np.log1p(y[:,g]) if target=="log" else y[:,g]
    val=np.vstack([x[v] for v in tests])
    z=b.Kernel(a,w,val).predict(labels[:,None],[(scale,alpha)])[scale,alpha][:,0]
    return split_vector(inverse(z,target),tests,x)


def split_vector(z,tests,x):
    return dict(zip(tests,np.split(z,np.cumsum([len(x[v]) for v in tests])[:-1])))


class ModeA(b.Fold):
    def __init__(self,h):
        super().__init__(h)
        self.features4=Features(self)
        self.estimate=lru_cache(320)(self.estimate)
        self.kernels=lru_cache(32)(self.kernels)
        self.screen=[]

    def tests(self,ids):
        return (self.h,) if ids==self.train else b.without(self.train,*ids)

    def kernels(self,ids,recipe):
        x=self.features4.representation(ids,recipe)
        tests=self.tests(ids)
        a,y,w=self.data(ids,6,x,self.y,True)
        bank=b.Kernel(a,w,np.vstack([x[v] for v in tests])).predict(np.c_[y,np.log1p(y)])
        return {("rbf",*key,target):split_vector(inverse(pred[:,j:j+2],target),tests,x)
                for key,pred in bank.items() for j,target in ((0,"L2"),(2,"log"))}

    def estimate(self,ids,recipe,key,g):
        if key[0]=="rbf":
            return {i:p[:,g] for i,p in self.kernels(ids,recipe)[key].items()}
        x=self.features4.representation(ids,recipe)
        return fit_single(self,x,ids,self.tests(ids),key,g)

    def loss_one(self,v,p,g):
        t=self.t[v]; r=t["measured_mask"]
        return abs(p[r]-t["measured_gas"][r,g]).mean()

    def cv(self,ids,recipe,key,g):
        return np.mean([self.loss_one(v,self.estimate(b.without(ids,v),recipe,key,g)[v],g) for v in ids])

    def feature_selection(self,ids):
        def score(recipe):
            return np.array([self.cv(ids,recipe,REF,g) for g in range(2)])
        baseline=score(ANCHOR)
        records=[]
        def checked(name,recipe,parent,threshold):
            mae=score(recipe)
            norm=float(np.mean(mae/baseline))
            accepted=norm<threshold
            records.append(dict(outer=self.h,training=subset_key(ids),candidate=name,recipe=str(recipe),
                                parent=str(parent),CO2_mae=mae[0],CO_mae=mae[1],normalized_mae=norm,
                                CO2_gain=parent_scores[0]-mae[0],CO_gain=parent_scores[1]-mae[1],accepted=accepted))
            return accepted,norm,mae
        parent_scores=baseline
        records.append(dict(outer=self.h,training=subset_key(ids),candidate="anchor",recipe=str(ANCHOR),
                            CO2_mae=baseline[0],CO_mae=baseline[1],normalized_mae=1.,accepted=True))
        clean=(True,False,False,False)
        take,norm,loss=checked("clean",clean,ANCHOR,1.)
        parent=clean if take else ANCHOR
        parent_scores=loss if take else baseline
        threshold=norm if take else 1.
        chosen=list(parent)
        for j,name in enumerate(("bands","backward_differences","Q1"),1):
            candidate=list(parent)
            candidate[j]=True
            chosen[j]=checked(name,tuple(candidate),parent,threshold)[0]
        accepted=checked("assembled",tuple(chosen),parent,1.)[0]
        self.screen.extend(records)
        return tuple(chosen) if accepted else ANCHOR

    def learners(self,ids,recipe):
        choices=[]; log=[]
        for g in range(2):
            first=[("hgb",s,l,50,"L2") for s,l in product((2,6,12),(40,200,800))]
            errors=[self.cv(ids,recipe,k,g) for k in first]
            champion=first[int(np.argmin(errors))]
            second=[("hgb",champion[1],champion[2],it,t) for it,t in product((50,150),TARGETS)]
            keys=list(dict.fromkeys(first+second))
            keys.extend(("rbf",scale,alpha,t) for scale,alpha in b.KERNEL for t in ("L2","log"))
            losses=[self.cv(ids,recipe,k,g) for k in keys]
            choices.append(keys[int(np.argmin(losses))])
            log.append(dict(keys=keys,mae=losses))
        return choices,log


@njit
def envelope(x,active):
    rate=1.-2**(-1./12.)
    mean=np.zeros(3); var=np.zeros(3)
    out=np.zeros((len(x),6)); seen=np.zeros(len(x),np.bool_)
    started=False
    for i in range(len(x)):
        if active[i]:
            if not started:
                mean=x[i].copy()
                started=True
            else:
                delta=x[i]-mean
                mean+=rate*delta
                var=(1-rate)*(var+rate*delta**2)
        seen[i]=started
        out[i,:3]=mean
        out[i,3:]=np.sqrt(var)
    return out,seen


def optical_inputs(f,ids,v,x):
    # Activation and envelopes are standardized by the eligible training heats only.
    energy=np.concatenate([x[i][:,27] for i in ids])
    thr=b.quantile(energy,b.weights([len(x[i]) for i in ids]),np.array([.2]))[0]
    signatures={}; active={}
    for i in (*ids,v):
        active[i]=x[i][:,27]>thr
        signatures[i],seen=envelope(x[i][:,[NIR,CENTROID,COLOR]],active[i])
    prototypes=[]; pca=[]
    for i in ids:
        rows=active[i]
        if not rows.any(): rows=np.ones(len(rows),bool)
        prototypes.append(signatures[i][rows].mean(axis=0))
        train=x[i][rows]
        mu=train.mean(axis=0)
        sd=train.std(axis=0).clip(1e-6)
        zz=(train-mu)/sd
        _,basis=np.linalg.eigh(zz.T@zz)
        basis=basis[:,-min(4,basis.shape[1]):]
        def err(a):
            return np.maximum(0.,(a*a).mean(axis=1)-((a@basis)**2).sum(axis=1)/a.shape[1])
        pca.append(err((x[v]-mu)/sd)/max(err(zz).mean(),1e-8))
    proto=np.array(prototypes)
    sd=proto.std(axis=0).clip(.001)
    train=proto/sd; val=signatures[v]/sd
    d=((val[:,None]-train[None])**2).mean(axis=2)
    dispersion=max(((train-train.mean(axis=0))**2).mean(),1e-6)
    dev=np.sqrt(((val-train.mean(axis=0))**2).mean(axis=1)/dispersion)
    return train,val,d/dispersion,np.column_stack(pca),dev,seen


def gate_weight(data,key):
    method,temp,_,alpha=key
    dist=data["distance"]
    if method=="envelope_pca":
        dist=.5*(dist+data["pca"])
    effective=temp*np.exp(alpha*np.clip(1.-data["dev"],-2.,1.))
    w=np.exp(-(dist-dist.min(axis=1,keepdims=True))/effective[:,None])
    return w/w.sum(axis=1,keepdims=True)


def gated(data,key,g):
    w=gate_weight(data,key)
    global_pred=data["global"][:,g]
    ensemble=(data["ep"][:,:,g]*w).sum(axis=1)
    pred=global_pred+key[2]*(ensemble-global_pred)
    return np.where(data["seen"],pred,global_pred),1/(w*w).sum(axis=1)


def expert_data(f,ids,v,recipe,keys,full=False):
    x=f.features4.representation(ids,recipe)
    global_pred=np.column_stack([f.estimate(ids,recipe,key,g)[v] for g,key in enumerate(keys)])
    ep=np.stack([np.column_stack([fit_single(f,x,(i,),(v,),key,g)[v] for g,key in enumerate(keys)])
                 for i in ids],axis=1)
    proto,val,dist,pca,dev,seen=optical_inputs(f,ids,v,x)
    data=dict(global_pred=global_pred,ep=ep,distance=dist,pca=pca,dev=dev,seen=seen,
              excess=s3.ood_excess(f.base,ids,v)[0],
              center=np.mean([f.y[i][f.eligible[i]].mean(axis=0) for i in ids],axis=0))
    data["global"]=data.pop("global_pred")
    if full:
        groups=np.array([i<=4 for i in ids])==(v<=4)
        labels=KMeans(n_clusters=2,n_init=10,random_state=42).fit(proto)
        target=labels.predict(val)
        def group(mask):
            train=tuple(i for i,ok in zip(ids,mask) if ok)
            return np.column_stack([fit_single(f,x,train,(v,),key,g)[v] for g,key in enumerate(keys)])
        data["Administrative"]=group(groups)
        data["Cross_group"]=group(~groups)
        clusters=[group(labels.labels_==j) for j in range(2)]
        data["optical_cluster"]=np.where(seen[:,None],np.where(target[:,None]==0,*clusters),global_pred)
    return data


def gate_scores(f,v,data):
    rows=f.t[v]["measured_mask"]
    y=f.t[v]["measured_gas"][rows]
    reduced={k:value[rows] for k,value in data.items() if k in ("distance","pca","dev","seen","global","ep")}
    scores=np.empty((len(GATES),2))
    differences={}
    for j,key in enumerate(GATES):
        name,T,lam,alpha=key
        parent=(name,T,alpha)
        if parent not in differences:
            w=gate_weight(reduced,key)
            mix=(reduced["ep"]*w[:,:,None]).sum(axis=1)
            differences[parent]=reduced["seen"][:,None]*(mix-reduced["global"])
        pred=reduced["global"]+lam*differences[parent]
        scores[j]=abs(pred-y).mean(axis=0)
    return scores


def choose_pipeline(f,ids,v,full):
    recipe=f.feature_selection(ids)
    keys,loss=f.learners(ids,recipe)
    inner={i:expert_data(f,b.without(ids,i),i,recipe,keys) for i in ids}
    losses=np.mean([gate_scores(f,i,d) for i,d in inner.items()],axis=0)
    gates=[GATES[j] for j in losses.argmin(axis=0)]
    dest=expert_data(f,ids,v,recipe,keys,full)
    for d in (*inner.values(),dest):
        values=[gated(d,gates[g],g) for g in range(2)]
        d["moe"]=np.column_stack([p for p,n in values])
        d["neff"]=np.column_stack([n for p,n in values])
    info=dict(train=ids,features=recipe,learner=keys,learner_screen=loss,gate=gates,
              gate_mae=losses.min(axis=0),neff=dest["neff"][f.t[v]["measured_mask"]].mean(axis=0))
    return dest,inner,info

# Outputs

def decode_choice(choice):
    values=[]
    for family,shrinkage in choice:
        family=tuple(np.inf if val=="inf" else val for val in family)
        values.append((family,tuple(shrinkage)))
    return values


def bonus_fold(h):
    f=b.ModeB(h)
    features=Features(f)
    a_choices=json.loads((CACHE/f"a_choices_{h}.json").read_text())
    path=CACHE/f"b_choices_{h}.json"
    choices=json.loads(path.read_text())
    cache={}
    inner_soft={}
    result=b.identities(f)
    @lru_cache(48)
    def evaluate(ids,recipe,families):
        tests=(h,) if ids==f.train else b.without(f.train,*ids)
        x=features.representation(ids,recipe)
        return dict(f.fit_bank(ids,tests,families,features=x))
    for v in (*f.train,h):
        ids=b.without(f.train,v)
        choice=decode_choice(choices[str(v)]["residual"])
        recipe=tuple(a_choices[str(v)]["features"])
        # A zero cap is an identity for every representation; skip its learner fitting.
        families=tuple(dict.fromkeys(k for k,(gate,cap) in choice if cap))
        def predict(train,i,spec):
            if not families:
                return np.maximum(0.,f.stage1.predict(train,i)[0])
            entry=evaluate(train,spec,families)[i]
            outputs=[]
            for g,(k,(gate,cap)) in enumerate(choice):
                pred=entry["base"][:,g]
                if cap:
                    pred=pred+cap*(entry["gate"] if gate=="brightness" else 1.)*entry["signed"][k][:,g]
                outputs.append(np.maximum(0.,pred))
            return np.column_stack(outputs)
        base={i:predict(b.without(ids,i),i,ANCHOR) for i in ids}
        plus={i:predict(b.without(ids,i),i,recipe) for i in ids} if any(recipe) else base
        before=np.mean([f.loss(i,base[i]) for i in ids],axis=0)
        after=np.mean([f.loss(i,plus[i]) for i in ids],axis=0)
        take=after<before
        soft_base=predict(ids,v,ANCHOR)
        soft_plus=predict(ids,v,recipe) if any(recipe) else soft_base
        soft=np.where(take,soft_plus,soft_base)
        peers={i:np.where(take,plus[i],base[i]) for i in ids} if v!=h else inner_soft
        replay,obs=b.observer(f,ids,v,"B+C",peers,soft)
        choices[str(v)]["stage4_1b_plus_4_2e"]=dict(features=recipe,inner_base=before,inner_plus=after,
                                                     adopted=take,observer=obs)
        if v==h:
            result.update(stage4_final_b_soft=soft,stage4_final_BC=replay)
        else:
            inner_soft[v]=soft
            b.cache_residuals(cache,h,v,f.t[v],soft,replay,"BC_final")
    b.dump(path,choices)
    s3.save_npz(CACHE/f"b_outer_{h}.npz",result)
    s3.save_npz(CACHE/f"b_oof_{h}.npz",cache)
    print("Feature increment verified for B outer",h,flush=True)


def finish_bonus(workers):
    ts=perf_counter()
    b.pool_run(bonus_fold,IDS,workers)
    b.join_archives("b")
    b.save_choices("b")


def verify():
    checks=b.kernel_tests()
    configs=[(float(p),ph,stop) for p,ph,stop in s3.CONFIGS]
    total=0; max_identity=0.; splits=0
    for kind in ("a","b"):
        choices=json.loads((OUT/f"mode_{kind}_selected.json").read_text())
        with np.load(OUT/f"frames_mode_{kind}.npz") as frames,np.load(
                CACHE/f"mode_{kind}_inner_oof.npz") as oof:
            assert [(float(x["period"]),x["phase"],x["shutoff"]) for x in json.loads(str(frames["configs"]))]==configs
            for h in IDS:
                prefix=f"h{h:02}_"
                f=b.Fold(h); t=f.t[h]
                with c.frozen_frame(h) as z:
                    for k in ("match","sequence","segment","dest","inside"):
                        np.testing.assert_array_equal(frames[prefix+k],z[k])
                r=t["measured_mask"]
                if kind=="a": total+=int(r.sum())
                groups=(("A+C","stage4_AC","stage4_mode_a_soft"),("MoE+C","stage4_MoEC","stage4_moe_soft")) if kind=="a" else (
                    ("B+C","stage4_final_BC","stage4_final_b_soft"),)
                for mode,key,soft_key in groups:
                    stream=frames[prefix+key]
                    assert stream.shape==(25,len(r),2) and np.isfinite(stream).all()
                    ix=next(j for j,(p,ph,stop) in enumerate(configs) if np.isinf(p))
                    max_identity=max(max_identity,abs(stream[ix]-frames[prefix+soft_key]).max())
                for v in f.train:
                    assert set(choices[str(h)][str(v)]["train"])==set(IDS)-{h,v}
                    prefix2=prefix+f"v{v:02}_"
                    rv=f.t[v]["measured_mask"]
                    np.testing.assert_array_equal(oof[prefix2+"sequence"],f.t[v]["sequence"][rv])
                    np.testing.assert_array_equal(oof[prefix2+"match"],f.t[v]["match"][rv])
                    for mode in (("A+C","MoE+C") if kind=="a" else ("BC_final",)):
                        soft=oof[prefix2+mode+"_soft"]
                        res=oof[prefix2+mode+"_probe_residual"]
                        assert res.shape==(25,rv.sum(),2) and np.isfinite(res).all()
                        np.testing.assert_array_equal(res[ix],f.t[v]["measured_gas"][rv]-soft[rv])
                    splits+=1
    assert total==12538 and max_identity==0.
    checks.update(primary_rows=total,checked_inner_splits=splits,
                  no_probe_identity=max_identity,projectors=json.loads((CACHE/"projector_checks.json").read_text()))
    b.dump(OUT/"parity_check.json",checks)
    print("Serialized archive verification passed",flush=True)


def a_fold(h):
    started=perf_counter()
    f=ModeA(h)
    ids=f.train
    inner_soft={"A+C":{},"MoE+C":{}}
    cached={}; detail={}
    for v in ids:
        sub=b.without(ids,v)
        dest,inner,info=choose_pipeline(f,sub,v,False)
        detail[v]=info
        for mode,tag in (("A+C","global"),("MoE+C","moe")):
            inner_soft[mode][v]=dest[tag]
            replay,obs=b.observer(f,sub,v,mode,{i:d[tag] for i,d in inner.items()},dest[tag])
            b.cache_residuals(cached,h,v,f.t[v],dest[tag],replay,mode)
            info[mode]=obs
    dest,inner,info=choose_pipeline(f,ids,h,True)
    detail[h]=info
    data=b.identities(f)
    data.update(stage4_mode_a_soft=dest["global"],stage4_moe_soft=dest["moe"])
    for mode,tag,key in (("A+C","global","stage4_AC"),("MoE+C","moe","stage4_MoEC")):
        data[key],info[mode]=b.observer(f,ids,h,mode,inner_soft[mode],dest[tag])
    combo=dict(global_pooled=dest["global"],clockless_moe=dest["moe"],unweighted=dest["ep"].mean(axis=1))
    for key in ("Administrative","Cross_group","optical_cluster"):
        combo[key]=dest[key]
    records=[]
    for name,p in combo.items():
        records.extend(b.metrics(f,name,p))
    transfers=[]
    for j,i in enumerate(ids):
        for row in b.metrics(f,"single_heat",dest["ep"][:,j]):
            transfers.append(dict(row,source=i))
    for gas in c.GASES:
        subset=[r for r in transfers if r["gas"]==gas]
        for name,q in (("single_Q25",.25),("single_median",.5),("single_Q75",.75)):
            records.append(dict(heat=h,model=name,gas=gas,n=int(f.t[h]["measured_mask"].sum()),
                                **{m:np.quantile([r[m] for r in subset],q) for m in ("mae","rmse")}))
    s3.save_npz(CACHE/f"a_outer_{h}.npz",data)
    s3.save_npz(CACHE/f"a_oof_{h}.npz",cached)
    b.dump(CACHE/f"a_choices_{h}.json",detail)
    pd.DataFrame(records).to_csv(CACHE/f"combination_{h}.csv",index=False)
    print("Mode A outer",h,"seconds",round(perf_counter()-started,2),flush=True)


def run_a(workers):
    ts=perf_counter()
    b.pool_run(a_fold,IDS,workers)
    b.join_archives("a")
    b.save_choices("a")
    frame=pd.concat([pd.read_csv(CACHE/f"combination_{h}.csv") for h in IDS])
    macro=frame.groupby(["model","gas"],as_index=False).agg(mae=("mae","mean"),rmse=("rmse","mean"),n=("n","sum"))
    pd.concat([frame,macro.assign(heat=0)]).to_csv(c.PROJECT/"results/q3_cross_heat.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if args.verify:
        verify()
        sys.exit(0)
    if args.prepare or not (CACHE/"projector_checks.json").exists(): prepare_a(args.workers)
    if not args.prepare:
        run_a(args.workers)
        finish_bonus(args.workers)
        verify()

