import sys
sys.dont_write_bytecode = True

import observer_q3 as s3
import common_q3 as c
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations, product
from time import perf_counter
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist, pdist
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from features_q3 import COMPACT_V2, NativeSpectrum, calibration, oxygen_features, trajectory
from models_q3 import RESIDUAL, ridge

OUT = c.PROJECT/"results/models"
CACHE = Path(os.environ.get("Q3_TRAINING_CACHE", c.ROOT/".cache/q3/models"))
IDS = c.IDS
KERNEL = tuple(product((.25,1.,4.),(.1,1.,10.,100.)))
SHRINK = (("constant",0.), *product(("constant","brightness"),(.25,.5,.75,1.)))
BHGB = tuple(product((2,3),(100,300),(10.,50.),(50,100)))
FAMILIES = ([("ridge",a) for a in RESIDUAL]+[("hgb",*p) for p in BHGB]+[("rbf",*p) for p in KERNEL])


def dump(path,obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(s3.clean(obj),indent=2,allow_nan=False),encoding="utf8")
    temp.replace(path)


def without(ids,*excluded):
    return tuple(i for i in ids if i not in excluded)


def weights(lengths,uniform=False):
    n = sum(lengths)
    return np.ones(n) if uniform else np.repeat(n/(np.array(lengths)*len(lengths)),lengths)


def quantile(x,w,q):
    order = np.argsort(x)
    return x[order[np.searchsorted(np.cumsum(w[order]),q*w.sum()).clip(0,len(x)-1)]]


def regressor(depth,leaf,l2,it,loss="squared_error"):
    return HGB(loss=loss,max_depth=depth,max_leaf_nodes=15,min_samples_leaf=leaf,
               l2_regularization=l2,max_iter=it,learning_rate=.09,max_bins=63,
               early_stopping=False,random_state=42)


class Kernel:
    def __init__(self,x,w,test):
        mean = np.average(x,axis=0,weights=w)
        sd = np.sqrt(np.average((x-mean)**2,axis=0,weights=w)).clip(1e-8)
        z = (x-mean)/sd
        self.root = np.sqrt(w)
        sample = z[np.linspace(0,len(z)-1,min(512,len(z)),dtype=int)]
        pair = pdist(sample,"sqeuclidean")
        self.band = np.median(pair[pair>0]) if np.any(pair>0) else 1.
        self.train = cdist(z,z,"sqeuclidean")
        self.val = cdist((test-mean)/sd,z,"sqeuclidean")

    def predict(self,y,grid=KERNEL):
        out = {}
        for scale in dict.fromkeys(g for g,_ in grid):
            kernel = np.exp(-scale/self.band*self.train)
            cross = np.exp(-scale/self.band*self.val)*self.root
            gram = self.root[:,None]*kernel*self.root
            for g,alpha in grid:
                if g!=scale:
                    continue
                mat = gram.copy()
                mat.flat[::len(mat)+1] += alpha
                coef = cho_solve(cho_factor(mat,overwrite_a=True,check_finite=False),
                                 self.root[:,None]*y,check_finite=False)
                out[g,alpha] = cross@coef
        return out


def initialize():
    OUT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    raw,alignment,plugs = c.load_inputs()
    targets = c.build_fold_inner_targets(raw,alignment,plugs)
    counts = c.self_test_targets(targets)
    bases = {str(i):NativeSpectrum(r["wl"],r["group"]).batch(r["frames"]) for i,r in raw.items()}
    s3.save_npz(CACHE/"base.npz",bases)
    for h in IDS:
        data = {}
        for i in IDS:
            t = targets[h,i]
            for k in ("segment","gas","y","match","volume","measured_mask","measured_gas","source_B+C",
                      "source_A+C","source_MoE+C","dest","sequence","inside","ok"):
                data[f"{i}_{k}"] = t[k]
        s3.save_npz(CACHE/f"targets_{h}.npz",data)
    return counts


class Fold:
    def __init__(self,h):
        self.h = h
        self.train = without(IDS,h)
        with np.load(CACHE/f"targets_{h}.npz") as z:
            self.t = {i:{k.split("_",1)[1]:z[k] for k in z.files if k.startswith(f"{i}_")} for i in IDS}
        with np.load(CACHE/"base.npz") as z:
            self.base = {i:z[str(i)] for i in IDS}
        self.oxy = {i:oxygen_features(t["volume"]) for i,t in self.t.items()}
        self.y = {i:t["y"] for i,t in self.t.items()}
        self.eligible = {i:np.flatnonzero(t["ok"]&(t["segment"]==0)) for i,t in self.t.items()}

    def rows(self,i,stride,cap=False):
        r = self.eligible[i][::stride]
        return r[np.linspace(0,len(r)-1,256,dtype=int)] if cap and len(r)>256 else r

    def data(self,ids,stride,x,y,cap=False,uniform=False):
        rows = [self.rows(i,stride,cap) for i in ids]
        return (np.vstack([x[i][r] for i,r in zip(ids,rows)]),
                np.concatenate([y[i][r] for i,r in zip(ids,rows)]),weights([len(r) for r in rows],uniform))

    def loss(self,i,p):
        r = self.t[i]["measured_mask"]
        return abs(p[r]-self.t[i]["measured_gas"][r]).mean(axis=0)

    def features(self,ids,tests):
        bounds = calibration([self.base[i] for i in ids])
        return {i:trajectory(self.base[i],bounds) for i in (*ids,*tests)}


def kernel_tests():
    x=np.arange(24,dtype=float)[:,None]
    y=-1.-x[:,0]/10
    signed=regressor(2,3,10.,50).fit(x,y).predict(x)
    assert signed.max()<0
    base=x[:,0]-5
    np.testing.assert_array_equal(np.maximum(0.,base+0.*signed),np.maximum(0.,base))
    w=np.linspace(.5,1.5,len(y))
    k=Kernel(x,w,x)
    actual=k.predict(y[:,None],[(1.,1.)])[1.,1.][:,0]
    raw=np.exp(-k.train/k.band)
    ref=raw@np.linalg.solve(raw+np.diag(1/w),y)
    diff=float(abs(actual-ref).max())
    assert diff<1e-12
    return dict(signed_hgb_max=float(signed.max()),gamma_zero_max_abs=0.,weighted_krr_max_abs=diff)

# Mode B training

class Oxygen:
    """Per-training-subset fits, including the subfolds used to choose OOF targets."""
    def __init__(self,fold):
        self.f=fold
        self.design={key:{} for key in ("add","mult")}
        for i,o in fold.oxy.items():
            self.design["add"][i]=o
            self.design["mult"][i]=np.c_[o[:,-1,None]*o[:,:14],o[:,:14]]

    @lru_cache(None)
    def fits(self,ids,key):
        f=self.f
        x,y,w=f.data(ids,2,self.design[key],f.y)
        mean=np.average(x,axis=0,weights=w)
        sd=np.sqrt(np.average((x-mean)**2,axis=0,weights=w)).clip(1e-7)
        z=(x-mean)/sd
        ym=np.average(y,axis=0,weights=w)
        gram=(z.T*w)@z
        rhs=(z.T*w)@(y-ym)
        models=[]
        for a in s3.WIDE_OXY:
            coef=np.linalg.solve(gram+a*np.eye(len(gram)),rhs)/sd[:,None]
            models.append((coef,ym-mean@coef))
        return models

    @lru_cache(None)
    def losses(self,ids,v,key):
        x=self.design[key][v]
        return np.array([self.f.loss(v,np.maximum(0.,x@coef+offset)) for coef,offset in self.fits(ids,key)])

    @lru_cache(None)
    def select(self,ids):
        bank=np.stack([np.mean([self.losses(without(ids,v),v,k) for v in ids],axis=0)
                       for k in self.design])
        return bank

    def predict(self,ids,v,structure=None):
        bank=self.select(ids)
        cols=[]; choices=[]
        for g in range(2):
            if structure is None:
                k,a=np.unravel_index(bank[:,:,g].argmin(),bank.shape[:2])
            else:
                k=list(self.design).index(structure)
                a=bank[k,:,g].argmin()
            key=list(self.design)[k]
            coef,offset=self.fits(ids,key)[a]
            cols.append(self.design[key][v]@coef[:,g]+offset[g])
            choices.append((key,s3.WIDE_OXY[a]))
        return np.column_stack(cols),choices


class ModeB(Fold):
    def __init__(self,h):
        super().__init__(h)
        self.stage1=Oxygen(self)
        self.bank={}
        self.selections={}
        self.matrix={}

    def residual_targets(self,ids):
        return {i:self.y[i]-self.stage1.predict(without(ids,i),i)[0] for i in ids}

    def fit_bank(self,ids,tests,wanted=FAMILIES,uniform=False,features=None):
        x=self.features(ids,tests) if features is None else features
        residual=self.residual_targets(ids)
        vals=np.vstack([x[i] for i in tests])
        lengths=[len(x[i]) for i in tests]
        train,yy,w=self.data(ids,2,x,residual,uniform=uniform)
        ox=np.vstack([self.oxy[i][self.rows(i,2),:14] for i in ids])
        valox=np.vstack([self.oxy[i][:,:14] for i in tests])
        full=np.column_stack((train,ox))
        vf=np.column_stack((vals,valox))
        res={}
        for key in wanted:
            if key[0]=="ridge":
                if np.isinf(key[1]):
                    res[key]=np.zeros((len(vf),2))
                else:
                    cols=list(COMPACT_V2)+list(range(74,train.shape[1]))
                    res[key]=ridge(train[:,cols],yy,w,key[1]).predict(vals[:,cols])
        for depth,leaf,l2 in dict.fromkeys(k[1:4] for k in wanted if k[0]=="hgb"):
            iters=[k[4] for k in wanted if k[:4]==("hgb",depth,leaf,l2)]
            for g in range(2):
                estimator=regressor(depth,leaf,l2,max(iters)).fit(full,yy[:,g],sample_weight=w)
                for it,pred in enumerate(estimator.staged_predict(vf),1):
                    if it in iters:
                        key=("hgb",depth,leaf,l2,it)
                        if key not in res: res[key]=np.empty((len(vf),2))
                        res[key][:,g]=pred
        kernels=[k[1:] for k in wanted if k[0]=="rbf"]
        if kernels:
            both={i:np.column_stack((x[i],self.oxy[i][:,:14])) for i in ids}
            xx,y,wk=self.data(ids,6,both,residual,True,uniform)
            for k,p in Kernel(xx,wk,vf).predict(y,kernels).items():
                res[("rbf",*k)]=p
        energies=[x[i][:,27] for i in ids]
        q=quantile(np.concatenate(energies),weights(list(map(len,energies))),np.array([.2,.8]))
        gate=(np.clip((vals[:,27]-q[0])/(q[1]-q[0]),0,1) if q[1]>q[0]+1e-9 else np.ones(len(vals)))
        start=0
        for i,n in zip(tests,lengths):
            sl=slice(start,start+n)
            base,choice=self.stage1.predict(ids,i)
            yield i,dict(base=base,oxygen=choice,gate=gate[sl],signed={k:p[sl] for k,p in res.items()})
            start+=n

    def loss_bank(self,entry,i):
        r=self.t[i]["measured_mask"]
        y=self.t[i]["measured_gas"][r]
        base=entry["base"][r]
        gate=entry["gate"][r,None]
        out=np.empty((len(FAMILIES),len(SHRINK),2))
        for j,k in enumerate(FAMILIES):
            residual=entry["signed"][k][r]
            for a,(kind,cap) in enumerate(SHRINK):
                pred=np.maximum(0.,base+cap*(gate if kind=="brightness" else 1.)*residual)
                out[j,a]=abs(pred-y).mean(axis=0)
        return out

    def prepare_banks(self):
        # Each complementary pair shares a learner fit, never a supervised target across outer plugs.
        for n in (7,8):
            for ids in combinations(self.train,n):
                for v,entry in self.fit_bank(ids,without(self.train,*ids)):
                    self.bank[ids,v]=entry
                    self.matrix[ids,v]=self.loss_bank(entry,v)

    def choose(self,ids):
        loss=np.mean([self.matrix[without(ids,v),v] for v in ids],axis=0)
        out=[]
        for g in range(2):
            j,a=np.unravel_index(loss[:,:,g].argmin(),loss.shape[:2])
            out.append((FAMILIES[j],SHRINK[a]))
        return out


def apply_residual(entry,choices):
    cols=[]
    for g,(k,(kind,cap)) in enumerate(choices):
        gate=entry["gate"] if kind=="brightness" else 1.
        cols.append(np.maximum(0.,entry["base"][:,g]+cap*gate*entry["signed"][k][:,g]))
    return np.column_stack(cols)


def observer(f,ids,v,mode,inner,soft):
    """Inner streams are supplied by the caller; holdout v is absent from all their fits."""
    assert set(inner)==set(ids) and v not in ids
    z={f"new_{i}_{mode}":p for i,p in {**inner,v:soft}.items()}
    for i in (*ids,v):
        z[f"excess_{i}"]=np.zeros(len(f.y[i]))
    ctx=s3.contexts(v,mode,"new",z,{i:f.t[i] for i in (*ids,v)})
    training=[ctx[i] for i in ids]
    choices=s3.tune_families(v,mode,"4",training,[])
    par,loss=s3.tune_column(training,s3.parameters(choices,"winner"),2,s3.EPS_GRID)
    return s3.replay(v,mode,f.t[v],ctx[v],par),dict(family=[s["winner"] for s in choices],
                 params=par,epsilon_loss=loss,train=ids)


def cache_residuals(output,h,v,t,soft,observed,mode):
    r=t["measured_mask"]
    prefix=f"h{h:02}_v{v:02}_"
    truth=t["measured_gas"][r]
    output[prefix+"sequence"]=t["sequence"][r]
    output[prefix+"match"]=t["match"][r]
    output[prefix+mode+"_soft"]=soft
    output[prefix+mode+"_soft_residual"]=truth-soft[r]
    output[prefix+mode+"_probe_residual"]=truth[None]-observed[:,r,:]


def identities(f):
    return {key:f.t[f.h][key] for key in ("sequence","match","segment","dest","inside")}


def b_fold(h):
    ts=perf_counter()
    f=ModeB(h)
    f.prepare_banks()
    ids=f.train
    detail={}
    for v in (*ids,h):
        sub=without(ids,v)
        detail[v]=dict(train=sub,residual=f.choose(sub),oxygen=f.stage1.predict(sub,v)[1])
    dump(CACHE/f"b_choices_{h}.json",detail)
    print("Mode B outer",h,"seconds",round(perf_counter()-ts,2),flush=True)


def pool_run(fn,jobs,workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fn,jobs))


def join_archives(kind):
    frames={"configs":s3.json_text([dict(period=p,phase=ph,shutoff=s) for p,ph,s in s3.CONFIGS])}
    oof=dict(configs=frames["configs"])
    identity={"match","sequence","segment","dest","inside"}
    outputs={"a":{"stage4_mode_a_soft","stage4_moe_soft","stage4_AC","stage4_MoEC"},
             "b":{"stage4_final_b_soft","stage4_final_BC"}}
    for h in IDS:
        with np.load(CACHE/f"{kind}_outer_{h}.npz") as z:
            for key in z.files:
                if key in identity | outputs[kind]: frames[f"h{h:02}_{key}"]=z[key]
        with np.load(CACHE/f"{kind}_oof_{h}.npz") as z:
            for key in z.files: oof[key]=z[key]
    s3.save_npz(OUT/f"frames_mode_{kind}.npz",frames)
    s3.save_npz(CACHE/f"mode_{kind}_inner_oof.npz",oof)


def metrics(f,key,p):
    t=f.t[f.h]
    r=t["measured_mask"]
    err=p[r]-t["measured_gas"][r]
    return [dict(heat=f.h,model=key,gas=gas,n=int(r.sum()),mae=abs(err[:,g]).mean(),
                 rmse=np.sqrt((err[:,g]**2).mean())) for g,gas in enumerate(c.GASES)]


def compact_choices(kind, selected):
    """Keep final outer parameters and the lineage needed to audit inner folds."""
    compact = {}
    for h, folds in selected.items():
        outer = str(h)
        compact[outer] = {}
        for v, row in folds.items():
            if str(v) != outer:
                compact[outer][str(v)] = {"train": row["train"]}
                continue
            keys = ("train", "features", "learner", "gate", "A+C", "MoE+C") if kind == "a" else (
                "train", "oxygen", "residual", "stage4_1b_plus_4_2e")
            result = {key: row[key] for key in keys if key in row}
            for key in ("A+C", "MoE+C"):
                if key in result:
                    result[key] = {k: result[key][k] for k in ("params", "family", "train")}
            if "stage4_1b_plus_4_2e" in result:
                bonus = result["stage4_1b_plus_4_2e"]
                result["stage4_1b_plus_4_2e"] = {k: bonus[k] for k in ("features", "adopted", "observer")}
                obs = result["stage4_1b_plus_4_2e"]["observer"]
                result["stage4_1b_plus_4_2e"]["observer"] = {k: obs[k] for k in ("params", "family", "train")}
            compact[outer][str(v)] = result
    return compact


def save_choices(kind):
    selected = {h: json.loads((CACHE/f"{kind}_choices_{h}.json").read_text()) for h in IDS}
    dump(OUT/f"mode_{kind}_selected.json",compact_choices(kind, selected))


def run_b(workers):
    ts=perf_counter()
    pool_run(b_fold,IDS,workers)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    initialize()
    run_b(args.workers)

