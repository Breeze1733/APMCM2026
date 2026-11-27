import sys
sys.dont_write_bytecode = True

from dataclasses import dataclass
import numpy as np
from numba import njit
from sklearn.ensemble import HistGradientBoostingRegressor

from features_q3 import (COMPACT_V2, SIGNATURE, CausalOxygenFeatureExtractor, NativeSpectrum,
                         CausalSpectralFeatureExtractor, calibration, trajectory)

A_BASE = "Q3-A-Base-Ridge"
A_MAIN = "Q3-A-Main-HGB"
A_BLEND = "Q3-A-Fallback-RidgeHGBBlend"
B_O2 = "Q3-B-Diag-O2Only"
B_BASE = "Q3-B-Base-AdditiveRidge"
B_MAIN = "Q3-B-Main-TwoStageOOF"
MOE = "Hierarchical"
RIDGES = (30., 300., 3000.)
OXYGEN_RIDGES = (.5, 2., 10., 50., 200.)
RESIDUAL = (300., 1000., 3000., 10000., 30000., float("inf"))
BLENDS = (1., .85, .75, .65, .50)
GATES = tuple((t,w) for t in (.5,1.,2.) for w in (0.,.20,.35,.50))
OBSERVERS = tuple((t,d) for t in (.5,1.,2.5,6.,12.) for d in (35.,60.,100.,150.,240.))
OBSERVER_PERIODS = (.5,30.,60.,120.)
SOFT_MODE = {"A+C": A_MAIN, "MoE+C": MOE, "B+C": B_MAIN}
PERIODS = (.5, 15., 30., 60., 120.)


@dataclass
class Linear:
    coef: np.ndarray
    offset: np.ndarray

    def predict(self,x):
        return x @ self.coef + self.offset


def ridge(x,y,w,alpha):
    if np.isinf(alpha):
        return Linear(np.zeros((x.shape[1],2)),np.zeros(2))
    mean = np.average(x,axis=0,weights=w)
    ym = np.average(y,axis=0,weights=w)
    scale = np.sqrt(np.average((x-mean)**2,axis=0,weights=w)).clip(1e-7)
    z = (x-mean)/scale
    zw = z.T*w
    gram = zw@z
    gram.flat[::len(gram)+1] += alpha
    coef = np.linalg.solve(gram,zw@(y-ym))/scale[:,None]
    return Linear(coef,ym-mean@coef)


@njit
def evaluate_trees(x, nodes, roots, baseline):
    out = np.empty((len(x),2))
    for i in range(len(x)):
        out[i] = baseline
        for gas in range(2):
            for root in roots[gas]:
                n = root
                while nodes[n,0] >= 0:
                    f = int(nodes[n,0])
                    n = int(nodes[n,2] if x[i,f] <= nodes[n,1] else nodes[n,3])
                out[i,gas] += nodes[n,1]
    return out


@dataclass
class Trees:
    nodes: np.ndarray
    roots: np.ndarray
    baseline: np.ndarray

    def predict(self,x):
        return np.maximum(0.,evaluate_trees(np.ascontiguousarray(x),self.nodes,self.roots,self.baseline))


def hgb(x,y,w):
    tables, roots, baseline = [], [], []
    offset = 0
    for col in y.T:
        estimator = HistGradientBoostingRegressor(max_iter=50, max_depth=4, max_leaf_nodes=15,
            min_samples_leaf=40,l2_regularization=10.,learning_rate=.09,max_bins=63,
            early_stopping=False, random_state=42).fit(x,col,sample_weight=w)
        gas_roots = []
        baseline.append(estimator._baseline_prediction.item())
        for tree, in estimator._predictors:
            n = tree.nodes
            gas_roots.append(offset)
            tables.append(np.column_stack((np.where(n["is_leaf"],-1,n["feature_idx"].astype(int)),
                np.where(n["is_leaf"],n["value"],n["num_threshold"]),offset+n["left"],offset+n["right"])))
            offset += len(n)
        roots.append(gas_roots)
        packed = np.vstack(tables)
        # Independent parity check against sklearn's native numerical split semantics.
        check = x[::max(1,len(x)//20)]
        probe = evaluate_trees(check, packed, np.array([gas_roots,gas_roots]),np.repeat(baseline[-1],2))
        np.testing.assert_allclose(probe[:,0],estimator.predict(check),rtol=1e-12,atol=1e-12)
    return Trees(np.vstack(tables),np.array(roots),np.array(baseline))


def stack(parts):
    weights = np.concatenate([np.full(len(a),1/len(a)) for a in parts])
    return np.vstack(parts),weights*(len(weights)/len(parts))


@dataclass
class Expert:
    heat: int
    bounds: np.ndarray
    tree: Trees
    linear: Linear
    signature: np.ndarray


def signature(b):
    return np.cumsum(b[:,SIGNATURE],axis=0)/np.arange(1,len(b)+1)[:,None]


def distances(test, experts, scale):
    idx = np.arange(len(test))
    return np.column_stack([np.mean(((test-e.signature[idx.clip(max=len(e.signature)-1)])/scale)**2,axis=1)
                            for e in experts])


def ensemble(pred,dist,temp):
    logits = -(dist-dist.min(axis=1,keepdims=True))[:,None,:]/np.asarray(temp).reshape(1,-1,1)
    w = np.exp(logits)
    w /= w.sum(axis=2,keepdims=True)
    values = pred.transpose(0,2,1)
    avg = (w*values).sum(axis=2)
    spread = np.sqrt((w*(values-avg[:,:,None])**2).sum(axis=2))
    return avg,w,spread


def scheduled(n,period,phase,enabled=None):
    t = .5*np.arange(n)
    if np.isinf(period):
        return np.zeros(n,bool)
    ticks = np.ceil((phase+period*np.arange(int(t[-1]/period)+2))/.5).astype(int)
    mask = np.zeros(n,bool)
    mask[ticks[ticks<n]] = True
    return mask if enabled is None else mask & enabled


def schedules(n,p,enabled=None):
    seen=set()
    for phase in ([0.] if np.isinf(p) else np.arange(4)*p/4):
        mask=scheduled(n,p,phase,enabled)
        key=mask.tobytes()
        if key not in seen:
            seen.add(key)
            yield phase,mask


@njit
def source_at(k,volume,F,start,tau0,veff,q0,with_oxygen):
    if not with_oxygen:
        return k-2*(tau0+veff/(4.74+q0))
    end = k-2*tau0
    if end<start:
        return -1.
    i=int(np.floor(end))
    shifted=F[i]+(end-i)*(F[min(i+1,k)]-F[i])
    goal=shifted-veff
    if goal<F[start]:
        return -1.
    # Right-continuous plateau convention; bound every search by current receipt.
    a=start+np.searchsorted(F[start:k+1],goal,side="right")-1
    if a<start:
        return -1.
    if F[a]==goal:
        return min(float(a),end)
    if a>=k or F[a+1]<=F[a]:
        return -1.
    return a+(goal-F[a])/(F[a+1]-F[a])


@njit
def obs_update(k,soft,gas,read,j,bias,last,params):
    valid = read and 0 <= j <= k and np.isfinite(gas[0]) and np.isfinite(gas[1])
    for g in range(2):
        T,D = params[g]
        bias[g] *= np.exp(-.5/D)
        if not valid:
            continue
        i=int(j)
        old=soft[i,g]+(j-i)*(soft[min(i+1,k),g]-soft[i,g])
        gain=-np.expm1(-(.5*(k-last) if last>=0 else .5*(k+1))/T)
        bias[g] += gain*(gas[g]-old-bias[g])
    return k if valid else last


@njit
def lookbacks(volume,tau0,veff,q0,with_oxygen):
    n=len(volume)
    F=volume+q0*.5*np.arange(n)
    out=np.empty(n)
    start=0
    for k in range(n):
        if with_oxygen and k and volume[k]<volume[k-1]:
            start=k
        out[k]=source_at(k,volume,F,start,tau0,veff,q0,with_oxygen)
    return out


@njit
def observe_per_gas(soft, measured, reads, source,params):
    out=np.empty_like(soft)
    age=np.empty(len(soft))
    last=-1
    bias=np.zeros(2)
    for k in range(len(soft)):
        last=obs_update(k,soft,measured[k],reads[k],source[k],bias,last,params)
        age[k]=.5*(k-last) if last>=0 else np.inf
        for g in range(2):
            out[k,g]=max(0.,soft[k,g]+bias[g])
    return out,age


def masked_gas(gas,mask):
    result=np.full_like(gas,np.nan)
    result[mask]=gas[mask]
    return result


def persistence(delivered,reads,initial):
    idx=np.maximum.accumulate(np.where(reads,np.arange(len(reads)),-1))
    return np.where((idx>=0)[:,None],delivered[idx.clip(0)],initial)


@dataclass
class Bundle:
    bounds: np.ndarray
    trees: Trees
    linear: Linear
    oxygen: Linear
    residual: Linear
    additive: Linear
    blend: float
    experts: list
    scale: np.ndarray
    temperature: np.ndarray
    shrinkage: np.ndarray
    plug: dict
    observer: dict


class OnlinePredictor:
    """One receipt at a time. The caller supplies only a purchased gas observation."""
    def __init__(self,bundle,mode,wl,group,period=30.,phase=0.,shutoff=False):
        self.b,self.mode=bundle,mode
        self.fx=CausalSpectralFeatureExtractor(wl,group,bundle.bounds)
        self.ox=CausalOxygenFeatureExtractor()
        self.ex=[CausalSpectralFeatureExtractor(wl,group,e.bounds) for e in bundle.experts] if mode in (MOE,"MoE+C") else []
        self.sig=np.zeros(3)
        self.k=0
        self.period,self.next,self.shutoff=period,phase,shutoff
        self.stopped=False
        self.history=np.empty((2048,2))
        self.vol=np.empty(2048)
        self.F=np.empty(2048)
        self.bias=np.zeros(2)
        self.last,self.start=-1,0

    def wants_read(self,volume=None):
        if not self.mode.endswith("+C") or not np.isfinite(self.period):
            return False
        if self.stopped or (self.shutoff and (volume>=2900 if self.mode=="B+C" else .5*self.k>=600)):
            return False
        return .5*self.k>=self.next

    def step(self,frame,volume=None,observation=None):
        k,b,mode=self.k,self.b,self.mode
        base=self.fx.native.measure(frame[None,:])[0]
        x=self.fx.from_base(base)[None,:]
        read=self.wants_read(volume)
        if self.shutoff and mode.endswith("+C"):
            self.stopped |= volume>=2900 if mode=="B+C" else .5*k>=600
        weights=np.empty(0)
        if mode in (A_MAIN,A_BLEND,MOE,"A+C","MoE+C"):
            y=b.trees.predict(x)[0]
        if mode==A_BASE or mode==A_BLEND:
            yr=np.maximum(b.linear.predict(x)[0],0)
            y=yr if mode==A_BASE else b.blend*y+(1-b.blend)*yr
        if mode in (B_O2,B_MAIN,B_BASE,"B+C"):
            o=self.ox.step(volume)[None,:]
            y=b.oxygen.predict(o)[0]
            if mode in (B_MAIN,"B+C"):
                y+=b.residual.predict(x[:,COMPACT_V2])[0]
            if mode==B_BASE:
                y=b.additive.predict(np.column_stack((o,x)))[0]
        if self.ex:
            self.sig+=base[SIGNATURE]
            preds=np.array([e.tree.predict(f.from_base(base)[None,:])[0] for f,e in zip(self.ex,b.experts)])
            d=np.array([np.mean(((self.sig/(k+1)-e.signature[min(k,len(e.signature)-1)])/b.scale)**2)
                        for e in b.experts])
            avg,w,_=ensemble(preds[None,:,:],d[None,:],b.temperature)
            weights=w[0]
            y=(1-b.shrinkage)*y+b.shrinkage*avg[0]
        y=np.maximum(y,0.)
        if mode.endswith("+C"):
            if k==len(self.vol):
                self.vol=np.resize(self.vol,2*k)
                self.F=np.resize(self.F,2*k)
                self.history=np.resize(self.history,(2*k,2))
            self.history[k]=y
            self.vol[k]=volume if mode=="B+C" else 0.
            if k and self.vol[k]<self.vol[k-1]:
                self.start=k
            p=b.plug
            self.F[k]=self.vol[k]+p["q0"]*.5*k
            j=source_at(k,self.vol,self.F,self.start,p["tau0"],p["V_eff"],p["q0"],mode=="B+C")
            if read:
                self.next+=self.period
            gas=np.asarray(observation) if read and observation is not None else np.full(2,np.nan)
            self.last=obs_update(k,self.history,gas,read,j,self.bias,self.last,b.observer[mode])
            y=np.maximum(0.,y+self.bias)
        self.k+=1
        return y, np.isfinite(y).all(), read, weights
