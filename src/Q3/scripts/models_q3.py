from dataclasses import dataclass

import numpy as np

from numba import njit

from features_q3 import COMPACT_V2

RESIDUAL = (300., 1000., 3000., 10000., 30000., float("inf"))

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

def scheduled(n,period,phase,enabled=None):
    t = .5*np.arange(n)
    if np.isinf(period):
        return np.zeros(n,bool)
    ticks = np.ceil((phase+period*np.arange(int(t[-1]/period)+2))/.5).astype(int)
    mask = np.zeros(n,bool)
    mask[ticks[ticks<n]] = True
    return mask if enabled is None else mask & enabled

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
