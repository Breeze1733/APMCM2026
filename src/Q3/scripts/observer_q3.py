import sys
sys.dont_write_bytecode = True

import common_q3 as common
from common_q3 import (CADENCES, FROZEN, GASES, IDS, MODES, PERIODS, PROJECT, ROOT,
                       SOFT, frozen_frame, observer_column, valid_updates)
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path
from time import perf_counter
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from features_q3 import calibration, ENERGY, NIR, CENTROID, COLOR
from models_q3 import scheduled

WIDE_RIDGE = (1.,3.,10.,30.,100.,300.,3000.)
WIDE_OXY = (.1,.5,2.,10.,50.,200.,500.,2000.,5000.)
TEMPS = (.125,.25,.5,1.,2.,4.,8.)
LAM = (0.,.2,.35,.5,.65,.8,1.)
WIDE_GATE = ((1.,0.), *product(TEMPS,LAM[1:]))


def save_npz(path, data):
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **data)
    temp.replace(path)


def clean(value):
    if isinstance(value, dict):
        return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value, (list,tuple,np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (float,np.floating)) and not np.isfinite(value):
        return "inf" if value==np.inf else None
    return value.item() if isinstance(value,np.generic) else value


def json_text(value):
    return json.dumps(clean(value), allow_nan=False)




class TargetView:
    def __init__(self, targets):
        self.targets = targets

    def target(self, i, seg, plug):
        assert seg==0
        return self.targets[i]["target"]








def ood_excess(bases, ids, v):
    bounds = calibration([bases[i] for i in ids])
    def rolling(i):
        x = bases[i][:,[ENERGY,NIR,CENTROID,COLOR]].copy()
        x[:,0] = x[:,0].clip(*bounds[:2])
        cum = np.vstack((np.zeros(4),x.cumsum(axis=0)))
        end = np.arange(1,len(x)+1)
        start = (end-12).clip(0)
        return (cum[end]-cum[start])/(end-start)[:,None]
    parts = [rolling(i) for i in ids]
    train = np.vstack(parts)
    weight = np.concatenate([np.full(len(p),1/(len(ids)*len(p))) for p in parts])
    mean = weight @ train
    std = np.sqrt(weight @ ((train-mean)**2)).clip(1e-8)
    z = (train-mean)/std
    cov = (z.T*weight)@z + 1e-4*np.eye(4)
    def distance(z):
        return np.sqrt(np.maximum(0.,(z*np.linalg.solve(cov,z.T).T).sum(axis=1)))
    ref = distance(z)
    ix = np.argsort(ref)
    c95 = ref[ix[np.searchsorted(np.cumsum(weight[ix]),.95)]]
    return np.maximum(0.,distance((rolling(v)-mean)/std)-c95), c95







# Observer selection

from numba import njit

EXP_T = (.25,.5,1.,2.5,6.,12.,24.,48.)
EXP_D = (15.,25.,35.,60.,100.,150.,240.,400.)
OU_D = (15.,25.,35.,60.,80.,100.,150.,240.,400.)
OU_Q = (.02,.08,.25,1.,4.)
EPS_GRID = ((0.,.5,1.,2.,4.,8.),(0.,1.,2.5,5.,10.,20.))
KAPPA = (0.,.25,.5,1.,2.)
FAMILIES = ("fixed_ou","shared_exp","period_exp","period_ou")
CONFIGS = [(p,float(phase),stop) for p,stop in [*((p,False) for p in CADENCES),(30.,True)]
           for phase in ([0.] if np.isinf(p) else np.arange(4)*p/4)]


def schedule(target,mode,p,phase,stop):
    n = len(target["gas"])
    enabled = None
    if stop:
        enabled = (np.logical_and.accumulate(target["volume"]<2900) if mode=="B+C"
                   else .5*np.arange(n)<600)
    return scheduled(n,p,phase,enabled)


def contexts(h, mode, label, z, targets):
    out = {}
    for i,t in targets.items():
        source = t["source_"+mode]
        masks = [[valid_updates(t["gas"],schedule(t,mode,p,ph,False),source)
                  for ph in np.arange(4)*p/4] for p in PERIODS]
        out[i] = dict(soft=z[f"{label}_{i}_{mode}"], gas=t["gas"], source=source,
                      masks=np.array(masks), rows=np.flatnonzero(t["measured_mask"]),
                      truth=t["measured_gas"], excess=z[f"excess_{i}"])
    return out


@njit
def grid_phase_losses(soft,gas,source,masks,rows,truth,excess,params):
    """params[period,candidate,gas] stores first,second,epsilon,OU flag,kappa."""
    out = np.zeros((len(PERIODS),params.shape[1],2))
    for p in range(len(PERIODS)):
        for c in range(params.shape[1]):
            for g in range(2):
                first,second,eps,ou,kappa = params[p,c,g]
                for phase in range(4):
                    pred = observer_column(soft[:,g],gas[:,g],masks[p,phase],source,
                                           first,second,eps,ou!=0,excess,kappa)
                    total = 0.
                    for i in rows:
                        total += abs(pred[i]-truth[i,g])
                    out[p,c,g] += total/(len(rows)*4)
    return out


def evaluate(inner, params):
    return np.array([grid_phase_losses(x["soft"],x["gas"],x["source"],x["masks"],x["rows"],
                                      x["truth"],x["excess"],params) for x in inner])


def family_bank(inner,pairs,ou=False):
    params = np.zeros((5,len(pairs),2,5))
    params[:,:,:,0] = np.array(pairs)[None,:,None,0]
    params[:,:,:,1] = np.array(pairs)[None,:,None,1]
    params[:,:,:,3] = ou
    return evaluate(inner,params)


def exp_grid_for(pair):
    T,D = list(EXP_T),list(EXP_D)
    if pair[0]==T[0]:
        T.insert(0,.125)
    if pair[0]==T[-1]:
        T.append(96.)
    if pair[1]==D[0]:
        D.insert(0,7.5)
    if pair[1]==D[-1]:
        D.append(800.)
    return T,D


def record_edge(rows,h,stage,mode,g,family,period,step,name,value,grid):
    rows.append(dict(heat=h,stage=stage,mode=mode,gas=GASES[g],family=family,period=period,
                     step=step,parameter=name,value=value,lower=grid[0],upper=grid[-1],
                     hit=value==grid[0] or value==grid[-1]))


def tune_families(h,mode,stage,inner,audit):
    exp_pairs = list(product(EXP_T,EXP_D))
    exp_losses = family_bank(inner,exp_pairs)
    # Extend an edge only for the family, gas and cadence that selected it.
    grids = {}
    for g in range(2):
        macro = exp_losses[:,:,:,g].mean(axis=0)
        for key in [-1,*range(5)]:
            scores = macro.mean(axis=0) if key==-1 else macro[key]
            initial = exp_pairs[scores.argmin()]
            label,p = ("shared_exp","all") if key==-1 else ("period_exp",PERIODS[key])
            for name,val,grid in zip(("T","D"),initial,(EXP_T,EXP_D)):
                record_edge(audit,h,stage,mode,g,label,p,"initial",name,val,grid)
            grids[g,key] = exp_grid_for(initial)
    added = sorted(set(pair for axes in grids.values() for pair in product(*axes))-set(exp_pairs))
    if added:
        exp_losses = np.concatenate((exp_losses,family_bank(inner,added)),axis=2)
        exp_pairs.extend(added)
    ou_pairs = list(product(OU_D,OU_Q))
    ou_losses = family_bank(inner,ou_pairs,True)
    choices = []
    for g in range(2):
        families, scores = {},{}
        for family in FAMILIES:
            ou = family in ("fixed_ou","period_ou")
            pairs,loss = (ou_pairs,ou_losses) if ou else (exp_pairs,exp_losses)
            params,columns = [],[]
            for pi,p in enumerate(PERIODS):
                if family=="fixed_ou":
                    ix = pairs.index((80.,.25))
                elif family=="period_ou":
                    ix = loss[:,pi,:,g].mean(axis=0).argmin()
                    for name,val,axis in zip(("D","q"),pairs[ix],(OU_D,OU_Q)):
                        record_edge(audit,h,stage,mode,g,family,p,"final",name,val,axis)
                else:
                    shared = family=="shared_exp"
                    axes = grids[g,-1 if shared else pi]
                    indices = [pairs.index(pair) for pair in product(*axes)]
                    macro = loss[:,:,:,g].mean(axis=(0,1)) if shared else loss[:,pi,:,g].mean(axis=0)
                    ix = indices[np.argmin(macro[indices])]
                    if not shared or pi==0:
                        for name,val,axis in zip(("T","D"),pairs[ix],axes):
                            record_edge(audit,h,stage,mode,g,family,"all" if shared else p,"final",name,val,axis)
                params.append([*pairs[ix],0.,float(ou),0.])
                columns.append(loss[:,pi,ix,g])
            families[family] = params
            scores[family] = np.mean(columns,axis=0)
        def promotion(a,b):
            relative = 1-scores[b].mean()/scores[a].mean()
            wins = int((scores[b]<scores[a]).sum())
            return dict(incumbent=a,challenger=b,reduction=relative,wins=wins,
                        promoted=bool(relative>.01 and wins>=5))
        winner = FAMILIES[0]
        ladder = []
        for f in FAMILIES[1:]:
            trial = promotion(winner,f)
            ladder.append(trial)
            if trial["promoted"]:
                winner=f
        exp_parent = "period_exp" if promotion("shared_exp","period_exp")["promoted"] else "shared_exp"
        choices.append(dict(winner=winner,exp_parent=exp_parent,params=families,
                            family_inner_heat_mae=scores,promotions=ladder))
    return choices


def parameters(choices,role):
    return np.stack([c["params"][c[role]] for c in choices],axis=1)


def tune_column(inner,base,slot,grids):
    candidates = np.repeat(base[:,None],len(grids[0]),axis=1)
    for g,grid in enumerate(grids):
        candidates[:,:,g,slot] = grid
    loss = evaluate(inner,candidates).mean(axis=(0,1))
    best = np.argmin(loss,axis=0)
    tuned = base.copy()
    for g,j in enumerate(best):
        tuned[:,g,slot] = grids[g][j]
    return tuned,loss.T


def replay(h,mode,t,ctx,params):
    predictions = []
    for p,phase,stop in CONFIGS:
        mask = schedule(t,mode,p,phase,stop)
        valid = valid_updates(ctx["gas"],mask,ctx["source"])
        if np.isinf(p):
            pred = ctx["soft"]
        else:
            columns = []
            for g,(first,second,eps,ou,kappa) in enumerate(params[PERIODS.index(p)]):
                columns.append(observer_column(ctx["soft"][:,g],ctx["gas"][:,g],valid,
                               ctx["source"],first,second,eps,ou!=0,ctx["excess"],kappa))
            pred = np.column_stack(columns)
        assert np.isfinite(pred).all()
        first_update = np.flatnonzero(valid)
        end = first_update[0] if len(first_update) else len(pred)
        np.testing.assert_array_equal(pred[:end],ctx["soft"][:end])
        predictions.append(pred)
    return np.array(predictions)






PHASE_KEYS = ["stage","mode","gas","heat","period","shutoff"]
PAIR_KEYS = ["mode","gas","heat","period","shutoff"]
STAGES = ("3_3",)
















