import sys
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from sklearn.feature_selection import mutual_info_regression
from data_bridge_q3 import ROOT, IDS, supported
from features_q3 import O2_CENTERS


def corr(x,y):
    return np.corrcoef(x,y)[0,1] if len(x)>2 and np.std(x)>1e-10 and np.std(y)>1e-10 else np.nan


def events(t,x,valid,prom):
    picked=[]
    ii=np.flatnonzero(valid)
    for chunk in np.split(ii,np.flatnonzero((np.diff(ii)>1)|(np.diff(t[ii])>2.5))+1):
        if len(chunk)<3:
            continue
        for sign in (-1,1):
            candidates=find_peaks(sign*x[chunk],prominence=prom)[0]
            picked.extend((chunk[k],sign) for k in candidates)
    return picked


def match_events(t,q,x,y,m,promx,promy):
    a,b=events(t,x,m,promx),events(t,y,m,promy)
    pairs=sorted((abs(t[i]-t[j]),i,j) for i,si in a for j,sj in b if si==sj and abs(t[i]-t[j])<=12.)
    seen_x,seen_y=set(),set()
    leads,lags=[],[]
    for _,i,j in pairs:
        if i in seen_x or j in seen_y:
            continue
        seen_x.add(i);seen_y.add(j)
        leads.append(t[j]-q[i]);lags.append(t[j]-t[i])
    return dict(matched=len(leads),unmatched_spectral=len(a)-len(leads),unmatched_gas=len(b)-len(leads),
                median_source_lead_s=np.median(leads) if leads else np.nan,
                median_alignment_error_s=np.median(lags) if lags else np.nan)


def run(alignment,plugs):
    sys.path.insert(0,str(ROOT/"src/Q1/scripts"))
    try:
        from reconstruct import evaluate_routeB
    finally:
        sys.path.pop(0)
    profiles={}
    wl=np.arange(346.,1023.,2.)
    for h in IDS:
        path,=(ROOT/".cache/q1-hyx/models").glob(f"att{h:02d}_*_routeB.npz")
        t=alignment.segments[h,0]["curve"].t_s.to_numpy()
        with np.load(path) as z:
            a=evaluate_routeB(z,t,wl,0)
        a=np.maximum(a-np.median(a[:,wl<=395],axis=1)[:,None],0)
        profiles[h]=(t,np.column_stack((np.log1p(a.sum(axis=1)*2),
            np.log((1+a[:,(wl>=780)&(wl<920)].sum(axis=1))/(1+a[:,(wl>=600)&(wl<700)].sum(axis=1))))))
    rows,turn,traces=[],[],{}
    for h in IDS:
        data={}
        for i in IDS:
            s=alignment.segments[i,0]
            t=s["t"];grid,summaries=profiles[i]
            p=alignment.Plug(**plugs[h])
            queries=[t,t-float(p.tau(4.74)),alignment.inverse(i,0,plugs[h])]
            ok=np.logical_and.reduce([supported(t,q) for q in queries])
            xx=np.column_stack([np.interp(q,grid,col,left=np.nan,right=np.nan)
                                for q in queries for col in summaries.T])
            phi=np.column_stack((np.ones(len(t)),np.exp(-.5*((s["volume"][:,None]-O2_CENTERS)/360.)**2)))
            data[i]=t,queries,ok,xx,s["gas"],phi
        tx=[];ty=[]
        for i in IDS:
            if i==h:continue
            _,_,m,x,y,phi=data[i]
            tx.append(phi[m]/np.sqrt(m.sum()))
            ty.append(np.column_stack((x[m],y[m]))/np.sqrt(m.sum()))
        design=np.vstack(tx)
        coef=np.linalg.solve(design.T@design+.0001*np.eye(design.shape[1]),design.T@np.vstack(ty))
        t,q,m,x,y,phi=data[h]
        residual=np.column_stack((x,y))-phi@coef
        s=alignment.segments[h,0]
        traces[h]=np.column_stack((t,x,s["fit"].co2(t),s["fit"].co(t)))
        past=t-20
        # A 20 s increment must have supported history across the whole interval.
        inc=m & supported(t,past)
        for j in np.flatnonzero(np.diff(t)>2.5):
            inc&=~((t>t[j])&(past<t[j+1]))
        # Alignment may traverse a source-side gap even with dense detector rows.
        idx=np.searchsorted(t,past).clip(0,len(t)-1)
        invalid=np.r_[0,np.cumsum(~m)]
        inc&=(invalid[np.arange(len(t))+1]==invalid[np.maximum(0,idx-1)])
        for z,method in enumerate(["unaligned","constant","integral"]):
            for f,name in enumerate(["log_energy","log_NIR_red"]):
                a=x[:,2*z+f]
                dx=a-np.interp(past,t[m],a[m])
                for g,gas in enumerate(["CO2","CO"]):
                    b=y[:,g];dy=b-np.interp(past,t,b)
                    key=dict(heat=h,gas=gas,summary=name,alignment=method)
                    rows.append(dict(**key,n=int(m.sum()),n_increments=int(inc.sum()),
                        levels_r=corr(a[m],b[m]),detrended_r=corr(residual[m,2*z+f],residual[m,6+g]),
                        increment20_r=corr(dx[inc],dy[inc]),mi_nats=mutual_info_regression(
                            a[m,None],b[m],n_neighbors=5,random_state=42)[0]))
                    turn.append(dict(**key,**match_events(t,q[z],a,b,m,[.22,.10][f],[1.,3.][g])))
    return pd.DataFrame(rows),pd.DataFrame(turn),traces
