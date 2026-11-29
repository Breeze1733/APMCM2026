"""Reproduce question 2 signals with Python 3, numpy, pandas and scipy.

Default: read and verify all supplied XLSB files. --from-raw reuses the extracted table.
The float time grid for derived curves is nominal. Treat each segment separately.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
from oxygen_input import extract
from counter_repair import repair_counter_reversals

BASE = Path(__file__).resolve().parents[1]
DATA = BASE.parents[2] / "Data"
OUT = BASE/'results/signals'
WINDOWS = (2.,4.,8.,16.)
# Recording regime changes independently apparent in all three raw traces.
BREAKS = {5:376., 7:717.5}
GASES = ('co2','co')


def repaired(y, oxygen=False):
    """Only short excursions with a return on both sides are labelled as spikes."""
    y = np.asarray(y,dtype=float)
    bad = ~np.isfinite(y) | (y < 0)
    steps = np.diff(y)
    updates = steps[np.isfinite(steps) & (np.abs(steps)>1e-7)]
    if oxygen:
        threshold = 3*np.median(np.abs(updates)) if len(updates) else .01
    else:
        sigma = 1.4826*np.median(np.abs(updates-np.median(updates))) if len(updates) else .01
        threshold = max(.10,6*sigma)
    for width in (1,2):
        left, right = y[:-(width+1)], y[width+1:]
        points = np.array([y[j:len(y)-width-1+j] for j in range(1,width+1)])
        outside = np.maximum(np.min(points-np.maximum(left,right),axis=0),
                             np.min(np.minimum(left,right)-points,axis=0))
        for first in np.where(outside>threshold)[0]+1:
            bad[first:first+width] = True
    if bad[0] or bad[-1] or np.sum(~bad)<2:
        raise ValueError('Cannot infer a segment endpoint from two-sided evidence')
    x = np.arange(len(y))
    fixed = np.interp(x,x[~bad],y[~bad])
    if oxygen and np.min(np.diff(fixed)) < -1e-9:
        fixed,bad = repair_counter_reversals(y,bad)
    return fixed,bad,threshold


def flux(t, counter, h):
    """Reflect nonnegative volume-increment impulses, spread with a unit-area tent.

    Knot grid is 0.25 s. Raw intervals may be 0.5 or 1 s in the phase diagnostic.
    q is piecewise linear on these knots; integrating it yields a C1 cumulative curve.
    """
    delta = .25
    grid = np.arange(round((t[-1]-t[0])/delta)+1)*delta
    radius = min(round(h/delta),len(grid)-1)
    step = np.diff(counter)
    idx = np.rint(((t[1:]+t[:-1])/2-t[0])/delta).astype(int)
    impulse = np.zeros(len(grid))
    np.add.at(impulse,idx,step)
    padded = np.pad(impulse,(radius,radius),mode='reflect')
    kernel = (1-np.abs(np.arange(-radius,radius+1))/radius)/(radius*delta)
    q = np.convolve(padded,kernel,mode='valid')
    vol = counter[0]+cumulative_trapezoid(q,dx=delta,initial=0.)
    if abs(vol[-1]-counter[-1])>1e-7 or q.min() < -1e-8:
        raise RuntimeError('Volume balance or positivity violation')
    return t[0]+grid,vol,q


def segment_key(frame):
    a=int(frame.attachment.iloc[0])
    return np.where(frame.t.to_numpy()>=BREAKS.get(a,np.inf),2,1)


def assess_window(segments):
    rows=[]
    for (a,seg),part in segments:
        t, raw=part.t.to_numpy(),part.oxygen_raw.to_numpy()
        clean,_,_=repaired(raw,True)
        for h in WINDOWS:
            tt,vol,q=flux(t,clean,h)
            comparisons=[]
            for phase in (0,1):
                keep=np.unique(np.r_[0,np.arange(phase,len(t),2),len(t)-1])
                _,_,approx=flux(t[keep],clean[keep],h)
                comparisons.append(np.sqrt(np.mean((approx-q)**2)))
            positive=np.diff(clean)
            rows.append(dict(attachment=a,segment=seg,h=h,mae_counter=np.mean(abs(vol[::2]-raw)),
                             median_positive_update=np.median(positive[positive>0]),
                             phase_rrmse=max(comparisons)/(np.mean(q)+1e-12),
                             median_q=np.median(q),p95_q=np.quantile(q,.95),
                             rmse_vs_raw_diff=np.mean((np.diff(clean)/.5-(q[1::2]))**2)**.5))
    metrics=pd.DataFrame(rows)
    main=metrics[metrics.segment==1]
    chosen=None
    for h in WINDOWS:
        sub=main[main.h==h]
        if ((sub.phase_rrmse<=.10)&(sub.mae_counter<sub.median_positive_update)).all():
            chosen=h
            break
    if chosen is None:
        raise RuntimeError('Inspect failing width selection metrics')
    return chosen,metrics


def solve(raw,h):
    series=[]; curves=[]; checks=[]; changes=[]
    for a,g in raw.groupby('attachment',sort=True):
        part_list=[]; offset=dict.fromkeys(GASES,0.)
        bridges=dict.fromkeys(GASES,0.)
        for seg,part in g.groupby(segment_key(g),sort=True):
            f=part.copy()
            f['segment']=int(seg)
            t=f.t.to_numpy()
            co,bad,threshold=repaired(f.oxygen_raw,True)
            tt,vol,q=flux(t,co,h)
            f['oxygen']=vol[::2]; f['q']=q[::2]
            knots=pd.DataFrame(dict(heat=f.heat.iloc[0],attachment=a,segment=seg,t=tt,oxygen=vol,q=q))
            f['flag_oxygen']=bad
            changes.append(dict(attachment=a,segment=seg,channel='oxygen',threshold=threshold,
                                flagged=int(bad.sum())))
            for name in GASES:
                y,bad,threshold=repaired(f[name+'_raw'])
                changes.append(dict(attachment=a,segment=seg,channel=name,threshold=threshold,
                                    flagged=int(bad.sum())))
                e=offset[name]+cumulative_trapezoid(y,t,initial=0.)
                f[name]=y; f['flag_'+name]=bad; f['e_'+name]=e
                if part_list:
                    previous=part_list[-1].iloc[-1]
                    bridges[name]+=.5*(t[0]-previous.t)*(previous[name]+y[0])
                f['e_'+name+'_nominal_bridge']=e+bridges[name]
                knots[name]=np.interp(tt,t,y)
                knots['e_'+name]=offset[name]+cumulative_trapezoid(knots[name],tt,initial=0.)
                offset[name]=e[-1]
            part_list.append(f); curves.append(knots)
            checks.append(dict(attachment=a,segment=seg,n=len(t),start_t=t[0],end_t=t[-1],
                          o_start=co[0],o_end=co[-1],counter_gain=co[-1]-co[0],
                          q_integral=np.trapezoid(q,tt),balance_error=np.trapezoid(q,tt)-(co[-1]-co[0]),
                          raw_o_hold_fraction=np.mean(np.diff(co)==0),raw_q_max=np.max(np.diff(co))/.5,
                          q_min=q.min(),q_max=q.max(),q_mean=(vol[-1]-vol[0])/(tt[-1]-tt[0]),
                          co2_total=f.e_co2.iloc[-1]-f.e_co2.iloc[0],co_total=f.e_co.iloc[-1]-f.e_co.iloc[0],
                          co2_bridge=bridges['co2'],co_bridge=bridges['co']))
        series.extend(part_list)
    return pd.concat(series),pd.concat(curves),pd.DataFrame(checks),pd.DataFrame(changes)


def validate(segments):
    rng=np.random.default_rng(20261126)
    gaps=[]; injections=[]
    for (a,seg),part in segments:
        if seg!=1:
            continue
        t=part.t.to_numpy()
        for channel in ('oxygen',*GASES):
            y=part[channel+'_raw'].to_numpy()
            base,bad,_=repaired(y,channel=='oxygen')
            for width in (1,4,10):
                start=np.arange(20,len(y)-28,36)
                start+=rng.integers(0,10,size=len(start))
                hide=(start[:,None]+np.arange(width)).ravel()
                keep=~np.isin(np.arange(len(y)),hide)
                for method,pred in [('linear',np.interp(t[hide],t[keep],y[keep])),
                             ('pchip',PchipInterpolator(t[keep],y[keep])(t[hide]))]:
                    err=pred-y[hide]
                    gaps.append(dict(attachment=a,channel=channel,width=width,method=method,
                                     n=len(err),mae=np.mean(abs(err)),rmse=np.mean(err**2)**.5))
            for amplitude in ((12.,30.) if channel=='oxygen' else (.25,1.,3.)):
                for width in (1,2):
                    anchors=np.arange(24,len(y)-30,43)
                    anchors+=rng.integers(-5,6,size=len(anchors))
                    truth=(anchors[:,None]+np.arange(width)).ravel()
                    mutated=y.copy()
                    for j,first in enumerate(anchors):
                        mutated[first:first+width]+=amplitude*(1 if j%2==0 else -1)
                    try:
                        fixed,detected,_=repaired(mutated,channel=='oxygen')
                        resolved=True
                    except ValueError:
                        # Sensitivity experiment can leave small monotonicity violations.
                        # Do not report a detection result from an unrelated fallback.
                        resolved=False
                    if resolved:
                        injections.append(dict(attachment=a,channel=channel,amplitude=amplitude,width=width,
                                          n=len(truth),resolved=True,recovered=int(detected[truth].sum()),
                                          extras=np.sum(detected&~np.isin(np.arange(len(y)),truth)&~bad),
                                          repair_mae=np.mean(np.abs(fixed[truth]-base[truth]))))
                    else:
                        injections.append(dict(attachment=a,channel=channel,amplitude=amplitude,width=width,
                                               n=len(truth),resolved=False))
    return pd.DataFrame(gaps),pd.DataFrame(injections)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DATA)
    parser.add_argument('--from-raw',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(OUT/'raw.csv') if args.from_raw else extract(args.data,OUT)
    segments=[((a,seg),part) for a,g in raw.groupby('attachment')
              for seg,part in g.groupby(segment_key(g))]
    width,metrics=assess_window(segments)
    metrics['selected']=metrics.h==width
    metrics.to_csv(OUT/'windows.csv',index=False)
    series,knots,checks,flags=solve(raw,width)
    for name,df in [('series',series),('knots',knots),('balance',checks),('flags',flags)]:
        df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g')
    gaps,injections=validate(segments)
    gaps.to_csv(OUT/'holdouts.csv',index=False)
    injections.to_csv(OUT/'injections.csv',index=False)
    print('selected h (s)',width,'frames',len(series),'segments',len(checks),'flags',flags.flagged.sum())
    print(checks.to_string(index=False))


if __name__=='__main__':
    main()
