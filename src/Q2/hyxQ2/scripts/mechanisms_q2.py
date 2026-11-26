"""Observed-support gas/oxygen relationships in detector and aligned source time."""
import numpy as np
from scipy.special import expit
from scipy.optimize import least_squares
from scipy.stats import norm
from delay_q2 import Transport, Plug


def gas_quantities(co2, co):
    carbon = co2+co
    pcr = np.divide(co2, carbon, where=carbon>.5, out=np.full_like(carbon, np.nan))
    return carbon, pcr, co2+.5*co


def _correlation(x,y):
    if len(x)<3 or min(np.std(x),np.std(y))<1e-12:
        return None
    return float(np.corrcoef(x,y)[0,1])


def _stage(v, origin, span):
    # Operational boundaries in segment-relative oxygen, independent of gas.
    return np.where(v-origin<450, 1, np.where(v-origin<.85*span, 2, 3))


def _smooth(x, y, use):
    """Regularized cubic regression spline, including a fitted sigmoid ignition term."""
    def sigmoid(p):
        return p[0]+p[1]*expit((x-p[2])/p[3])
    p=least_squares(lambda z:(sigmoid(z)-y)[use], [0,1,.16,.05],
                    bounds=([-np.inf,-np.inf,0,.008],[np.inf,np.inf,1,.4])).x
    knots=np.linspace(.1,.9,9)
    X=np.column_stack([np.ones(len(x)),x,x*x,*[np.maximum(x-k,0.)**3 for k in knots]])
    ridge=np.diag([1e-8]*3+[.002]*len(knots))
    beta=np.linalg.solve(X[use].T@X[use]+ridge,X[use].T@(y[use]-sigmoid(p)[use]))
    return sigmoid(p)+X@beta, dict(sigmoid=p.tolist(),smooth_coefficients=beta.tolist(),
                                   truncated_cubic_knots=knots.tolist())


def _hac(x,y,progress,valid,lag=12, basis="cubic"):
    """5 s overlapping increments on a 1 s grid. Recover original pair spacing
    when accumulating Bartlett autocovariances across excluded observations.
    """
    if valid.sum()<3*lag:
        return dict(n=int(valid.sum()),status="insufficient_support")
    columns = [np.ones(len(x)), progress, progress**2]
    if basis in ("cubic", "spline"):
        columns.append(progress**3)
    if basis == "spline":
        columns.extend(np.maximum(progress-k, 0.)**3 for k in (.25, .40, .55, .70))
    X = np.column_stack(columns)
    def residual(z):
        out=np.zeros(len(z))
        out[valid]=z[valid]-X[valid]@np.linalg.lstsq(X[valid],z[valid],rcond=None)[0]
        return out
    a,b=residual(x),residual(y)
    denom=np.dot(a,a)
    if denom<1e-12:
        return dict(n=int(valid.sum()),status="weak_excitation")
    beta=np.dot(a,b)/denom
    score=a*(b-beta*a)
    meat=np.dot(score,score)
    for k in range(1,lag+1):
        meat+=2*(1-k/(lag+1))*np.dot(score[k:],score[:-k])
    se=np.sqrt(max(meat,0))/denom
    # Shift within this stage; only pairs valid on both sides enter the null.
    a,b,valid=(v[np.flatnonzero(valid)[0]:np.flatnonzero(valid)[-1]+1] for v in (a,b,valid))
    null=[]
    for shift in range(lag+1,len(b)-lag,lag+1):
        ok=valid & np.roll(valid,shift)
        if ok.sum()>lag and np.dot(a[ok],a[ok])>1e-12:
            null.append(float(np.dot(a[ok],np.roll(b,shift)[ok])/np.dot(a[ok],a[ok])))
    return dict(status="estimated",n=int(valid.sum()),bandwidth_s=lag,overlap_s=5,
                slope=float(beta),se=float(se),p_hac=float(2*norm.sf(abs(beta)/max(se,1e-15))),
                block_shift_p=(1+int(np.sum(abs(np.array(null))>=abs(beta))))/(1+len(null)),
                null_slopes=null)


def analyze_segment(s,f,p):
    if isinstance(p,dict):
        p=Plug(**p)
    trans=Transport(f.o2)
    t=s.t_phys
    det=trans.forward(t,p)
    valid=s.observed(t)&s.observed(det)
    if valid.sum()<5:
        return dict(att=s.att,segment_id=s.segment_id,status="insufficient_history",n=int(valid.sum()))
    src=t[valid]
    det=det[valid]
    v=f.o2.volume(src)
    origin=f.o2.volume(t[0])
    span=f.o2.volume(t[-1])-origin
    progress=(v-origin)/span
    stage=_stage(v,origin,span)
    before={name:fn(src) for name,fn in (("q_co2",f.co2),("q_co",f.co),
                                         ("Q_co2",f.co2.volume),("Q_co",f.co.volume))}
    after={name:fn(det) for name,fn in (("q_co2",f.co2),("q_co",f.co),
                                        ("Q_co2",f.co2.volume),("Q_co",f.co.volume))}
    # d t_det / d s from F(t_det-tau0) = F(s)+V_eff.
    jac=(f.o2(src)+p.q0)/np.maximum(f.o2(det-p.tau0)+p.q0,1e-12) if p.V_eff else np.ones(len(src))
    carbon,pcr,oxygen=gas_quantities(after["q_co2"],after["q_co"])
    good=f.o2(src)>.5
    eta=np.divide(oxygen*jac,f.o2(src),where=good,out=np.full_like(src,np.nan))
    eta_fit,eta_coeff=_smooth(progress,eta,good)
    c_fit,c_coeff=_smooth(progress,carbon*jac,np.ones(len(src),bool))
    p_fit,p_coeff=(_smooth(progress,pcr,np.isfinite(pcr)) if np.isfinite(pcr).sum()>=12
                   else (np.full_like(pcr,np.nan),None))
    p_fit=np.clip(p_fit,0,1)
    stages={}
    pairs=np.diff(np.flatnonzero(valid))==1
    for i in (1,2,3):
        m=stage==i
        keep=pairs & m[1:] & m[:-1]
        # Omit any interval crossing an unobserved interior on either clock.
        for j in np.flatnonzero(s.gap_after):
            for axis in (src,det):
                keep &= ~((axis[:-1]<t[j+1])&(axis[1:]>t[j]))
        dv=np.diff(v)[keep].sum()
        ratios={}
        for k in ("Q_co2","Q_co"):
            ratios[k]=float(np.diff(after[k])[keep].sum()/dv) if dv>0 else None
        if dv>0:
            ratios["oxygen_equivalent"]=ratios["Q_co2"]+.5*ratios["Q_co"]
            ratios["carbon"]=ratios["Q_co2"]+ratios["Q_co"]
        stages[i]=dict(n=int(m.sum()),source_oxygen_volume=float(dv),
                       cumulative_volume_ratios=ratios,correlations={k:{
                       "unaligned":_correlation(v[m],before[k][m]),
                       "aligned":_correlation(v[m],after[k][m])} for k in before})
    # Independent central difference on mapped detector *primitives*.
    h=.025
    l,r=src-h,src+h
    dl,dr=trans.forward(l,p),trans.forward(r,p)
    calc=good&s.observed(l)&s.observed(r)&s.observed(dl)&s.observed(dr)
    def QC(d):
        return f.co2.volume(d)+f.co.volume(d)
    err=abs((QC(dr[calc])-QC(dl[calc]))/(f.o2.volume(r[calc])-f.o2.volume(l[calc]))-
            (carbon[calc]*jac[calc]/f.o2(src[calc])))
    u=np.arange(5.,t[-1]+1e-10)
    du0,du1=trans.forward(u-5,p),trans.forward(u,p)
    incv=f.o2.volume(u)-f.o2.volume(u-5)
    incgas=QC(du1)-QC(du0)
    complete=s.observed(du0)&s.observed(du1)&s.observed(u-5)&s.observed(u)
    for j in np.flatnonzero(s.gap_after):
        complete &= ~(((du0<t[j+1])&(du1>t[j])) | ((u-5<t[j+1])&(u>t[j])))
    vu=f.o2.volume(u)
    stage_II_sensitivity = {}
    for i in stages:
        mask = complete & (_stage(vu,origin,span)==i) & (_stage(vu-incv,origin,span)==i)
        progress_u = (vu-origin)/span
        stages[i]["hac"] = _hac(incv,incgas,progress_u,mask)
        if i == 2 and s.segment_id == 0:
            for basis in ("quadratic", "cubic", "spline"):
                hac = stages[i]["hac"] if basis == "cubic" else _hac(incv,incgas,progress_u,mask,basis=basis)
                stage_II_sensitivity[basis] = {k:v for k,v in hac.items() if k != "null_slopes"}
    return dict(att=s.att,segment_id=s.segment_id,group=s.heat_no[:2],status="estimated",
                stage_II_sensitivity=stage_II_sensitivity,
                row_id=s.row_id[valid],source_seconds=src,detector_seconds=det,V_src=v,
                unaligned=before,aligned=after,stages=stages,jacobian=jac,q_C_gas=carbon,
                PCR=pcr,q_O_gas=oxygen,eta_instantaneous=eta,eta_fit=eta_fit,eta_coeff=eta_coeff,
                decomposition=dict(carbon_source_fit=c_fit,PCR_fit=p_fit,co2_source_fit=c_fit*p_fit,
                                   co_source_fit=c_fit*(1-p_fit),carbon_model=c_coeff,PCR_model=p_coeff),
                correlations={k:{"unaligned":_correlation(v,before[k]),"aligned":_correlation(v,after[k])}
                              for k in before},calculus=dict(mask="q_O2(src)>0.5 and both mapped endpoints observed",
                              n=len(err),mean=float(err.mean()),p99=float(np.quantile(err,.99)),max=float(err.max())))


def analyze_heats(segments,fits,folds):
    return [analyze_segment(s,fits[s.att,s.segment_id],
            folds[s.att]["models"]["D1_plug"]["parameters"]) for s in segments]

