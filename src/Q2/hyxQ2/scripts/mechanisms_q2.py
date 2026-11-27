"""Observed-support gas/oxygen relationships in detector and aligned source time."""
import numpy as np
from scipy.special import expit
from scipy.optimize import least_squares
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.stats import norm, linregress, spearmanr
from reconstruct_q2 import R1_main
from delay_q2 import Transport, Plug


TARGETS = ["q_CO2", "q_CO", "Q_CO2", "Q_CO"]


def relation_nodes(frame, key, step):
    u, y = frame[key].to_numpy(), frame[TARGETS].to_numpy()
    nodes = {}
    for center in np.arange(0., u[-1] + 1e-9, step):
        use = (abs(u - center) <= step / 2) & frame.observed_mask.to_numpy()
        if use.any():
            nodes[center] = y[0] if center == 0 else np.median(y[use], axis=0)
    return pd.DataFrame.from_dict(nodes, orient="index", columns=TARGETS)


def relation_curve(nodes, ids):
    groups = pd.concat([nodes[i] for i in ids]).groupby(level=0)
    curve = groups.median().loc[groups.size() >= 3].copy()
    curve[TARGETS[2:]] = curve[TARGETS[2:]].cummax()
    return curve


def oxygen_relations(frames):
    """All grid widths and baselines share one detector mask per held-out heat."""
    frames = {i: f.assign(x=f.V_O2 - f.V_O2.iloc[0]) for i, f in frames.items()}
    common = {i: (f.x <= 3300).to_numpy() & f.observed_mask.to_numpy() for i, f in frames.items()}
    predictions, plot_curve = {}, None
    for dx, dt in ((50, 10), (100, 20), (200, 40)):
        xn = {i: relation_nodes(f, "x", dx) for i, f in frames.items()}
        tn = {i: relation_nodes(f, "t_phys", dt) for i, f in frames.items()}
        if dx == 100:
            plot_curve = relation_curve(xn, frames).rename_axis("x").reset_index().to_dict("records")
        for i, test in frames.items():
            train = sorted(frames.keys() - {i})
            x, t = test.x.to_numpy(), test.t_phys.to_numpy()
            interpolated = []
            for nodes, axis in ((xn, x), (tn, t)):
                curve = relation_curve(nodes, train)
                interpolated.append(np.column_stack([np.interp(axis, curve.index, curve[k],
                    left=np.nan, right=np.nan) for k in TARGETS]))
            px, pt = interpolated
            design, response = [], []
            for j in train:
                g = frames[j].query("x <= 3300 and observed_mask")
                design.append(np.column_stack([np.ones(len(g)), g.x]) / np.sqrt(len(g)))
                response.append(g[TARGETS].to_numpy() / np.sqrt(len(g)))
            X, Y = np.vstack(design), np.vstack(response)
            beta = np.linalg.lstsq(X, Y, rcond=None)[0]
            beta[0, 2:] = 0
            beta[1, 2:] = X[:, 1] @ Y[:, 2:] / (X[:, 1] @ X[:, 1])
            models = dict(oxygen_curve=px, time_curve=pt,
                oxygen_affine=np.maximum(0, np.column_stack([np.ones(len(x)), x]) @ beta),
                integrated_oxygen_curve=np.column_stack([px[:, :2],
                    cumulative_trapezoid(px[:, :2], t, axis=0, initial=0)]))
            predictions[dx, dt, i] = models
            for pred in models.values():
                common[i] &= np.isfinite(pred).all(axis=1)
    folds = []
    for (dx, dt, i), models in predictions.items():
        g, mask = frames[i], common[i]
        for model, pred in models.items():
            for j, target in enumerate(TARGETS):
                y = g[target].to_numpy()[mask]
                error = pred[mask, j] - y
                sse = error @ error
                folds.append(dict(dx=dx, dt=dt, att=i, train_ids=sorted(frames.keys()-{i}),
                    model=model, target=target, n_scored=len(y), n_x_range=int((g.x<=3300).sum()),
                    mae=np.abs(error).mean(), rmse=np.sqrt(sse/len(y)),
                    r2=1-sse/np.sum((y-y.mean())**2), sse=sse, sum_y=y.sum(), sum_y2=y@y))
    g = pd.DataFrame(folds).groupby(["dx","dt","model","target"])
    summary = g.agg(macro_mae=("mae","mean"), median_heat_mae=("mae","median"),
        worst_heat_mae=("mae","max"), macro_rmse=("rmse","mean"), macro_r2=("r2","mean"),
        n_scored=("n_scored","sum"), n_x_range=("n_x_range","sum"))
    summary["pooled_r2"] = 1-g.sse.sum()/(g.sum_y2.sum()-g.sum_y.sum()**2/summary.n_scored)
    return summary.reset_index(), folds, plot_curve


def classic_relations(frames):
    records = {}
    for i, f in frames.items():
        x = (f.V_O2 - f.V_O2.iloc[0]).to_numpy()
        valid = f.observed_mask.to_numpy()
        use = (x <= 3300) & valid
        ends = np.array([k for k in range(40, len(f), 40) if x[k] <= 3300 and valid[k-40:k+1].all()])
        stats = {}
        for key in TARGETS:
            y = f[key].to_numpy()
            row = dict(level_rho=spearmanr(x[use], y[use]).statistic,
                       increment_20s_rho=spearmanr(x[ends]-x[ends-40], y[ends]-y[ends-40]).statistic)
            if key.startswith("Q"):
                fit = linregress(x[use], y[use])
                row.update(slope=fit.slope, r2=fit.rvalue**2)
            else:
                peak = np.flatnonzero(valid)[np.argmax(y[valid])]
                row.update(V_peak_over_V_tot=f.V_O2.iloc[peak]/f.V_O2.iloc[-1],
                           x_peak_over_x_end=x[peak]/x[-1])
            stats[key] = row
        records[i] = stats
    aggregate = {k: {field: dict(mean=np.mean(values), median=np.median(values))
        for field in records[1][k] for values in [[v[k][field] for v in records.values()]]} for k in TARGETS}
    return records, aggregate


def onset_response(mains, fits, refinement):
    markers, folds, summaries, axes = [], [], [], {}
    for i, s in mains.items():
        for clock, native in (("t_phys", s.t_phys), ("t_nominal", s.t_nominal - s.t_nominal[0])):
            fit = fits[i, 0] if clock == "t_phys" else R1_main(s, *refinement[i], axis=native)
            t = np.arange(0, min(180., native[-1]) + 1.e-9, .5)
            x = fit.o2.volume(t) - fit.o2.volume(0.)
            axes[i, clock] = t, x
            gaps = np.flatnonzero(s.gap_after)
            for gas, flow in (("CO2", fit.co2), ("CO", fit.co)):
                y = flow(t)
                base = np.median(y[t < 5])
                for threshold, persistence in ((1.,3), (.5,3), (2.,3), (1.,1), (1.,5)):
                    level = base + threshold
                    n = 2*persistence + 1
                    starts = np.flatnonzero(np.convolve((y >= level).astype(int), np.ones(n), "valid") == n)
                    if not len(starts):
                        raise ValueError(f"Missing onset for {i}/{gas}/{clock}")
                    k = starts[0]
                    left = max(0, k-1)
                    onset = np.interp(level, y[left:k+1], t[left:k+1])
                    dose = np.interp(onset, t, x)
                    gap = np.any((t[left] < native[gaps+1]) & (t[k]+persistence > native[gaps]))
                    q_o2_at_cross = float(fit.o2(onset))
                    markers.append(dict(record_type="marker", att=i, clock=clock, gas=gas,
                        threshold=threshold, persistence=persistence, baseline=base, onset_s=onset,
                        dose_m3=dose, q_early_10s=x[20]/10, q_early_20s=x[40]/20,
                        avg_q_to_marker=dose/onset, inst_q_at_crossing=q_o2_at_cross,
                        in_marked_gap=bool(gap), below_4_m3s=bool(q_o2_at_cross < 4)))
    keys = ["clock","gas","threshold","persistence"]
    for key, group in pd.DataFrame(markers).groupby(keys):
        for cohort, omit in (("all10",()), ("without_heat5",(5,)), ("without_heat6",(6,)),
                             ("without_heat5_6",(5,6))):
            use = group[~group.att.isin(omit)]
            label = dict(zip(keys,key), cohort=cohort)
            errors = []
            for row in use.itertuples():
                train = use[use.att != row.att]
                dose, constant = train.dose_m3.median(), train.onset_s.median()
                t, x = axes[row.att,row.clock]
                if not x[0] <= dose <= x[-1]:
                    raise ValueError("Onset dose outside held-out counter range")
                pred = np.array([np.interp(dose,x,t), constant, dose/row.q_early_10s, dose/row.q_early_20s])
                errors.append(pred-row.onset_s)
                folds.append(dict(**label, record_type="fold", att=row.att, train_ids=",".join(map(str,train.att)),
                    training_dose=dose, onset_s=row.onset_s, dose_prediction=pred[0], constant_prediction=constant,
                    early10_prediction=pred[2], early20_prediction=pred[3]))
            err = np.array(errors)
            scores = {}
            for j, model in enumerate(("dose","constant","early10","early20")):
                scores["mae_"+model] = np.abs(err[:,j]).mean()
                scores["rmse_"+model] = np.sqrt(np.mean(err[:,j]**2))
            summaries.append(dict(**label, record_type="summary", n_heats=len(use), median_dose=use.dose_m3.median(),
                median_onset=use.onset_s.median(), **scores))
    return pd.DataFrame(markers+folds+summaries), summaries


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

