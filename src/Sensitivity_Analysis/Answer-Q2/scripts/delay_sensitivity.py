"""Run the registered Q2 mixing-time experiment from the repository root."""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

SRC = Path(__file__).resolve().parents[3]
Q2 = SRC / "Q2"
OUT = SRC.parent / ".cache/sensitivity/delay"
sys.path.insert(0, str(Q2 / "scripts"))
import delay_q2 as d
from data_io_q2 import load_grid_segments
from reconstruct_q2 import fit_segment_r1

FIXED_T = [0, 5, 10, 15, 20, 30, 40, 60, 80]
ORIGINAL_T = [0, 4, 12, 20]
FREE_T = ORIGINAL_T + [30, 40, 60, 80]
FAMILIES = ["D0_const", "D1_plug"]


def write_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def load_heats():
    ticks = SRC / "Q0/results/q0_half_second_row_mapping.csv"
    segments = [s for s in load_grid_segments(ticks) if s.segment_id == 0]
    assert len(segments) == 10 and all(s.time_source == "ticks" for s in segments)
    fits = {(s.att, 0): fit_segment_r1(s, refine_gas=True) for s in segments}
    return d.build_heat_series(segments, fits)


def stat_bank(heats, family, params):
    """Use the production FP64 transport, mixing, and residual projection."""
    grid = [native(family, p) for p in params]
    return np.stack(d._precompute_bank(heats, family, grid), axis=-1)


def native(family, params):
    return d.Plug(*params) if family == "D1_plug" else (params[0], params[3])


def row(family, p):
    return list(asdict(p).values()) if family == "D1_plug" else [p[0], 0.0, 0.0, p[1]]


def cpu_stats(heats, family, p):
    return np.array([d._sufficient_stats(h, family, p) for h in heats]).T


def training_loss(heats, family, p):
    stats = cpu_stats(heats, family, p)
    if not np.isfinite(stats).all():
        return 1e9
    return float(d._stats_to_mse_gain_r(*stats)[0].mean())


def score(heats, held, family, p):
    train = [h for h in heats if h.att != held]
    stats = cpu_stats(train, family, p)
    loss, gains, _ = d._stats_to_mse_gain_r(*stats)
    held_heat = next((h for h in heats if h.att == held), None)
    test_rmse = float("nan")
    if held_heat is not None:
        test_mse = d._stats_to_mse_gain_r(*d._sufficient_stats(held_heat, family, p), gain=gains.mean())[0]
        test_rmse = float(np.sqrt(test_mse))
        assert np.isfinite(test_rmse)
    return dict(att=held, model=family, train_objective=float(loss.mean()),
                train_rmse=float(np.sqrt(loss).mean()), test_rmse=test_rmse,
                gain=float(gains.mean()), **dict(zip(("tau0","V_eff","q0","T_lag"), row(family,p))))


def refine_free(heats, family, start, ceiling):
    original = d.MIXING_CEILING_S
    try:
        d.MIXING_CEILING_S = ceiling
        fn = d._refine_plug if family == "D1_plug" else d._refine_const
        return fn(heats, np.ones(len(heats)), start)
    finally:
        d.MIXING_CEILING_S = original


def refine_fixed(heats, family, start):
    tau, volume, q0, mix = row(family,start)
    def unpack(x):
        return native(family, [x[0], *x[1:], mix] if family=="D1_plug" else [x[0],0,0,mix])
    def objective(x):
        if np.any(x < 0) or x[0] > d.OPEN_MAX_LAG_S:
            return 1e9
        if family == "D1_plug" and (x[1] > 360 or x[2] > 3 or x[0]+x[1]/(4.74+x[2]) > 120):
            return 1e9
        return training_loss(heats, family, unpack(x))
    x0 = [tau, volume, q0] if family == "D1_plug" else [tau]
    # A nondegenerate simplex lets zero grid coordinates move into their supported range.
    simplex = np.tile(np.array(x0, dtype=float), (len(x0)+1, 1))
    for i, delta in enumerate([1., 5., .15][:len(x0)]):
        upper = [120., 360., 3.][i]
        simplex[i+1, i] += delta if x0[i]+delta <= upper else -delta
    opt = minimize(objective, x0, method="Nelder-Mead",
                   options=dict(initial_simplex=simplex, maxiter=140,xatol=.05,fatol=1e-7))
    return unpack(opt.x) if opt.fun <= objective(np.array(x0)) else start


def best_index(mean_loss, include):
    loss = np.where(include, mean_loss, np.inf)
    k = np.argmin(loss)
    assert np.isfinite(loss[k])
    return k


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    heats = load_heats()
    original_grids = d._build_grids()
    print("Calibrated workbook reconstruction complete", flush=True)
    grids, banks = {}, {}
    for fam in FAMILIES:
        original = np.array([row(fam,p) for p in original_grids[fam]])
        new = [list(p[:3])+[m] for p in original if p[3]==0 for m in FIXED_T if m not in ORIGINAL_T]
        grids[fam] = np.vstack((original,new))
        # The original parameter ordering is retained in argmin tie breaks.
        stats = stat_bank(heats, fam, grids[fam][:len(original)])
        banks[fam] = d._stats_to_mse_gain_r(*np.moveaxis(stats,2,0))[0]
    baselines, old_chosen = [], {}
    reference = pd.read_csv(Q2 / "results/delay_models_loho.csv").set_index(["att","model"])
    for i, heat in enumerate(heats):
        idx = np.arange(len(heats)) != i
        train = [h for h in heats if h.att != heat.att]
        for fam in FAMILIES:
            means = banks[fam][idx].mean(0)
            k = best_index(means,np.isfinite(means))
            p = refine_free(train, fam, native(fam,grids[fam][k]),20)
            res = score(heats,heat.att,fam,p)
            old_chosen[heat.att,fam] = p
            ref=reference.loc[heat.att,fam]
            res.update(n=int(heat.mask.sum()),ref_n=int(ref.n_samples),ref_rmse=float(ref.rmse))
            baselines.append(res)
            if res["n"]!=res["ref_n"] or abs(res["test_rmse"]-ref.rmse)>5e-7:
                write_json("baseline_mismatch.json",res)
                raise RuntimeError(f"First baseline mismatch: {res}")
    baseline=pd.DataFrame(baselines)
    baseline.to_csv(OUT / "baseline.csv",index=False)
    avg=baseline.groupby("model").test_rmse.mean().round(4)
    assert avg.to_dict()=={"D0_const":.5386,"D1_plug":.5377},avg
    print("Baseline passed",avg.to_dict(),flush=True)
    for fam in FAMILIES:
        start=banks[fam].shape[1]
        stats=stat_bank(heats, fam, grids[fam][start:])
        banks[fam]=np.hstack((banks[fam],d._stats_to_mse_gain_r(*np.moveaxis(stats,2,0))[0]))
    free_rows, profile, starts = [], [], []
    for held in [h.att for h in heats]+[0]:
        train=[h for h in heats if h.att!=held]
        idx=[i for i,h in enumerate(heats) if h.att!=held]
        for fam in FAMILIES:
            grid=grids[fam]
            means=banks[fam][idx].mean(0)
            valid=np.isfinite(means)
            for ceiling, allowed in [(20,ORIGINAL_T),(80,FREE_T)]:
                k=best_index(means,valid & np.isin(grid[:,3],allowed))
                if ceiling==20 and held:
                    p=old_chosen[held,fam]
                else:
                    p=refine_free(train,fam,native(fam,grid[k]),ceiling)
                if ceiling==20:
                    base=p
                else:
                    # Preserve the feasible nested fit when the expanded start refines worse.
                    p=min([base,p],key=lambda candidate:training_loss(train,fam,candidate))
                free_rows.append(dict(ceiling=ceiling,**score(heats,held,fam,p)))
            if held==0:
                continue
            for mix in FIXED_T:
                allowed=valid & (grid[:,3]==mix)
                branches=[allowed] if fam=="D0_const" else [allowed & (grid[:,1]<=180),allowed & (grid[:,1]>180)]
                candidates=[]
                for branch,condition in enumerate(branches):
                    k=best_index(means,condition)
                    guess=native(fam,grid[k])
                    p=refine_fixed(train,fam,guess)
                    res=score(heats,held,fam,p)
                    starts.append(dict(branch=branch,start_params=json.dumps(list(grid[k])),**res))
                    candidates.append(res)
                profile.append(min(candidates,key=lambda r:r["train_objective"]))
        print(f"Finished heat {held} profiles/free fits",flush=True)
    profiles=pd.DataFrame(profile)
    profiles.to_csv(OUT / "profiles.csv",index=False)
    pd.DataFrame(starts).to_csv(OUT / "profile_starts.csv",index=False)
    free=pd.DataFrame(free_rows)
    free.to_csv(OUT / "free_fits.csv",index=False)
    paired=free.loc[(free.att!=0)&(free.model=="D1_plug")].pivot(index="att",columns="ceiling",values="test_rmse")
    reduction=1-paired[80].mean()/paired[20].mean()
    wins=int((paired[80]<paired[20]).sum())
    ceiling=80 if reduction>=.01 and wins>=7 else 20
    full=free.loc[(free.att==0)&(free.model=="D1_plug")&(free.ceiling==ceiling)].iloc[0]
    p=d.Plug(**{col:full[col] for col in ("tau0","V_eff","q0","T_lag")})
    g=grids["D1_plug"]
    ok=np.all(np.isfinite(banks["D1_plug"]),axis=0)&np.isin(g[:,3],FREE_T if ceiling==80 else ORIGINAL_T)
    draws=np.random.default_rng(2026).integers(10,size=(500,10))
    weights=np.array([np.bincount(r,minlength=10) for r in draws])/10
    boot=g[ok][np.argmin(weights @ banks["D1_plug"][:,ok],axis=1)]
    def boot_tau(flows):
        return boot[:,:1]+boot[:,1:2]/(np.asarray(flows)[None,:]+boot[:,2:3])
    low_high=[2.35,4.74]
    tau_diff=boot_tau(low_high)
    ci=lambda x:np.percentile(x,[2.5,97.5]).tolist()
    summary=dict(adopted_ceiling_s=ceiling,baseline_mean=float(paired[20].mean()),expanded_mean=float(paired[80].mean()),
                 relative_reduction=float(reduction),improved_heats=wins,params=asdict(p),tau_474=float(p.tau(4.74)),
                 tau_474_interval_s=ci(boot_tau([4.74])[:,0]),half_response_s=float(p.tau(4.74)+p.T_lag*np.log(2)),
                 half_response_interval_s=ci(boot_tau([4.74])[:,0]+boot[:,3]*np.log(2)),
                 low_high_flows=low_high,low_minus_high_s=float(-np.diff(p.tau(low_high))[0]),
                 low_minus_high_interval_s=ci(tau_diff[:,0]-tau_diff[:,1]),
                 delta_435_474_s=float(-np.diff(p.tau([4.35,4.74]))[0]),
                 delta_435_474_interval_s=ci(-np.diff(boot_tau([4.35,4.74]),axis=1)[:,0]),
                 bootstrap_draws=500,seed=2026)
    handoff = json.loads((Q2 / "results/q2_q3_handoff.json").read_text(encoding="utf-8"))
    saved = {h["att"]: h["fold_D1_plug"] for h in handoff["heats"]}
    selected = free.loc[(free.att != 0) & (free.model == "D1_plug") & (free.ceiling == ceiling)]
    field_names = ("tau0", "V_eff", "q0", "T_lag")
    contract = {int(r.att): {k: float(r[k]) for k in field_names} for _, r in selected.iterrows()}
    identical = [att for att, params in contract.items() if params == saved[att]]
    summary.update(unchanged_fold_parameters=identical,
                   max_baseline_rmse_abs_difference=float(abs(baseline.test_rmse - baseline.ref_rmse).max()))
    if ceiling == 20:
        assert len(identical) == 10 and asdict(p) == handoff["global_D1_plug"]
    write_json("summary.json",summary)
    pd.DataFrame(boot,columns=["tau0","V_eff","q0","T_lag"]).to_csv(OUT/"bootstrap.csv",index=False)
    flows=np.linspace(2.35,4.85,126)
    lo,hi=np.percentile(boot_tau(flows),[2.5,97.5],axis=0)
    pd.DataFrame(dict(q=flows,tau=p.tau(flows),lo=lo,hi=hi)).to_csv(OUT/"delay_band.csv",index=False)
    agg=profiles.groupby(["model","T_lag"])[["train_rmse","test_rmse"]].mean().reset_index()
    agg.to_csv(OUT / "profiles_mean.csv",index=False)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8.4,3.55),layout="constrained")
    for fam,name,color in zip(FAMILIES,["Fixed delay","Flow-dependent delay"],["#9c4a24","#11567a"]):
        g=agg.loc[agg.model==fam]
        ax.plot(g.T_lag,g.test_rmse,"o-",ms=3.4,c=color,label=name+" · held out")
        ax.plot(g.T_lag,g.train_rmse,".--",ms=4,c=color,label=name+" · train")
    ax.set(xlabel="Fixed mixing time T (s)",ylabel="Mean heat RMSE (m³/s)",title="(a) Mixing-time profile")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.22),ncol=2,fontsize=7,frameon=False)
    bx.fill_between(flows,lo,hi,color="#c4dce7",label="95% whole-heat interval")
    bx.plot(flows,p.tau(flows),color="#11567a",label="Fitted steady delay")
    bx.scatter([4.74],[p.tau(4.74)],s=17,c="#11567a")
    bx.set(xlabel="Oxygen flow (m³/s)",ylabel="Steady delay (s)",title="(b) Flow-dependent delay")
    bx.legend(fontsize=8,frameon=False)
    for a in (ax,bx):
        a.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT / "q2_delay_sensitivity.pdf")
    print(summary,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT, help="Destination for the figure and numerical outputs")
    OUT = parser.parse_args().output
    with threadpool_limits(limits=1,user_api="blas"):
        run()
