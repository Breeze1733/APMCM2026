"""B+C calibrated-clock probe experiment. Run using the project modeling Python with -B."""
from pathlib import Path
import argparse
import json
import sys
import time
from itertools import product
from unittest.mock import patch

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[4]
PROJECT = SRC/"Q3"
WORK = SRC.parent/".cache/sensitivity"
HERE = WORK/"probe"
sys.path.insert(0,str(PROJECT/"scripts"))
import common_q3 as common
import observer_q3 as original
from models_q3 import scheduled
from gpu_replay import Batch, Kernel
import torch

ORIGINAL = tuple(common.PERIODS)
FIRST = (.5,2.,5.,10.,15.,30.,60.,120.)
EXTRA = (1.,3.,7.5,12.5)
GASES = common.GASES
IDS = common.IDS
RESULTS = PROJECT/"results"
PUBLISHED = HERE/"rerun_results"
INNER = WORK/"inner_streams/cache"
TARGETS = WORK/"ablation/cache"


def dump(path,obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(original.clean(obj),indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def calibrated(t,seg,p,phase):
    mask = np.zeros(len(t),bool)
    if not np.isfinite(p):
        return mask
    for s in np.unique(seg):
        rows = np.flatnonzero(seg==s)
        times = t[rows]
        assert np.isfinite(times).all() and (np.diff(times)>0).all()
        due = np.arange(int((times[-1]-times[0])/p)+1)*p + times[0]+phase
        i = np.searchsorted(times,due,side="left")
        mask[rows[i[i<len(times)]]] = True
    return mask


def prefix(periods, passes):
    best = None
    for p,q in zip(periods,passes):
        if not np.isfinite(p) or not np.all(q):
            break
        best = p
    assert best is not None
    return best


def rule_tests():
    t = np.arange(120)*.5
    for p in (*FIRST,*EXTRA):
        for phase in np.arange(4)*p/4:
            np.testing.assert_array_equal(calibrated(t,0*t,p,phase),scheduled(len(t),p,phase))
    t = np.array([0.,.5,3.,3.5,0.,1.5,2.])
    seg = np.array([0,0,0,0,1,1,1])
    np.testing.assert_array_equal(np.flatnonzero(calibrated(t,seg,1.,0)), [0,2,4,5,6])
    np.testing.assert_array_equal(np.flatnonzero(calibrated(t,seg,1.,.25)), [1,2,3,5])
    assert prefix([.5,2,5,10,np.inf],[[1,1],[0,1],[1,0],[1,1],[1,1]])==.5
    assert prefix([.5,2,np.inf],[[1,1],[1,1],[1,1]])==2


def make_context(soft,t,truth,scored):
    assert soft.shape==t["gas"].shape==truth.shape
    assert np.isfinite(soft).all() and (soft>=0).all() and np.isfinite(truth[scored]).all()
    return dict(soft=soft,gas=t["gas"],source=t["source_B+C"],truth=truth,scored=scored,
                t=t["t"],segment=t["segment"])


def outer(h,archive):
    with common.frozen_frame(h) as f:
        t = {k:f[k] for k in ("gas","source_B+C","t","segment","match","sequence")}
    for k in ("match","segment","sequence"):
        np.testing.assert_array_equal(t[k],archive[f"h{h:02}_{k}"])
    return make_context(archive[f"h{h:02}_stage4_final_b_soft"],t,t["gas"][t["match"].clip(0)],
                        (t["match"]>=0)&(t["segment"]==0))


def masks(ctx,periods,legacy=False):
    arr=[]; counts=[]; main=ctx["segment"]==0
    for p in periods:
        masks_p=[]; count_p=[]
        for ph in range(4):
            phase = ph*p/4 if np.isfinite(p) else 0.
            read = (scheduled(len(main),p,phase) if legacy else calibrated(ctx["t"],ctx["segment"],p,phase))
            valid = common.valid_updates(ctx["gas"],read,ctx["source"])
            masks_p.append(valid)
            count_p.append([int((read&main).sum()),int((valid&main).sum()),int(main.sum())])
        arr.append(masks_p); counts.append(count_p)
    return np.asarray(arr),np.asarray(counts)


def selection_file():
    return json.loads((RESULTS/"models/mode_b_selected.json").read_text(encoding="utf8"))


def baseline(kernel):
    periods=(*ORIGINAL,np.inf)
    selected=selection_file()
    expected=pd.read_csv(RESULTS/"q3_final_by_heat.csv")
    legacy=pd.read_csv(RESULTS/"q3_cadence.csv")
    rows=[]
    worst_frame=worst_mae=0.
    with np.load(RESULTS/"models/frames_mode_b.npz") as archive:
        configs=json.loads(str(archive["configs"]))
        for h in IDS:
            ctx=outer(h,archive)
            valid,count=masks(ctx,periods,True)
            old=np.asarray(selected[str(h)][str(h)]["stage4_1b_plus_4_2e"]["observer"]["params"])
            assert np.all(old[:,:,-1]==0)
            params=np.concatenate([old,old[:1]])[:,None,:,:4]
            batch=Batch(kernel,[ctx],[valid])
            losses,frames=batch.run(params,frames=True)
            saved=archive[f"h{h:02}_stage4_final_BC"]
            for j,p in enumerate(periods):
                frozen=ctx["soft"][None] if np.isinf(p) else saved[[i for i,c in enumerate(configs)
                    if float(c["period"])==p and not c["shutoff"]]]
                predictions=frames[0,j,0].transpose(0,2,1)
                worst_frame=max(worst_frame,float(np.max(abs(predictions-frozen))))
                np.testing.assert_allclose(predictions,np.broadcast_to(frozen,predictions.shape),
                                           rtol=0,atol=1e-10,err_msg=f"Old observer heat {h}, period {p}")
                for g,gas in enumerate(GASES):
                    score=losses[0,j,0,:,g].mean()
                    wanted=expected[(expected.heat==h)&(expected.period==p)&(expected.gas==gas)&
                          (~expected.shutoff)&(expected.condition==("Mode B" if np.isinf(p) else "B+C"))]
                    assert len(wanted)==1
                    err=abs(score-wanted.measured_mae.iloc[0])
                    assert err<1e-10,(h,p,gas,score,wanted.measured_mae.iloc[0])
                    worst_mae=max(worst_mae,err)
                    rows.append(dict(heat=h,period=p,gas=gas,mae=score,read_fraction=(count[j,:,0]/count[j,:,2]).mean()))
    df=pd.DataFrame(rows)
    df.to_csv(PUBLISHED/"legacy_by_heat.csv",index=False)
    for gas in GASES:
        cells=df[df.gas==gas].pivot(index="heat",columns="period",values="mae")
        groups=df[df.gas==gas].groupby("period")
        src=legacy[legacy.gas==gas].set_index("period").loc[list(periods)]
        ae=cells.mean().to_numpy()
        growth=100*(ae/ae[0]-1)
        within=(cells.to_numpy()<=1.1*cells[[.5]].to_numpy()).sum(axis=0)
        passed=(growth<=10+1e-12)&(within>=8)
        for key,new in (("measured_mae",ae),("within",within),("increase_pct",growth),
                        ("qualifies",passed),("longest",np.max(np.array(periods)[passed])),
                        ("read_fraction",groups.read_fraction.mean().to_numpy())):
            np.testing.assert_allclose(src[key].to_numpy().astype(float),new,rtol=0,atol=1e-10)
    assert np.all(legacy.joint==.5)
    dump(PUBLISHED/"baseline.json",dict(device=torch.cuda.get_device_name(),torch=torch.__version__,
         cuda=torch.version.cuda,old_table_rows=len(legacy),old_heat_gas_period_cells=len(rows),
         max_frame_error=worst_frame,max_mae_error=worst_mae))


def cpu_gpu_check(kernel):
    with np.load(RESULTS/"models/frames_mode_b.npz") as a:
        ctx=outer(1,a)
    valid,_=masks(ctx,[5.])
    params=np.array([[[[2.5,25.,.5,0.],[80.,.25,2.5,1.]],
                      [[.125,800.,2.,0.],[400.,4.,0.,1.]]]])
    batch=Batch(kernel,[ctx],[valid])
    def cpu():
        data=np.empty((2,4,2,len(ctx["t"])))
        for c,ph,g in product(range(2),range(4),range(2)):
            t,d,eps,ou=params[0,c,g]
            data[c,ph,g]=common.observer_column(ctx["soft"][:,g],ctx["gas"][:,g],valid[0,ph],
                 ctx["source"],t,d,eps,bool(ou),ctx["source"],0.)
        return data
    cpu(); batch.run(params,frames=True)
    start=time.perf_counter()
    ref=cpu()
    cpu_time=time.perf_counter()-start
    start=time.perf_counter()
    _,frames=batch.run(params,frames=True)
    gpu_time=time.perf_counter()-start
    worst=float(np.abs(ref-frames[0,0]).max())
    assert worst<1e-10,worst
    grid_valid,_=masks(ctx,ORIGINAL)
    trial=np.repeat(params,5,axis=0)
    grid_loss,_=Batch(kernel,[ctx],[grid_valid]).run(trial)
    cpu_params=np.concatenate([trial,np.zeros((*trial.shape[:3],1))],axis=3)
    expected=original.grid_phase_losses(ctx["soft"],ctx["gas"],ctx["source"],grid_valid,
               np.flatnonzero(ctx["scored"]),ctx["truth"],ctx["source"],cpu_params)
    discrepancy=float(abs(grid_loss[0].mean(axis=2)-expected).max())
    assert discrepancy<1e-10,discrepancy
    dump(PUBLISHED/"parity.json",dict(heat=1,period=5,rows=len(ctx["t"]),columns=16,
          cpu_seconds=cpu_time,gpu_seconds=gpu_time,max_frame_error=worst,
          five_period_phase_averaged_loss_max_error=discrepancy,
          gpu_timing="warm; resident inputs, includes parameters upload and results download",
          rule_tests=["regular half-second grid","gaps and segment restart","non-contiguous joint set and off exclusion"]))


def inner_contexts(h):
    values=[]
    with np.load(TARGETS/f"targets_{h}.npz") as target,np.load(INNER/f"b_oof_{h}.npz") as data:
        for v in IDS:
            if v==h:
                continue
            prefix=f"h{h:02}_v{v:02}_"
            np.testing.assert_array_equal(data[prefix+"train"],[i for i in IDS if i not in (h,v)])
            t={k:target[f"{v}_{k}"] for k in ("gas","source_B+C","t","segment","sequence","match",
                                              "measured_mask","measured_gas")}
            scored=t["measured_mask"]
            np.testing.assert_array_equal(t["sequence"][scored],data[prefix+"sequence"])
            np.testing.assert_array_equal(t["match"][scored],data[prefix+"match"])
            soft=data[prefix+"BC_final_soft"]
            values.append(make_context(soft,t,t["measured_gas"],scored))
    return values


def reference_fit(kernel,h,contexts,legacy):
    batch=Batch(kernel,contexts,[masks(x,ORIGINAL,legacy=legacy)[0] for x in contexts])
    def evaluate(_contexts,params):
        assert np.all(params[:,:,:,-1]==0)
        scores=[]
        for start in range(0,params.shape[1],20):
            losses,_=batch.run(params[:,start:start+20,:,:4])
            scores.append(losses.mean(axis=3))
        return np.concatenate(scores,axis=2)
    with patch.object(original,"evaluate",evaluate):
        choices=original.tune_families(h,"B+C","legacy" if legacy else "calibrated",contexts,[])
        chosen,eps_loss=original.tune_column(contexts,original.parameters(choices,"winner"),2,original.EPS_GRID)
    return choices,chosen,eps_loss


def verify_inner_streams(kernel,h,contexts,archive):
    choices,chosen,_=reference_fit(kernel,h,contexts,legacy=True)
    saved=selection_file()[str(h)][str(h)]["stage4_1b_plus_4_2e"]["observer"]
    reference=np.asarray(saved["params"])
    ctx=outer(h,archive)
    held=Batch(kernel,[ctx],[masks(ctx,ORIGINAL,legacy=True)[0]])
    _,fresh=held.run(chosen[:,None,:,:4],frames=True)
    _,old=held.run(reference[:,None,:,:4],frames=True)
    result=dict(heat=h,winner=[x["winner"] for x in choices],expected_winner=saved["family"],
                different_parameter_slots=int(np.count_nonzero(chosen!=reference)),
                first_different_slot=np.argwhere(chosen!=reference)[:1],
                max_heldout_frame_difference=float(abs(fresh-old).max()),
                params=chosen,expected=reference)
    dump(PUBLISHED/f"legacy_refit_{h}.json",result)
    assert result["different_parameter_slots"]==0 and result["winner"]==saved["family"],(
        f"Legacy observer tuning mismatch in heat {h}",result["first_different_slot"],
        result["max_heldout_frame_difference"])


def scheduled_counts():
    rows=[]
    periods=(*FIRST,np.inf)
    with np.load(RESULTS/"models/frames_mode_b.npz") as archive:
        for h in IDS:
            ctx=outer(h,archive)
            valid,counts=masks(ctx,periods)
            for pi,p in enumerate(periods):
                for ph in range(4):
                    reads,feedback,n=counts[pi,ph]
                    rows.append(dict(heat=h,period=p,phase_fraction=ph/4,scheduled_reads=reads,
                                     valid_updates=feedback,primary_rows=n))
    df=pd.DataFrame(rows)
    df.to_csv(HERE/"calibrated_schedule_by_phase.csv",index=False)
    avg=df.groupby(["period","heat"]).mean(numeric_only=True).groupby("period").sum()
    avg["scheduled_read_reduction_pct"]=100*(1-avg.scheduled_reads/avg.loc[.5,"scheduled_reads"])
    avg.drop(columns="phase_fraction").to_csv(PUBLISHED/"calibrated_schedule_counts.csv")


def parameter_bank(periods,pairs,ou=False,eps=None):
    result=np.zeros((len(periods),len(pairs),2,4))
    result[:,:,:,:2]=np.asarray(pairs)[None,:,None,:]
    result[:,:,:,3]=ou
    if eps is not None:
        result[:,:,:,2]=eps
    return result


def bank_losses(batch,periods,pairs,ou=False,eps=None):
    # Bounded launches keep the display GPU responsive while fitting a full fold.
    group=20
    losses=[]
    for start in range(0,len(pairs),group):
        pars=parameter_bank(periods,pairs[start:start+group],ou,eps)
        scores,_=batch.run(pars)
        losses.append(scores.mean(axis=3))
    return np.concatenate(losses,axis=2)


def period_fits(batch,periods,frozen):
    eps=frozen["epsilon"]
    exp_pairs=list(product(original.EXP_T,original.EXP_D))
    ou_pairs=list(product(original.OU_D,original.OU_Q))
    initial=bank_losses(batch,periods,exp_pairs,eps=eps)
    avg=initial.mean(axis=0)
    grids={}
    for g in range(2):
        for pi in range(len(periods)):
            scores=avg[pi,:,g]
            T,D=original.exp_grid_for(exp_pairs[np.argmin(scores)])
            grids[pi,g]=list(product(T,D))
    all_pairs=set(pair for grid in grids.values() for pair in grid)
    all_pairs.update(frozen["shared_exp"])
    additions=sorted(all_pairs-set(exp_pairs))
    exp_loss=initial
    if additions:
        extra=bank_losses(batch,periods,additions,eps=eps)
        exp_loss=np.concatenate((initial,extra),axis=2)
        exp_pairs.extend(additions)
    ou_loss=bank_losses(batch,periods,ou_pairs,True,eps)
    par=np.zeros((len(periods),2,4))
    winners=[]
    decisions=[]
    shared_pairs={}
    for pi,p in enumerate(periods):
        chosen=[]
        for g in range(2):
            score=exp_loss[:,:,:,g].mean(axis=0)
            def best(key,criterion):
                ix=[exp_pairs.index(pair) for pair in grids[key,g]]
                return ix[np.argmin(criterion[ix])]
            fixed=ou_pairs.index((80.,.25))
            shared=exp_pairs.index(frozen["shared_exp"][g])
            shared_pairs[g]=exp_pairs[shared]
            local=best(pi,score[pi])
            best_ou=int(ou_loss[:,pi,:,g].mean(axis=0).argmin())
            options=[(ou_pairs[fixed],ou_loss[:,pi,fixed,g],True),
                     (exp_pairs[shared],exp_loss[:,pi,shared,g],False),
                     (exp_pairs[local],exp_loss[:,pi,local,g],False),
                     (ou_pairs[best_ou],ou_loss[:,pi,best_ou,g],True)]
            incumbent=0
            for j in range(1,4):
                old=options[incumbent][1]; new=options[j][1]
                reduction=float(1-new.mean()/old.mean())
                wins=int((new<old).sum())
                take=reduction>.01 and wins>=5
                decisions.append(dict(period=p,gas=GASES[g],incumbent=original.FAMILIES[incumbent],
                     challenger=original.FAMILIES[j],reduction=reduction,wins=wins,promoted=take))
                if take:
                    incumbent=j
            pair,_,ou=options[incumbent]
            par[pi,g]=[*pair,eps[g],float(ou)]
            chosen.append(original.FAMILIES[incumbent])
        winners.append(chosen)
    return dict(periods=periods,winners=winners,params=par,decisions=decisions,
                shared_exp=[shared_pairs[0],shared_pairs[1]])


def select_observers(kernel,h,periods,contexts):
    # Shared hyperparameters see only the five pre-existing calibrated cadences;
    # the frozen epsilon and shared pair enter the deploy-period family comparison.
    reference,params,eps_loss=reference_fit(kernel,h,contexts,legacy=False)
    epsilon=params[0,:,2]
    np.testing.assert_array_equal(params[:,:,2],np.broadcast_to(epsilon,(5,2)))
    frozen=dict(shared_exp=[tuple(r["params"]["shared_exp"][0][:2]) for r in reference],epsilon=epsilon)
    deployment=Batch(kernel,contexts,[masks(x,periods)[0] for x in contexts])
    fits=period_fits(deployment,periods,frozen)
    return dict(heldout=h,inner_heats=[i for i in IDS if i!=h],epsilon_loss=eps_loss,epsilon=epsilon,
                shared_training_winners=[r["winner"] for r in reference],**fits)


def evaluate_fold(kernel,h,periods,archive,stage):
    contexts=inner_contexts(h)
    verify_inner_streams(kernel,h,contexts,archive)
    fitted=select_observers(kernel,h,periods,contexts)
    if stage=="expanded":
        original_fit=json.loads((HERE/f"initial_fit_{h}.json").read_text(encoding="utf8"))
        for pi,p in enumerate(original_fit["periods"]):
            np.testing.assert_array_equal(original_fit["params"][pi],fitted["params"][periods.index(p)])
        np.testing.assert_array_equal(original_fit["epsilon"],fitted["epsilon"])
    dump(HERE/f"{stage}_fit_{h}.json",fitted)
    ctx=outer(h,archive)
    valid,count=masks(ctx,(*periods,np.inf))
    batch=Batch(kernel,[ctx],[valid])
    par=np.concatenate([fitted["params"],fitted["params"][:1]])[:,None]
    losses,frames=batch.run(par,frames=True)
    off=frames[0,-1,0].transpose(0,2,1)
    np.testing.assert_array_equal(off,np.broadcast_to(ctx["soft"],off.shape))
    rows=[]
    for pi,p in enumerate((*periods,np.inf)):
        for ph,g in product(range(4),range(2)):
            reads,feedback,n=count[pi,ph]
            rows.append(dict(heat=h,period=p,phase_fraction=ph/4,gas=GASES[g],mae=losses[0,pi,0,ph,g],
                             scheduled_reads=reads,valid_updates=feedback,primary_rows=n,
                             scored=int(ctx["scored"].sum())))
    pd.DataFrame(rows).to_csv(HERE/f"{stage}_phase_{h}.tmp",index=False)
    (HERE/f"{stage}_phase_{h}.tmp").replace(HERE/f"{stage}_phase_{h}.csv")


def verify_phase_scores(stage,df):
    """Independently count tick crossings per receipt and replay frozen choices on CPU."""
    max_error=0.
    with np.load(RESULTS/"models/frames_mode_b.npz") as archive:
        for h in IDS:
            ctx=outer(h,archive)
            main=ctx["segment"]==0
            fit=json.loads((HERE/f"{stage}_fit_{h}.json").read_text())
            records=df[df.heat==h].set_index(["period","phase_fraction","gas"])
            for pi,p in enumerate((*fit["periods"],np.inf)):
                for ph in range(4):
                    read=np.zeros(len(main),bool)
                    if np.isfinite(p):
                        for seg in np.unique(ctx["segment"]):
                            rows=np.flatnonzero(ctx["segment"]==seg)
                            ticks=np.floor((ctx["t"][rows]-ctx["t"][rows[0]]-ph*p/4)/p)
                            read[rows]=np.diff(ticks,prepend=-1)>0
                    baseline_mask=calibrated(ctx["t"],ctx["segment"],p,0. if np.isinf(p) else ph*p/4)
                    np.testing.assert_array_equal(read,baseline_mask)
                    valid=common.valid_updates(ctx["gas"],read,ctx["source"])
                    for g,gas in enumerate(GASES):
                        stored=records.loc[p,ph/4,gas]
                        assert stored.scheduled_reads==(read&main).sum() and stored.valid_updates==(valid&main).sum()
                        pred=ctx["soft"][:,g]
                        if np.isfinite(p):
                            t,d,eps,ou=fit["params"][pi][g]
                            pred=common.observer_column(pred,ctx["gas"][:,g],valid,ctx["source"],
                                                        t,d,eps,bool(ou),ctx["source"],0.)
                        rows=ctx["scored"]
                        loss=np.abs(pred[rows]-ctx["truth"][rows,g]).mean()
                        max_error=max(max_error,float(abs(loss-stored.mae)))
                        assert abs(loss-stored.mae)<1e-10,(h,p,ph,gas)
    return max_error


def table(stage):
    df=pd.concat([pd.read_csv(HERE/f"{stage}_phase_{h}.csv") for h in IDS],ignore_index=True)
    expected=sorted((*FIRST,*(EXTRA if stage=="expanded" else ()),np.inf))
    np.testing.assert_array_equal(sorted(df.period.unique()),expected)
    assert len(df)==len(IDS)*len(expected)*2*4 and not df.duplicated(["heat","period","gas","phase_fraction"]).any()
    max_phase_mae_error=verify_phase_scores(stage,df)
    heat=df.groupby(["heat","period","gas"],as_index=False).mean(numeric_only=True)
    heat["scheduled_read_fraction"]=heat.scheduled_reads/heat.primary_rows
    heat["update_fraction"]=heat.valid_updates/heat.primary_rows
    heat.drop(columns=["phase_fraction"]).to_csv(PUBLISHED/f"{stage}_by_heat.csv",index=False)
    rows=[]
    for gas in GASES:
        group=heat[heat.gas==gas]
        scores=group.pivot(index="heat",columns="period",values="mae")
        baseline=scores[.5]
        by_p=group.groupby("period")
        reads=by_p.scheduled_reads.sum()
        feedback=by_p.valid_updates.sum()
        for p,col in scores.items():
            growth=100*(col.mean()/baseline.mean()-1)
            within=int((col<=1.1*baseline+1e-12).sum())
            rows.append(dict(gas=gas,period=p,mae=col.mean(),increase_pct=growth,within=within,
                qualifies=growth<=10+1e-12 and within>=8,
                scheduled_reads_total_phase_mean=reads[p],valid_updates_total_phase_mean=feedback[p],
                scheduled_read_reduction_pct=100*(1-reads[p]/reads[.5]),
                mean_heat_read_fraction=by_p.scheduled_read_fraction.mean()[p]))
    data=pd.DataFrame(rows)
    joint=data.pivot(index="period",columns="gas",values="qualifies").sort_index()
    recommendation=prefix(joint.index,joint.to_numpy())
    data["joint_prefix_seconds"]=recommendation
    data.to_csv(PUBLISHED/f"{stage}_table.csv",index=False)
    configs=[]
    for h in IDS:
        fit=json.loads((HERE/f"{stage}_fit_{h}.json").read_text(encoding="utf8"))
        for pi,p in enumerate(fit["periods"]):
            for g,gas in enumerate(GASES):
                first,second,epsilon,ou=fit["params"][pi][g]
                configs.append(dict(heat=h,period=p,gas=gas,family=fit["winners"][pi][g],
                      shared_T=fit["shared_exp"][g][0],shared_D=fit["shared_exp"][g][1],
                      T=first if not ou else None,D=first if ou else second,q=second if ou else None,
                      epsilon=epsilon))
    pd.DataFrame(configs).to_csv(PUBLISHED/f"{stage}_parameters.csv",index=False)
    scored=int(heat[(heat.period==.5)&(heat.gas=="CO2")].scored.sum())
    assert scored==12538
    dump(PUBLISHED/f"{stage}_result.json",dict(joint_prefix_seconds=recommendation,scored=scored,off_exact_folds=len(IDS),
        independent_cpu_checked_phase_gas_cells=len(df),max_phase_mae_error=max_phase_mae_error,
        hardware=torch.cuda.get_device_name(),precision="float64"))
    return recommendation


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",action="store_true")
    parser.add_argument("--stage",choices=["initial","expanded"])
    parser.add_argument("--heats",type=int,nargs="+",default=list(IDS))
    parser.add_argument("--resume",action="store_true",help="Reuse completed heat files for this stage.")
    args=parser.parse_args()
    HERE.mkdir(parents=True,exist_ok=True)
    PUBLISHED.mkdir(parents=True,exist_ok=True)
    kernel=Kernel()
    if args.baseline:
        baseline(kernel)
        rule_tests()
        cpu_gpu_check(kernel)
        scheduled_counts()
        print("Legacy table and schedule checks passed",flush=True)
    if args.stage:
        assert (PUBLISHED/"baseline.json").exists() and (PUBLISHED/"parity.json").exists(),"Run --baseline first"
        periods=FIRST
        if args.stage=="expanded":
            info=json.loads((PUBLISHED/"initial_result.json").read_text())
            assert info["joint_prefix_seconds"]!=.5,"Conditional grid expansion was not triggered"
            periods=tuple(sorted((*FIRST,*EXTRA)))
        with np.load(RESULTS/"models/frames_mode_b.npz") as a:
            for h in args.heats:
                assert h in IDS
                if args.resume and (HERE/f"{args.stage}_phase_{h}.csv").exists():
                    continue
                start=time.perf_counter()
                evaluate_fold(kernel,h,periods,a,args.stage)
                print(f"{args.stage} heat {h} completed in {time.perf_counter()-start:.1f}s",flush=True)
        if all((HERE/f"{args.stage}_phase_{h}.csv").exists() for h in IDS):
            print("Joint prefix (s)",table(args.stage),flush=True)


if __name__=="__main__":
    main()
