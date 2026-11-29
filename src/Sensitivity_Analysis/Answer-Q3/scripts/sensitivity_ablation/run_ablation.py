"""Frozen no-probe replay and strictly nested oxygen-only residual control."""
import json
from time import perf_counter
from prepare import CACHE, WORK, RESULTS, prepare, b, c, np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits


CAPS = np.linspace(0., 1., len(b.SHRINK))
SCORE_KEYS = ('measured', 'early', 'middle', 'late')
b.CACHE = CACHE


def gpu_kernel(x, y, w, test, grid):
    """Identical weighted RBF kernel and median bandwidth, float64 CUDA solve."""
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float64, device='cuda')
    x, y, w, test = map(tensor, (x, y, w, test))
    mean = (w[:, None]*x).sum(0)/w.sum()
    sd = ((w[:, None]*(x-mean).square()).sum(0)/w.sum()).sqrt().clamp_min(1e-8)
    x, test = (x-mean)/sd, (test-mean)/sd
    sample = x[np.linspace(0,len(x)-1,min(512,len(x)),dtype=int)]
    pairs = torch.pdist(sample).square()
    positive = pairs[pairs>0]
    band = torch.quantile(positive,.5) if len(positive) else 1.
    # Direct differences preserve zero distance between duplicates.
    def sqdist(a, z):
        return torch.cdist(a,z,compute_mode='donot_use_mm_for_euclid_dist').square()
    train, cross = sqdist(x,x), sqdist(test,x)
    root = w.sqrt()
    out = {}
    for scale in dict.fromkeys(s for s,a in grid):
        gram = torch.exp((-scale/band)*train)*root[:,None]*root
        val = torch.exp((-scale/band)*cross)*root
        for s,alpha in grid:
            if scale != s:
                continue
            mat = gram.clone()
            mat.diagonal().add_(alpha)
            coef = torch.cholesky_solve(root[:,None]*y,torch.linalg.cholesky(mat))
            out[s,alpha] = (val@coef).cpu().numpy()
    return out


def bench(f):
    ids, val = f.train[:-1], f.train[-1]
    x,y,w = f.data(ids,6,f.oxy,f.y,True)
    rows=np.linspace(0,len(x)-1,256,dtype=int)
    x,y,w = x[rows],y[rows],w[rows]
    test = f.oxy[val][:128]
    gpu_kernel(x[:32],y[:32],w[:32],test[:4],[(1.,1.)])
    start=perf_counter()
    ref=b.Kernel(x,w,test).predict(y)
    cpu_s=perf_counter()-start
    start=perf_counter()
    trial=gpu_kernel(x,y,w,test,b.KERNEL)
    cuda_s=perf_counter()-start
    deviation=max(float(abs(trial[k]-ref[k]).max()) for k in ref)
    assert deviation<1e-9, deviation
    return dict(device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                train_points=len(x),test_points=len(test),grid=len(ref),max_abs=deviation,
                cpu_seconds=cpu_s,cuda_seconds=cuda_s)


def residual_bank(f, ids, val, features, families):
    resid=f.residual_targets(ids)
    x,y,w=f.data(ids,2,features,resid)
    test=features[val]
    out={}
    for key in families:
        if key[0]=='ridge':
            out[key]=b.ridge(x,y,w,key[1]).predict(test)
    groups=dict.fromkeys(k[1:4] for k in families if k[0]=='hgb')
    for depth,leaf,l2 in groups:
        iters=[k[4] for k in families if k[:4]==('hgb',depth,leaf,l2)]
        for g in range(2):
            est=b.regressor(depth,leaf,l2,max(iters)).fit(x,y[:,g],sample_weight=w)
            for it,p in enumerate(est.staged_predict(test),1):
                if it in iters:
                    key=('hgb',depth,leaf,l2,it)
                    if key not in out:
                        out[key]=np.empty((len(test),2))
                    out[key][:,g]=p
    grid=[k[1:] for k in families if k[0]=='rbf']
    if grid:
        x,y,w=f.data(ids,6,features,resid,True)
        out.update({('rbf',*k):v for k,v in gpu_kernel(x,y,w,test,grid).items()})
    return out


def read_frozen(f):
    rows=[]
    preds={}
    h=f.h
    for name,kind,field in [('Full B','b','stage4_final_b_soft'),('A (reference)','a','stage4_mode_a_soft')]:
        with np.load(b.OUT/f'frames_mode_{kind}.npz') as model:
            prefix=f'h{h:02}_'
            for identity in ('sequence','dest','inside','match','segment'):
                np.testing.assert_array_equal(model[prefix+identity], f.t[h][identity])
            pred=model[prefix+field]
        scores=c.score_predictions(pred,f.t[h])
        for g,gas in enumerate(c.GASES):
            target=PUBLISHED.loc[('Mode '+kind.upper(),h,gas),'measured_mae']
            diff=abs(scores['measured_mae'][g]-target)
            if diff>1e-10:
                raise ValueError(f'Frozen {kind} heat={h} gas={gas}: recorded {target}, replay {scores["measured_mae"][g]}')
            rows.append(dict(model=name,heat=h,gas=gas,frozen=target,replay=scores['measured_mae'][g],absolute_error=diff))
        preds[name]=pred
    return rows,preds


PUBLISHED=pd.read_csv(c.PROJECT/'results/q3_final_by_heat.csv').query('period == inf and not shutoff').set_index(['condition','heat','gas'])


def run_heat(h):
    start=perf_counter()
    f=b.ModeB(h)
    _,preds=read_frozen(f)
    metrics=[]
    opt_base={i:x[:,:14] for i,x in f.oxy.items()}
    loss=[]
    for v in f.train:
        ids=b.without(f.train,v)
        base=f.stage1.predict(ids,v)[0]
        bank=residual_bank(f,ids,v,f.oxy,b.FAMILIES)
        r=f.t[v]['measured_mask']
        truth=f.t[v]['measured_gas'][r]
        loss.append(np.stack([np.abs(np.maximum(0.,base[r]+CAPS[:,None,None]*bank[key][r])-truth).mean(axis=1)
                              for key in b.FAMILIES]))
    cv=np.mean(loss,axis=0)
    selection=[np.unravel_index(cv[:,:,g].argmin(),cv.shape[:2]) for g in range(2)]
    keys=[b.FAMILIES[j] for j,a in selection]
    caps=[float(CAPS[a]) for j,a in selection]
    needed=list(dict.fromkeys(keys))
    # As in the full B feature upgrade, compare one alternate representation with
    # learner and shrinkage fixed. No held-out gas value is used for selection.
    alternate=[]
    for v in f.train:
        ids=b.without(f.train,v)
        base=f.stage1.predict(ids,v)[0]
        bank=residual_bank(f,ids,v,opt_base,needed)
        pred=np.maximum(0.,base+np.column_stack([caps[g]*bank[k][:,g] for g,k in enumerate(keys)]))
        alternate.append(f.loss(v,pred))
    alt_cv=np.mean(alternate,axis=0)
    anchor_cv=np.array([cv[j,a,g] for g,(j,a) in enumerate(selection)])
    reduce=alt_cv<anchor_cv
    base,oxygen_choice=f.stage1.predict(f.train,h)
    saved=json.loads((b.OUT/'mode_b_selected.json').read_text())[str(h)][str(h)]
    assert json.loads(json.dumps(oxygen_choice)) == saved['oxygen']
    preds['Oxygen first layer']=np.maximum(0.,base)
    controlled=base.copy()
    for reduced in (False,True):
        active=[g for g in range(2) if reduce[g]==reduced]
        if active:
            bank=residual_bank(f,f.train,h,opt_base if reduced else f.oxy,list(dict.fromkeys(keys[g] for g in active)))
            for g in active:
                controlled[:,g]+=caps[g]*bank[keys[g]][:,g]
    preds['Oxygen with oxygen residual']=np.maximum(0.,controlled)
    for name,pred in preds.items():
        stats=c.score_predictions(pred,f.t[h])
        for g,gas in enumerate(c.GASES):
            metrics.append(dict(heat=h,gas=gas,model=name,**{k+'_mae':stats[k+'_mae'][g] for k in SCORE_KEYS},
                                **{k+'_n':stats[k+'_n'] for k in SCORE_KEYS}))
    pd.DataFrame(metrics).to_csv(WORK/f'fold_{h:02}.csv',index=False)
    selection=dict(heat=h,train=f.train,oxygen=oxygen_choice,learner=keys,cap=caps,
                   volume_only=reduce.tolist(),cv16=anchor_cv.tolist(),cv14=alt_cv.tolist())
    (WORK/f'choice_{h:02}.json').write_text(json.dumps(selection,indent=2))
    for method in (f.stage1.fits,f.stage1.losses,f.stage1.select):
        method.cache_clear()
    print(f'Completed held-out heat {h} in {perf_counter()-start:.1f} s',flush=True)


def summarize():
    rows=pd.concat([pd.read_csv(WORK/f'fold_{h:02}.csv') for h in c.IDS],ignore_index=True)
    assert len(rows)==80 and not rows.duplicated(['model','gas','heat']).any()
    rows.to_csv(RESULTS/'by_heat.csv',index=False)
    summary=rows.groupby(['model','gas'])[[k+'_mae' for k in SCORE_KEYS]].mean()
    summary.to_csv(RESULTS/'summary.csv')
    effects=[]
    for (gas,),group in rows.groupby(['gas']):
        for k in SCORE_KEYS:
            rates=group.pivot(index='heat',columns='model',values=k+'_mae')
            control,full=rates['Oxygen with oxygen residual'],rates['Full B']
            effects.append(dict(gas=gas,stage=k,control_mae=control.mean(),full_mae=full.mean(),
                                reduction_pct=100*(1-full.mean()/control.mean()),wins=(full<control).sum(),
                                n_heats=len(rates),n_rows=group[group.model=='Full B'][k+'_n'].sum()))
    pd.DataFrame(effects).to_csv(RESULTS/'effects.csv',index=False)
    selected=[json.loads((WORK/f'choice_{h:02}.json').read_text()) for h in c.IDS]
    (RESULTS/'selected.json').write_text(json.dumps(selected,indent=2))
    print(summary,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        # Start each run from the ten workbooks. The frozen-config refit includes
        # a frame-level comparison, which also catches HGB version drift.
        prepare()
        checks=[]
        for h in c.IDS:
            checks.extend(read_frozen(b.ModeB(h))[0])
        pd.DataFrame(checks).to_csv(RESULTS/'baseline.csv',index=False)
        print('Validated all 20 frozen B and all 20 A MAEs.',flush=True)
        from refit_full_b import run as refit_full_b
        refit_full_b()
        report=bench(b.ModeB(1))
        (RESULTS/'cuda_benchmark.json').write_text(json.dumps(report,indent=2))
        print(report,flush=True)
        for h in c.IDS:
            run_heat(h)
        summarize()
