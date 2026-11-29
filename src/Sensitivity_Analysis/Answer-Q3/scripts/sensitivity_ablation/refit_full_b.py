"""Refit the frozen outer B recipes from original optical and oxygen features.

For the four selected Q1 kernel recipes, project the exact sampled training
rows plus every test receipt; no other training row enters the residual fit.
"""
import json
import sys
from types import SimpleNamespace
from time import perf_counter
from pathlib import Path
from prepare import WORK, ROOT, RESULTS, CACHE, load_raw, b, c, np
import spectrum_q3 as a
import pandas as pd
from threadpoolctl import threadpool_limits

b.CACHE=CACHE
sys.path.insert(0,str(ROOT/'Answer-Q1/src/Q1/scripts'))
from causal_q3 import CausalSpectralProjector
QDIR=WORK/'partial_outer_projection'


def sampled_projection(f,raw,samples):
    h=f.h
    ids=f.train
    path=QDIR/(a.subset_key(ids)+'.npz')
    heats=[SimpleNamespace(att_idx=i,heat_no=raw[i]['group'],sequence=raw[i]['sequence'],
                           wavelengths=raw[i]['wl'],intensity=raw[i]['frames'],
                           provenance={'source_sha256':str(i)}) for i in ids]
    projector=CausalSpectralProjector().fit(heats,sample_cache=samples)
    scores={}
    for i in (*ids,h):
        stream=raw[i]
        rows=np.arange(len(stream['frames'])) if i==h else f.rows(i,6,True)
        arr=np.full((len(stream['frames']),16),np.nan)
        for k in rows:
            arr[k]=projector.transform_frame(stream['frames'][k],stream['wl'],stream['group'])[0]
        scores[str(i)]=arr
    b.s3.save_npz(path,scores)


def run():
    raw=load_raw()
    samples={}
    rows=[]
    sel=json.loads((b.OUT/'mode_b_selected.json').read_text())
    ref=pd.read_csv(c.PROJECT/'results/q3_final_by_heat.csv').query('condition == "Mode B" and period == inf and not shutoff').set_index(['heat','gas'])
    QDIR.mkdir(exist_ok=True)
    a.QDIR=QDIR
    with np.load(b.OUT/'frames_mode_b.npz') as frames:
        for h in c.IDS:
            tic=perf_counter()
            f=b.ModeB(h)
            chosen=sel[str(h)][str(h)]
            choices=a.decode_choice(chosen['residual'])
            bonus=chosen['stage4_1b_plus_4_2e']
            recipes=[tuple(bonus['features']) if t else a.ANCHOR for t in bonus['adopted']]
            features=a.Features.__new__(a.Features)
            features.f=f
            assert all(not r[0] for r in recipes)
            if any(r[3] for r in recipes):
                assert all(key[0]=='rbf' for (key,_),r in zip(choices,recipes) if r[3])
                sampled_projection(f,raw,samples)
            pred=np.zeros_like(f.y[h])
            for recipe in dict.fromkeys(recipes):
                x=features.representation(f.train,recipe)
                active=[g for g in range(2) if recipes[g]==recipe]
                wanted=list(dict.fromkeys(choices[g][0] for g in active))
                entry,=f.fit_bank(f.train,(h,),wanted,features=x)
                _,bank=entry
                for g in active:
                    key,(gate,cap)=choices[g]
                    gate=bank['gate'] if gate=='brightness' else 1.
                    pred[:,g]=np.maximum(0.,bank['base'][:,g]+cap*gate*bank['signed'][key][:,g])
            saved=frames[f'h{h:02}_stage4_final_b_soft']
            stats=c.score_predictions(pred,f.t[h])
            for g,gas in enumerate(c.GASES):
                actual=stats['measured_mae'][g]
                target=ref.loc[h,gas]['measured_mae']
                error=abs(pred[:,g]-saved[:,g]).max()
                rows.append(dict(heat=h,gas=gas,refit_mae=actual,saved_mae=target,
                                 mae_delta=actual-target,max_frame_delta=error))
                pd.DataFrame(rows).to_csv(RESULTS/'full_b_refit.csv',index=False)
                if abs(actual-target)>1e-8 or error>1e-7:
                    raise ValueError(f'First disagreement heat {h} gas {gas}: MAE {actual} vs {target}; frames {error}')
            for method in (f.stage1.fits,f.stage1.losses,f.stage1.select):
                method.cache_clear()
            print(f'Frozen config re-fit heat {h}: {perf_counter()-tic:.1f} s',flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
