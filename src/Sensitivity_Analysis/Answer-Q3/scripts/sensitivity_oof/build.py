"""Recover B soft streams under nested heat splits from the archived model code."""
import argparse
import json
import os
import sys
from itertools import combinations
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[4]
HERE = ROOT / "Answer-Q3/scratch/inner_streams"
CACHE = HERE / "cache"
SHARED = HERE.parent / "ablation" / "cache"
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["Q3_TRAINING_CACHE"] = str(SHARED)
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "sensitivity_ablation"), str(ROOT / "Answer-Q3/scripts"),
                str(ROOT / "Answer-Q1/src/Q1/scripts")]
import prepare
import numpy as np
import fusion_q3 as b
import spectrum_q3 as a
from causal_q3 import CausalSpectralProjector
from threadpoolctl import threadpool_limits
from hgb_bins import enable

enable()

a.CACHE = CACHE
a.QDIR = CACHE / "projectors"
SRC = ROOT / "Answer-Q3/results/models"


def batch_project(model, raw, torch):
    """FP64 CUDA normal equations for ordinary frames. Censored frames use the exact archived solver."""
    use, matrix = model.native[raw["group"]]
    inp = raw["frames"][:, use].astype(float)
    valid = np.isfinite(inp).all(axis=1) & (inp < 65535.).all(axis=1)
    result = np.empty((len(inp), len(model.score_sd)))
    def gpu(x):
        return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64, device="cuda")
    mean = gpu(matrix[:, 0])
    basis = gpu(matrix[:, 1:] * model.score_sd)
    rank = len(model.score_sd)
    left, right = np.triu_indices(rank)
    products = (basis[:, left] * basis[:, right]).contiguous()
    ordinary = np.flatnonzero(valid)
    for start in range(0, len(ordinary), 256):
        rows = ordinary[start:start+256]
        y = gpu(inp[rows])
        variance = model.noise[0]**2 + model.noise[1]*y.clamp_min(0.)
        sigma = (variance + (.006*y)**2).sqrt()
        weights = torch.ones_like(y)
        for stage in range(3):
            if stage:
                z = ((y-mean - scores @ basis.T) / sigma).abs()
                weights = (1.8/z.clamp_min(1e-12)).clamp_max(1.) if stage == 1 else (1-(z.clamp_max(5.5)/5.5)**2)**2
            w = weights / variance
            upper = (w @ products).cpu().numpy()
            gram = np.empty((len(rows),rank,rank))
            gram[:,left,right] = gram[:,right,left] = upper
            eig, vec = np.linalg.eigh(gram)
            limit2 = np.maximum(1., 1.e-4*np.maximum(eig[:,-1:],0.))
            prior = 1. + np.maximum(0.,limit2-eig)
            lhs = gram + (vec*prior[:,None,:]) @ vec.transpose(0,2,1)
            rhs = ((w*(y-mean)) @ basis).cpu().numpy()
            coef = np.linalg.solve(lhs,rhs[:,:,None])[:,:,0]
            scores = gpu(coef)
        result[rows] = coef*model.score_sd
    for k in np.flatnonzero(~valid):
        result[k] = model.transform_frame(raw["frames"][k],raw["wl"],raw["group"])[0]
    return result


def project(outer_only):
    import torch
    raw = prepare.load_raw()
    a.QDIR.mkdir(parents=True,exist_ok=True)
    if not (CACHE/"cleaned.npz").exists():
        b.s3.save_npz(CACHE/"cleaned.npz", {str(i):a.clean_native_batch(r["frames"],r["wl"],r["group"]) for i,r in raw.items()})
    heats = {i:SimpleNamespace(att_idx=i,heat_no=r["group"],sequence=r["sequence"],
                                wavelengths=r["wl"],intensity=r["frames"],provenance={"source_sha256":str(i)}) for i,r in raw.items()}
    outer = json.loads((SRC/"mode_b_selected.json").read_text())
    sample_cache = {}
    tested = False
    for h in b.IDS:
        folds = b.without(b.IDS,h)
        candidates = [folds] if outer_only else [*combinations(folds,7),*combinations(folds,8)]
        bonus = outer[str(h)][str(h)]["stage4_1b_plus_4_2e"]
        if outer_only and not (bonus["features"][-1] and any(bonus["adopted"])):
            continue
        for ids in candidates:
            path = a.QDIR/(a.subset_key(ids)+".npz")
            if path.exists():
                continue
            model = CausalSpectralProjector().fit([heats[i] for i in ids],sample_cache=sample_cache)
            if not tested:
                sample = dict(raw[5],frames=raw[5]["frames"][::19])
                start=perf_counter()
                expected=np.stack([model.transform_frame(row,sample["wl"],sample["group"])[0] for row in sample["frames"]])
                cpu=perf_counter()-start
                batch_project(model,sample,torch)
                start=perf_counter()
                got=batch_project(model,sample,torch)
                cuda=perf_counter()-start
                np.testing.assert_allclose(got,expected,atol=1e-6,rtol=1e-9)
                print(dict(device=torch.cuda.get_device_name(), cpu_s=cpu,cuda_s=cuda,
                           frames=len(got),max_abs=float(abs(got-expected).max())),flush=True)
                tested=True
            b.s3.save_npz(path,{str(i):batch_project(model,r,torch) for i,r in raw.items()})
            print("Projector",ids,flush=True)


def prediction(f, features, ids, v, choices, recipe):
    families=tuple(dict.fromkeys(k for k,(_,cap) in choices if cap))
    if not families:
        return np.maximum(0.,f.stage1.predict(ids,v)[0])
    representation = features.representation(ids, recipe)
    entry = dict(f.fit_bank(ids, (v,), families, features=representation))[v]
    predictions = []
    for gas, (family, (gate, cap)) in enumerate(choices):
        value = entry["base"][:, gas]
        if cap:
            weight = entry["gate"] if gate == "brightness" else 1.0
            value = value + cap * weight * entry["signed"][family][:, gas]
        predictions.append(np.maximum(0., value))
    return np.column_stack(predictions)


def outer_check(h):
    row=json.loads((SRC/"mode_b_selected.json").read_text())[str(h)][str(h)]
    bonus=row["stage4_1b_plus_4_2e"]
    f=b.ModeB(h)
    features=a.Features(f)
    choices=a.decode_choice(row["residual"])
    anchor=prediction(f,features,f.train,h,choices,a.ANCHOR)
    plus=prediction(f,features,f.train,h,choices,tuple(bonus["features"])) if any(bonus["adopted"]) else anchor
    pred=np.where(bonus["adopted"],plus,anchor)
    with np.load(SRC/"frames_mode_b.npz") as z:
        expected=z[f"h{h:02}_stage4_final_b_soft"]
    t=f.t[h]; keep=t["measured_mask"]; truth=t["measured_gas"][keep]
    frozen=abs(expected[keep]-truth).mean(axis=0)
    refit=abs(pred[keep]-truth).mean(axis=0)
    print("Outer refit",h,"MAE",refit,"archived",frozen,"max frame deviation",abs(pred-expected).max(),flush=True)
    for method in (f.stage1.fits,f.stage1.losses,f.stage1.select): method.cache_clear()
    return dict(heat=h,refit=refit.tolist(),frozen=frozen.tolist(),max_frame_difference=float(abs(pred-expected).max()))


def inner(h):
    outpath=CACHE/f"b_oof_{h}.npz"
    if outpath.exists(): return
    f=b.ModeB(h)
    bankpath=CACHE/f"residual_choices_{h}.json"
    if not bankpath.exists():
        for ids in combinations(f.train,7):
            scores_file=CACHE/f"loss_{h}_{a.subset_key(ids)}.npz"
            if not scores_file.exists():
                losses={str(v):f.loss_bank(entry,v) for v,entry in f.fit_bank(ids,b.without(f.train,*ids))}
                b.s3.save_npz(scores_file,losses)
            with np.load(scores_file) as z:
                for key in z.files: f.matrix[ids,int(key)]=z[key]
        b.dump(bankpath,{str(v):f.choose(b.without(f.train,v)) for v in f.train})
    bank=json.loads(bankpath.read_text())
    af=a.ModeA(h)
    output={}
    for v in f.train:
        path=CACHE/f"stream_{h}_{v}.npz"
        if not path.exists():
            ids=b.without(f.train,v)
            choice=a.decode_choice(bank[str(v)])
            for subset in [ids,*combinations(ids,len(ids)-1)]:
                if not (a.QDIR/(a.subset_key(subset)+".npz")).exists():
                    raise FileNotFoundError(f"Run inner-project before fitting {subset}.")
            recipe=af.feature_selection(ids)
            def pred(train,test,rep):
                return prediction(f,af.features4,train,test,choice,rep)
            base=pred(ids,v,a.ANCHOR)
            take=np.zeros(2,dtype=bool)
            if any(recipe) and any(shrink[1] for _,shrink in choice):
                scores=[]
                for rep in (a.ANCHOR,recipe):
                    scores.append(np.mean([f.loss(i,pred(b.without(ids,i),i,rep)) for i in ids],axis=0))
                take=scores[1]<scores[0]
            soft=np.where(take,pred(ids,v,recipe),base) if any(take) else base
            t=f.t[v]; rows=t["measured_mask"]; p=f"h{h:02}_v{v:02}_"
            b.s3.save_npz(path,{p+"BC_final_soft":soft,p+"match":t["match"][rows],
                                 p+"sequence":t["sequence"][rows],p+"train":np.array(ids)})
        with np.load(path) as z: output.update({key:z[key] for key in z.files})
    b.s3.save_npz(outpath,output)
    print("Saved nine inner streams for fold",h,flush=True)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("outer-project","inner-project","baseline","inner"))
    ap.add_argument("--heats",type=int,nargs="+",default=b.IDS)
    args=ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        if args.stage.endswith("project"):
            project(args.stage=="outer-project")
        elif args.stage=="baseline":
            rows=[]
            for h in args.heats:
                rows.append(outer_check(h))
                b.dump(CACHE/"outer_refit_check.json",rows)
                np.testing.assert_allclose(rows[-1]["refit"],rows[-1]["frozen"],rtol=0,atol=1e-8)
                assert rows[-1]["max_frame_difference"] <= 1e-8, f"Frozen B frame mismatch in heat {h}."
        else:
            checks = json.loads((CACHE/"outer_refit_check.json").read_text())
            if {r["heat"] for r in checks} != set(b.IDS) or any(
                    not np.allclose(r["refit"], r["frozen"], rtol=0, atol=1e-8) for r in checks):
                raise RuntimeError("Run baseline for all ten heats before rebuilding inner streams.")
            for h in args.heats: inner(h)
