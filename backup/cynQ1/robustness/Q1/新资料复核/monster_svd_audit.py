"""Independent reproduction of the raw-intensity SVD residual screen in screenshots 4-5.

Input: arrays produced by prepare.py and reconstruct.py. This screen labels residual
deviations from an estimated low-rank background, not ground-truth sensor failures.
"""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import binary_opening, maximum_filter1d
from scipy.special import ndtri


def persistent_peak(raw):
    """Current window's five-point local maxima, persistent over adjacent frames."""
    neighbours = np.maximum.reduce([raw[:, :-4], raw[:, 1:-3], raw[:, 3:-1], raw[:, 4:]])
    delta = raw[:, 2:-2] - neighbours
    ok = delta > 0
    hits = np.zeros(raw.shape, dtype=bool)
    hits[:, 2:-2] = (delta >= np.percentile(delta[ok], 95)) & (raw[:, 2:-2] < 65535)
    near = maximum_filter1d(hits,size=3,axis=1)
    hits[1:-1] &= near[:-2] & near[2:]
    hits[[0,-1]] = False
    return hits


def inspect(folder,h,review_sites=None):
    with np.load(folder/'data'/f"heat{h:02d}.npz") as raw:
        x = raw["intensity"].astype(float)
        w,t = raw["wavelength"], raw["t"]
    with np.load(folder/'data'/f"surface{h:02d}.npz") as published:
        spikes = published["mask"]; ceiling = published["ceiling"]
    eigen, temporal = eigh(x @ x.T, subset_by_index=(len(t)-12,len(t)-1),check_finite=False)
    eigen, temporal = eigen[::-1], temporal[:, ::-1]
    scores = temporal.T @ x
    total_energy = np.sum(x*x)
    for rank in range(2,13):
        residual = x - temporal[:, :rank] @ scores[:rank]
        centered = residual-residual.mean()
        energy = eigen[:rank].sum()/total_energy
        scale = np.sum(centered**2)
        rt = np.sum(centered[1:]*centered[:-1])/scale
        rw = np.sum(centered[:,1:]*centered[:,:-1])/scale
        if energy>=.99 and max(abs(rt),abs(rw))<=.30:
            break
    median=np.median(residual)
    sigma=1.4826*np.median(abs(residual-median))
    mask=abs(residual-median)>ndtri(1-.001/2)*sigma
    if review_sites is not None:
        for record in review_sites.get(h, []):
            i, j = int(record["seq"])-1, int(record["channel"])-1
            record["svd_residual_flag"] = bool(mask[i,j])
            record["priority_and_svd"] = record["outer_5x5"] == "True" and bool(mask[i,j])
    grouped=binary_opening(mask,structure=np.ones((1,3),bool))
    areas={}
    for k,lo,hi in (("strong",760,775),("blue",400,500)):
        sub=mask[:,(w>=lo)&(w<=hi)]
        areas[k+"_nodes"]=sub.size
        areas[k+"_marks"]=sub.sum()
    proxy=persistent_peak(x)
    return dict(heat=h,rank=rank,uncentered_energy_percent=100*energy,lag1_time=rt,lag1_wave=rw,
                mad_sigma=sigma,absolute_residual_cutoff=ndtri(1-.001/2)*sigma,n=x.size,
                mask_n=mask.sum(),mask_percent=100*mask.mean(),published_n=spikes.sum(),
                published_overlap=int((spikes & mask).sum()),ceiling_overlap=int((ceiling & mask).sum()),
                same_time_wavelength_run_ge3=int(grouped.sum()),**areas,
                persistent_all_heat_proxy=proxy.sum(),persistent_all_heat_proxy_overlap=int((mask&proxy).sum()),
                check_451s_359_906nm=(int(mask[np.argmin(abs(t-451)),np.argmin(abs(w-359.906))]) if h==6 else ""))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project",type=Path,required=True,help="B题第一问 directory")
    ap.add_argument("--out",type=Path,default=Path(__file__).with_name("monster_svd_audit.csv"))
    args=ap.parse_args()
    with Path(__file__).with_name("additions.csv").open(encoding="utf-8-sig",newline="") as handle:
        candidates=list(csv.DictReader(handle))
    grouped={h:[r for r in candidates if int(r["heat"])==h] for h in range(1,11)}
    rows=[inspect(args.project,h,grouped) for h in range(1,11)]
    with args.out.with_name("reviewed_candidates.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=candidates[0]); writer.writeheader();writer.writerows(candidates)
    with args.out.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(rows[5],flush=True);print("All heats:",sum(row["mask_n"] for row in rows))
