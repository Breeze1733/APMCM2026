"""Independent replay of the exported correction list, grid coordinates, and a sample of off-grid values."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate import evaluate

HERE=Path(__file__).resolve().parent


def verify(raw_dir, product, repo):
    points=pd.read_csv(product/"results/modified_points.csv.gz",float_precision="round_trip")
    mapping=pd.read_csv(repo/"src/Q0/hyxQ0/results/q0_half_second_row_mapping.csv")
    rows=[]
    rng=np.random.default_rng(271127)
    for h in range(1,11):
        with np.load(raw_dir/f"heat{h:02d}.npz") as raw, np.load(product/"data"/f"surface{h:02d}.npz") as m:
            original=raw["intensity"]
            wave, repaired, mask, quality, flags=(m[k] for k in ("wavelength","intensity","mask","quality","flags"))
            assert np.array_equal(m["sequence"],raw["sequence"]) and np.array_equal(wave,raw["wavelength"])
            assert np.isfinite(repaired).all() and np.array_equal(original==65535,(quality&1)!=0)
            assert np.array_equal(flags!=0,mask) and not np.any(mask & (original==65535))
            changes=points[points.heat==h]
            rr,cc=np.nonzero(mask)
            assert np.array_equal(rr+1,changes.sequence) and np.array_equal(cc+1,changes.channel_1based)
            np.testing.assert_array_equal(flags[mask],changes.evidence_bits)
            replay=original.copy()
            replay[rr,cc]=changes.restored.to_numpy()
            np.testing.assert_array_equal(replay,repaired)
        for seg,table in mapping[mapping.attachment==h].groupby("segment_id"):
            path=product/"data"/f"grid{h:02d}_seg{seg}.npz"
            with np.load(path) as g:
                t,grid=g["t"],g["intensity"]
                ticks=table.tick.to_numpy()
                idx=table.sequence.to_numpy()-1
                np.testing.assert_array_equal(g["source_sequence"][ticks],idx+1)
                np.testing.assert_array_equal(grid[ticks],repaired[idx])
                empty=np.flatnonzero(g["source_sequence"]==0)
                hi=np.searchsorted(ticks,empty)
                u=(empty-ticks[hi-1])/(ticks[hi]-ticks[hi-1])
                pred=(1-u[:,None])*repaired[idx[hi-1]]+u[:,None]*repaired[idx[hi]]
                np.testing.assert_array_equal(grid[empty],pred.astype(grid.dtype))
                i=rng.integers(len(t)-1,size=1000);j=rng.integers(len(wave)-1,size=1000)
                mid=evaluate(path,(t[i]+t[i+1])/2,(wave[j]+wave[j+1])/2)
                expected=sum(grid[i+di,j+dj].astype(float) for di in (0,1) for dj in (0,1))/4
                np.testing.assert_allclose(mid,expected,atol=1e-7,rtol=1e-11)
                rows.append(dict(heat=h,segment=seg,measured=len(idx),empty=len(empty),changed=mask[idx].sum(),
                                 max_midpoint_abs_diff=float(np.max(abs(mid-expected)))))
    pd.DataFrame(rows).to_csv(product/"results/replay_check.csv",index=False)
    print("Verified all measured nodes, every missing-slot estimate, and 12,000 paired queries.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--product",type=Path,default=HERE)
    a=parser.parse_args()
    verify(a.raw,a.product,a.repo)
