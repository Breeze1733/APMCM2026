"""Sensitivity counts on both calibration families and the most incomplete main segment."""
import argparse
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from model import fit_heat, POLICIES


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--raw",type=Path,required=True)
    args=parser.parse_args()
    q=pd.read_csv(args.repo/"src/Q0/hyxQ0/results/q0_half_second_row_mapping.csv")
    summary=[]
    for h in (1,5,6):
        group=q[q.attachment==h]
        with np.load(args.raw/f"heat{h:02d}.npz") as raw:
            x,w=raw["intensity"],raw["wavelength"]
        for option in POLICIES:
            out=fit_heat(x,w,group.grid_seconds.to_numpy(),group.segment_id.to_numpy(),args.repo,option)
            m=out["mask"]; z=out["nodes"]
            assert np.array_equal(z[~m],x[~m])
            summary.append(dict(heat=h,option=option,rank_cut=POLICIES[option][0],
                local_cut=POLICIES[option][1],repaired=m.sum(),
                median_abs_edit=np.median(abs(z[m]-x[m])),sat_edits=int(np.sum(m&(x==65535)))))
            print(h,option,m.sum(),flush=True)
    pd.DataFrame(summary).to_csv(OUT/"threshold_sensitivity.csv",index=False)


if __name__=="__main__":
    main()
