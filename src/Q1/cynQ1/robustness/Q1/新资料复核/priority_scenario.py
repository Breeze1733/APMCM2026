"""Sensitivity only: refit after adding the intersecting review candidates to the published mask."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"
from pathlib import Path
import sys
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT/"scripts"))
from reconstruct import repair
from rank_repair import fit_block_bases,apply_block_repair


def main():
    rows=[]
    points=pd.read_csv(OUT/"reviewed_candidates.csv").query("priority_and_svd").copy()
    for h in range(1,11):
        with np.load(ROOT/"data"/f"heat{h:02d}.npz") as d:
            y,t,w=d["intensity"],d["t"],d["wavelength"]
        with np.load(ROOT/"data"/f"surface{h:02d}.npz") as d:
            primary,original_mask=d["intensity"],d["mask"]
        review=points[points.heat==h]
        added=(review.seq.to_numpy()-1,review.channel.to_numpy()-1)
        mask=original_mask.copy()
        mask[added]=True
        local=repair(t,w,y,mask)
        z,used=apply_block_repair(y,mask,local,fit_block_bases(y,mask))
        points.loc[review.index,"scenario_value"]=z[added]
        assert np.array_equal(y[~mask],z[~mask])
        assert np.array_equal(y[y==65535],z[y==65535])
        area=np.trapezoid(primary,x=w,axis=1)
        rel=100*abs(np.trapezoid(z-primary,x=w,axis=1))/area
        band=(w>=760)&(w<=775)
        # Node-identity in the band is a direct check, independent of any integration convention.
        rows.append(dict(heat=h,old=int(original_mask.sum()),extra=len(review),scenario=int(mask.sum()),
                         largest_frame_area_change_percent=float(rel.max()),
                         main_band_changed_nodes=int(np.sum(z[:,band]!=primary[:,band])),
                         largest_absolute_change=float(np.max(abs(z-primary)))))
    pd.DataFrame(rows).to_csv(OUT/"scenario_by_heat.csv",index=False)
    points.to_csv(OUT/"priority_points.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":
    main()
