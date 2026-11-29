"""Compare the released Q1 repair and two simple controls on identical hidden readings."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[2]
sys.path.insert(0, str(PROJECT / "scripts"))
from reconstruct import repair
from rank_repair import fit_block_bases, apply_block_repair


def main():
    per_window = []
    all_errors = {}
    for heat in range(1, 11):
        with np.load(PROJECT / "data" / f"heat{heat:02}.npz") as d:
            x, t, w = (d[k] for k in ("intensity", "t", "wavelength"))
        with np.load(PROJECT / "data" / f"surface{heat:02}.npz") as s:
            original_flags = s["mask"]
        centers = [round((len(t)-1)*f) for f in (.26,.60)]
        # Fixed model from the published package. No test rows enter the spectral basis.
        exclude = original_flags.copy()
        for c in centers:
            exclude[c-18:c+19] = True
        basis = fit_block_bases(x, exclude)
        for k,c in enumerate(centers):
            sl = slice(c-10,c+11)
            y = x[sl].copy()
            rng = np.random.default_rng([342716,heat,k])
            eligible = (~original_flags[sl]) & (y < 65535) & (y >= 0)
            # Hide 10% throughout the window; only interior positions are scored.
            hidden = (rng.random(y.shape) < .10) & eligible
            score = hidden.copy()
            score[:5] = False
            score[-5:] = False
            score[:,:4] = False
            score[:,-4:] = False
            mask = hidden | original_flags[sl]
            observed = y.copy()
            observed[mask] = np.nan
            simple = repair(t[sl], w, observed, mask, baseline=True)
            local = repair(t[sl], w, observed, mask)
            final, _ = apply_block_repair(observed, mask, local, basis, start_row=sl.start)
            # Isolate the effect of full time-axis smoothing; not the full published post recipe.
            smooth = savgol_filter(simple,11,2,axis=0,mode="interp")
            for name,pred in (("wave_linear",simple),("linear_then_time_sg11",smooth),("released",final)):
                ref=y[score].astype(float)
                err=pred[score].astype(float)-ref
                relative=np.abs(err)/np.maximum(ref,1)*100
                all_errors.setdefault(name,[]).append((err,relative))
                per_window.append(dict(heat=heat,center_s=t[c],method=name,n=len(err),
                    mae=np.mean(np.abs(err)),rmse=np.sqrt(np.mean(err**2)),med_ape_pct=np.median(relative)))
    pd.DataFrame(per_window).to_csv(OUT/"hidden_windows.csv",index=False)
    totals=[]
    for name,parts in all_errors.items():
        e=np.concatenate([i[0] for i in parts]); rel=np.concatenate([i[1] for i in parts])
        totals.append(dict(method=name,n=len(e),mae=np.mean(abs(e)),rmse=np.sqrt(np.mean(e**2)),
                           med_ape_pct=np.median(rel)))
    result=pd.DataFrame(totals)
    result.to_csv(OUT/"hidden_summary.csv",index=False)
    print(result.to_string(index=False))


if __name__=="__main__":
    main()
