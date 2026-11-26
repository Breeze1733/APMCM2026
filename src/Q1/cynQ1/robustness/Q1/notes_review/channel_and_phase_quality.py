"""Persist observational quality annotations separately from the despiking and censoring masks."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
PROJECT=OUT.parents[2]
TRANSITIONS={5:753, 7:1436}  # First post-transition sequence; independently checked against process columns.


def main():
    summary=[]
    for h in range(1,11):
        label=f"{h:02d}"
        with np.load(PROJECT/"data"/f"heat{label}.npz") as d:
            raw,w,t,sequence=[d[key] for key in ("intensity","wavelength","t","sequence")]
            heat_id=str(d["heat_id"])
        with np.load(PROJECT/"data"/f"surface{label}.npz") as s:
            repaired,spikes=s["intensity"],s["mask"]
        target=835.89 if h<=4 else 383.29
        j=int(np.argmin(abs(w-target)))
        channel_mask=np.zeros(w.shape,bool)
        channel_mask[j]=True
        phase_line=TRANSITIONS.get(h,int(sequence[-1])+1)
        after=sequence>=phase_line
        time_median=np.median(raw,axis=1)
        darkness=time_median<=np.quantile(time_median,.10)
        weight=(w[j]-w[j-1])/(w[j+1]-w[j-1])
        residual=raw[:,j] - ((1-weight)*raw[:,j-1]+weight*raw[:,j+1])
        # The alternative line is a sensitivity scenario, not an estimate of the calibration.
        line=(1-weight)*repaired[:,j-1]+weight*repaired[:,j+1]
        area=np.trapezoid(repaired,x=w,axis=1)
        delta=(line-repaired[:,j])*(w[j+1]-w[j-1])*.5
        summary.append(dict(heat=h,heat_id=heat_id,channel_1based=j+1,wavelength_nm=w[j],dark_frames=darkness.sum(),
                    median_dark_excess=np.median(residual[darkness]),dark_fraction_above_both=np.mean(
                         raw[darkness,j]>np.maximum(raw[darkness,j-1],raw[darkness,j+1])),
                    isolated_spikes_in_channel=int(spikes[:,j].sum()),median_modified_band_area_abs_pct=
                         np.median(100*np.abs(delta)/area),max_modified_band_area_abs_pct=
                         np.max(100*np.abs(delta)/area),max_modified_channel_abs=float(np.max(np.abs(line-repaired[:,j]))),
                    post_transition_frames=int(after.sum()),transition_sequence=(phase_line if after.any() else None),
                    transition_time_s=float(t[after][0]) if after.any() else None))
        dest=OUT/f"quality{label}.npz"
        np.savez_compressed(dest,heat_id=heat_id,t=t,wavelength=w,sequence=sequence,
                            recurrent_channel=channel_mask,after_process_transition=after)
    pd.DataFrame(summary).to_csv(OUT/"quality_summary.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":
    main()
