"""Check source claims about oxygen plateaus, process jumps and candidate hot pixels.

Use --source for an extracted source directory or omit it for the official archive.
The oxygen increments describe the observed series. They do not establish elapsed time.
"""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare import corrected_first, ARCHIVE, read_sheet


def dark_channel_stats(x, w, selected_wave):
    j = int(np.argmin(abs(w-selected_wave)))
    # Whole-frame medians reduce the influence of isolated high readings on darkness.
    frame_level = np.median(x, axis=1)
    dark = frame_level <= np.quantile(frame_level, .10)
    centers = x[dark,1:-1]
    left, right = x[dark,:-2], x[dark,2:]
    f = ((w[1:-1]-w[:-2])/(w[2:]-w[:-2]))[None,:]
    residual = centers-(left+f*(right-left))
    agg = np.median(residual,axis=0)
    residual_point = residual[:,j-1]
    frac = (w[j]-w[j-1])/(w[j+1]-w[j-1])
    continuum = (1-frac)*x[:,j-1]+frac*x[:,j+1]
    entire_residual = x[:,j]-continuum
    unclipped = x[:,j] < 65535
    return dict(cited_wave_nm=selected_wave, actual_wave_nm=w[j], channel_one_based=j+1,
                n_dark=int(dark.sum()), dark_median_value=float(np.median(centers[:,j-1])),
                dark_median_local_excess=float(agg[j-1]),
                dark_frac_above_both_adjacent=float(np.mean(centers[:,j-1] > np.maximum(left[:,j-1],right[:,j-1]))),
                dark_excess_rank_of_2045=int(1+(agg>agg[j-1]).sum()),
                dark_local_excess_q10=float(np.quantile(residual_point,.1)),
                dark_local_excess_q90=float(np.quantile(residual_point,.9)),
                dark_top_local_excess_nm=float(w[1+np.argmax(agg)]),
                corr_local_excess_vs_continuum=float(np.corrcoef(continuum[unclipped],entire_residual[unclipped])[0,1]),
                whole_matrix_relative_L1_pct_if_channel_interpolated=100*float(np.sum(abs(entire_residual)))/float(x.sum()))


def investigate(folder):
    rows = []
    boundaries = []
    for heat in range(1, 11):
        if heat == 1:
            src = corrected_first()
        else:
            src, = folder.rglob(f"Attachment {heat}. Heat No. *.xlsb")
        book, head = read_sheet(src)
        x = book[1:]
        x = x[np.isfinite(x[:,0])]
        w = book[0,1:2048]
        v, co2, co = x[:,-3:].T
        seq = x[:,0].astype(int)
        assert np.array_equal(seq,np.arange(1,len(x)+1))
        assert np.isfinite(x).all()
        step = np.diff(v)
        change = np.flatnonzero(step!=0)
        runs = np.diff(np.r_[0,change+1,len(x)])
        positives = step[step>0]
        body = dict(heat=heat,frames=len(x),nominal_end_s=(len(x)-1)/2,
                    oxygen_first=v[0],oxygen_last=v[-1],
                    positive_oxygen_steps=len(positives),negative_oxygen_steps=int((step<0).sum()),
                    unchanged_steps=int((step==0).sum()), runs_1=int((runs==1).sum()),
                    runs_2=int((runs==2).sum()),runs_ge3=int((runs>=3).sum()),
                    median_positive_step=float(np.median(positives)),
                    max_positive_step=float(positives.max()),co2_nonzero=int((co2!=0).sum()),
                    co_nonzero=int((co!=0).sum()))
        claimed = {5:753,7:1436}.get(heat)
        if claimed:
            end = claimed-1
            for i in range(end-3,end+4):
                boundaries.append(dict(heat=heat,seq=seq[i],relative_s=(seq[i]-1)/2,
                                       oxygen=v[i],oxygen_step=v[i]-v[i-1],co2=co2[i],co=co[i],
                                       median_intensity=np.median(x[i,1:2048])))
        body.update(dark_channel_stats(x[:,1:2048],w,835.89 if heat<=4 else 383.29))
        rows.append(body)
    for filename, records in (("clock_pixel_audit.csv",rows),("oxygen_discontinuities.csv",boundaries)):
        with (HERE/filename).open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ARCHIVE)
    source=parser.parse_args().source.resolve()
    if source.is_dir():
        investigate(source)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            args=(["7z","x",str(source),"-o"+tmp,"-y","-bso0"] if shutil.which("7z")
                  else ["tar","-xf",str(source),"-C",tmp])
            subprocess.run(args,check=True)
            investigate(Path(tmp))
