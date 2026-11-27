"""Expose the actual coordinates behind the peak-protection trade-off."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from validate_upgrade import peaks_and_gap

ROOT=Path(__file__).resolve().parents[1]


def run(inputs):
    points=pd.read_csv(ROOT/"results/modified_points.csv.gz")
    rows=[]
    for h in range(1,11):
        with np.load(inputs/f"heat{h:02d}.npz") as src, np.load(ROOT/"data"/f"surface{h:02d}.npz") as out:
            y,w=src["intensity"],src["wavelength"]
            z=out["intensity"]
            peaks,_=peaks_and_gap(y,out["t"],out["segment_id"])
            p=points[points.heat==h].copy()
            hit=peaks[p.sequence.to_numpy()-1,p.channel_1based.to_numpy()-1]
            rows.append(p[hit])
    review=pd.concat(rows,ignore_index=True)
    numbers=pd.read_csv(ROOT/"validation/enhanced_native.csv")
    assert len(review)==numbers.peak_flags.sum()
    review.to_csv(ROOT/"results/持续峰复核清单.csv",index=False,encoding="utf-8-sig")
    print(len(review))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,required=True)
    run(parser.parse_args().raw)
