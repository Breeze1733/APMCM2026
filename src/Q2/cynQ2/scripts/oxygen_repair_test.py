"""Local counter reversal repair and a paired benchmark against the original spike filter."""
from argparse import ArgumentParser
import numpy as np
import pandas as pd


from counter_repair import repair_counter_reversals


def frozen_spike_mask(y):
    """Exact oxygen-specific mask from signals.py before the reversal fallback."""
    steps = np.diff(y)
    steps = steps[np.isfinite(steps)&(np.abs(steps)>1e-7)]
    cutoff = 3*np.median(np.abs(steps)) if len(steps) else .01
    flag = ~np.isfinite(y) | (y < 0)
    for w in (1,2):
        left,right = y[:-w-1],y[w+1:]
        v = np.asarray([y[j:len(y)-w-1+j] for j in range(1,w+1)])
        above = np.min(v - np.maximum(left,right),axis=0)
        below = np.min(np.minimum(left,right) - v,axis=0)
        for k in np.flatnonzero(np.maximum(above,below)>cutoff) + 1:
            flag[k:k+w] = True
    return flag


def compare(heat, segment, y, amplitude, width, anchors):
    m = y.copy()
    truth = np.zeros(len(y),bool)
    for j,first in enumerate(anchors):
        m[first:first+width] += amplitude*(-1 if j%2 else 1)
        truth[first:first+width] = True
    original_mask = frozen_spike_mask(m)
    idx = np.arange(len(y))
    baseline = np.interp(idx,idx[~original_mask],m[~original_mask])
    rows=[]
    for name in ("original","local_reversal"):
        fixed, flagged = baseline, original_mask
        if name == "local_reversal":
            try:
                fixed, flagged = repair_counter_reversals(m, flagged)
            except ValueError:
                fixed, flagged = baseline, original_mask
        ok = np.all(np.diff(fixed)>=-1e-9)
        rows.append(dict(attachment=heat,segment=segment,amplitude=amplitude,width=width,method=name,
                         resolved=ok,n_true=truth.sum(),n_detected=(truth&flagged).sum() if ok else None,
                         n_extra=(~truth&flagged).sum() if ok else None,
                         abs_error_sum=np.abs(fixed[truth]-y[truth]).sum() if ok else None,
                         max_clean_change=np.max(np.abs(fixed[~truth]-y[~truth])) if ok else None,
                         min_diff=fixed.min() if len(fixed)==1 else np.diff(fixed).min()))
    return rows


def main():
    from signals import OUT, segment_key
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--independent",action="store_true",
                        help="Run the distinct seed, event positions and amplitudes; print scores.")
    args = parser.parse_args()
    data=pd.read_csv(OUT/"raw.csv")
    rng=np.random.default_rng(384127 if args.independent else 20261126)
    rows=[]
    for a,g in data.groupby("attachment"):
        for seg,d in g.groupby(segment_key(g)):
            y = d.oxygen_raw.to_numpy()
            rows.extend(compare(a,seg,y,0,0,[]))
            if seg != 1:
                continue
            if args.independent:
                for amplitude in (10.,15.,20.):
                    for w in (1,2):
                        anchors=np.arange(30,len(y)-40,49)
                        anchors+=rng.integers(-9,9,len(anchors))
                        rows.extend(compare(a,seg,y,amplitude,w,anchors))
                continue
            # Replay every RNG draw in signals.validate, including both gas channels.
            for channel in ("oxygen","co2","co"):
                for gap_width in (1,4,10):
                    rng.integers(0,10,size=len(np.arange(20,len(y)-28,36)))
                for amplitude in ((12.,30.) if channel=="oxygen" else (.25,1.,3.)):
                    for w in (1,2):
                        anchors=np.arange(24,len(y)-30,43)
                        anchors+=rng.integers(-5,6,size=len(anchors))
                        if channel=="oxygen":
                            rows.extend(compare(a,seg,y,amplitude,w,anchors))
    result=pd.DataFrame(rows)
    assert np.all(result.loc[result.amplitude.eq(0),"max_clean_change"] == 0)
    output = "oxygen_repair_new_seed.csv" if args.independent else "oxygen_repair_comparison.csv"
    result.to_csv(OUT/output,index=False)
    print(result.groupby(["method","amplitude"]).agg(cases=("resolved","size"),ok=("resolved","sum"),
              n=("n_true","sum"),correct=("n_detected","sum"),extra=("n_extra","sum"),
              error=("abs_error_sum","sum")).to_string())


if __name__=="__main__":
    main()
