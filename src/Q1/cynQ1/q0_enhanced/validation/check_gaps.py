"""Stress-test within-segment time interpolation on intervals that have actual known observations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def validate(mapping, raw_dir, output):
    records = []
    for h, heat in mapping.groupby("attachment"):
        with np.load(raw_dir / f"heat{h:02d}.npz") as raw:
            x = raw["intensity"]
            assert np.array_equal(raw["sequence"], heat.sequence)
        for segment, table in heat.groupby("segment_id"):
            ticks = table.tick.to_numpy()
            y = x[table.sequence.to_numpy()-1]
            for length in (1,3,7):
                # Endpoints, targets and intermediate steps must be on consecutive recorded ticks.
                starts = np.flatnonzero(ticks[length+1:] - ticks[:-(length+1)] == length+1)
                rng = np.random.default_rng([271124,h,segment,length])
                used = np.zeros(len(ticks), dtype=bool)
                cases = []
                for left in rng.permutation(starts):
                    right = left+length+1
                    if not used[left:right+1].any():
                        cases.append((left,right))
                        used[left:right+1] = True
                    if len(cases) == 16:
                        break
                n, abs_sum, sq_sum = 0,0.,0.
                for left,right in cases:
                    endpoints_ok = (y[left]<65535)&(y[right]<65535)
                    for i in range(left+1,right):
                        valid = endpoints_ok & (y[i]<65535)
                        u = (ticks[i]-ticks[left])/(ticks[right]-ticks[left])
                        pred = (1-u)*y[left,valid].astype(float)+u*y[right,valid]
                        e = pred-y[i,valid]
                        n += e.size
                        abs_sum += abs(e).sum()
                        sq_sum += e@e
                records.append(dict(heat=h,segment=segment,hidden_slots=length,bracket_seconds=(length+1)*.5,
                                    cases=len(cases),scored=n,sae=abs_sum,sse=sq_sum,
                                    mae=abs_sum/n if n else np.nan,rmse=np.sqrt(sq_sum/n) if n else np.nan))
    pd.DataFrame(records).to_csv(output,index=False,encoding="utf-8-sig")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--repo",type=Path,required=True)
    args = parser.parse_args()
    validate(pd.read_csv(args.repo/"src/Q0/hyxQ0/results/q0_half_second_row_mapping.csv"),
             args.raw,Path(__file__).with_name("gap_stress.csv"))
