"""Independently verify the row mapping against the upstream Q0 payload and raw spectral axes."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def audit(repo, inputs):
    upstream=repo/"src/Q0/hyxQ0/results"
    path=upstream/"q0_half_second_row_mapping.csv"
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    mapping=pd.read_csv(path)
    summary=pd.read_csv(upstream/"q0_half_second_calibration_summary.csv").set_index(["attachment","segment_id"])
    rows=[]
    with np.load(upstream/"q0_preprocessed_segments.npz",allow_pickle=False) as source:
        for h in range(1,11):
            frame=mapping.loc[mapping.attachment==h].sort_values("sequence")
            with np.load(inputs/f"heat{h:02d}.npz",allow_pickle=False) as raw:
                np.testing.assert_array_equal(frame.sequence,raw["sequence"])
                assert len(raw["wavelength"])==2047 and raw["intensity"].shape==(len(frame),2047)
                assert (frame.heat_no==str(raw["heat_id"].item())).all()
            for s,part in frame.groupby("segment_id"):
                stem=f"h{h}_s{s}_"
                ticks=part.tick.to_numpy()
                assert ticks[0]==0 and np.all(np.diff(ticks)>=1)
                np.testing.assert_array_equal(part.grid_seconds,ticks*.5)
                np.testing.assert_array_equal(part.sequence,source[stem+"row_id"]+1)
                np.testing.assert_array_equal(part.empty_slots_before,np.r_[0,np.diff(ticks)-1])
                for field in ("cum_o2","co2","co"):
                    np.testing.assert_allclose(part[field],source[stem+field],rtol=0,atol=1e-10)
                np.testing.assert_allclose(part.q0_seconds,source[stem+"clock_time"],rtol=0,atol=1e-10)
                count=int(ticks[-1]+1)
                ref=summary.loc[(h,s)]
                assert count==ref.grid_slots and len(part)==ref.observed_rows and count-len(part)==ref.empty_slots
                rows.append(dict(heat=h,heat_id=part.heat_no.iloc[0],segment=int(s),
                                 first_sequence=part.sequence.iloc[0],last_sequence=part.sequence.iloc[-1],
                                 observed_frames=len(part),grid_slots=count,empty_slots=count-len(part),
                                 inferred_slot_pct=100*(count-len(part))/count,grid_end_s=ticks[-1]*.5,
                                 longest_empty_run=int(part.empty_slots_before.max()),mapping_sha256=sha))
    assert len(mapping)==sum(row["observed_frames"] for row in rows)
    return pd.DataFrame(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.home()/"Desktop/APMCM2026")
    p.add_argument("--inputs",type=Path,default=ROOT.parent/"B题第一问/data")
    p.add_argument("--out",type=Path,default=ROOT/"results/q0_alignment_check.csv")
    args=p.parse_args()
    result=audit(args.repo,args.inputs)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(args.out,index=False,encoding="utf-8-sig")
    print(result[["observed_frames","grid_slots","empty_slots"]].sum().to_string())
