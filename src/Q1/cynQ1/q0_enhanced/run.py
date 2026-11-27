"""Build selective Q1 repairs on observed spectra, then interpolate within Q0 segments."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
import numpy as np
import pandas as pd
from model import FLAG_BITS, QUALITY_BITS, POLICIES, MAX_ADJACENT_S, fit_heat

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(repo, raw, out, policy):
    data, results=out/"data", out/"results"
    data.mkdir(parents=True,exist_ok=True)
    results.mkdir(parents=True,exist_ok=True)
    q0=repo/"src/Q0/hyxQ0/results"
    mapping=q0/"q0_half_second_row_mapping.csv"
    df=pd.read_csv(mapping)
    calibration=pd.read_csv(q0/"q0_half_second_calibration_summary.csv").set_index(["attachment","segment_id"])
    metrics=[]
    point_tables=[]
    raw_hashes={}
    for heat in range(1,11):
        filename=raw/f"heat{heat:02d}.npz"
        raw_hashes[filename.name]=digest(filename)
        with np.load(filename) as d:
            x,w,seq,name=(d[k] for k in ("intensity","wavelength","sequence","heat_id"))
        h=df[df.attachment==heat]
        np.testing.assert_array_equal(h.sequence,seq)
        assert set(h.heat_no)=={str(name)} and np.isfinite(x).all()
        seg=h.segment_id.to_numpy()
        ticks=h.tick.to_numpy(dtype=int)
        t=h.grid_seconds.to_numpy()
        np.testing.assert_array_equal(ticks*.5,t)
        fitted=fit_heat(x,w,t,seg,repo,policy)
        y,mask,flags,quality,old=(fitted[key] for key in ("nodes","mask","flags","quality","legacy"))
        np.testing.assert_array_equal(y[~mask],x[~mask])
        assert np.isfinite(y).all() and y.min()>=0 and y.max()<=65535
        assert not np.any(mask&(x==65535))
        np.savez_compressed(data/f"surface{heat:02d}.npz",t=t,sequence=seq,heat_id=name,wavelength=w,
                            intensity=y,mask=mask,flags=flags,quality=quality,segment_id=seg)
        i,j=np.where(mask)
        point_tables.append(pd.DataFrame(dict(heat=heat,heat_id=str(name),segment=seg[i],sequence=seq[i],
            time_s=t[i],channel_1based=j+1,wavelength_nm=w[j],original=x[i,j],restored=y[i,j],
            change=y[i,j]-x[i,j],evidence_bits=flags[i,j],quality_bits=quality[i,j],old_q0_strict=old[i,j])))
        for s in np.unique(seg):
            keep=seg==s
            tick=ticks[keep]
            assert tick[0]==0 and (np.diff(tick)>0).all()
            record=calibration.loc[(heat,s)]
            assert len(tick)==record.observed_rows and tick[-1]+1==record.grid_slots
            grid_ticks=np.arange(tick[-1]+1)
            observed=np.isin(grid_ticks,tick)
            source=np.zeros(len(grid_ticks),np.int32);source[tick]=seq[keep]
            hi=np.searchsorted(tick,grid_ticks).clip(1,len(tick)-1);lo=hi-1
            weight=((grid_ticks-tick[lo])/(tick[hi]-tick[lo]))[:,None]
            z=y[keep]
            grid=((1-weight)*z[lo]+weight*z[hi]).astype("float32")
            grid[tick]=z
            span=.5*(tick[hi]-tick[lo])
            span[observed]=0.
            np.savez_compressed(data/f"grid{heat:02d}_seg{s}.npz",t=.5*grid_ticks,wavelength=w,
                                intensity=grid,observed_row=observed,source_sequence=source,gap_span_s=span)
            counts={label:int(((flags[keep]&bit)!=0).sum()) for bit,label in FLAG_BITS.items()}
            metrics.append(dict(heat=heat,heat_id=str(name),segment_id=s,observed_frames=len(tick),
                inferred_slots=(~observed).sum(),observed_nodes=x[keep].size,
                q0_old=old[keep].sum(),repaired=mask[keep].sum(),
                actual_changes=int((x[keep]!=z).sum()),old_retained=(old[keep]&mask[keep]).sum(),
                new_only=(~old[keep]&mask[keep]).sum(),ceilings=(x[keep]==65535).sum(),
                max_gap_bracket_s=span.max(),**counts))
        print(heat,int(mask.sum()),flush=True)
    table=pd.DataFrame(metrics)
    table.to_csv(results/"summary.csv",index=False,encoding="utf-8-sig")
    pd.concat(point_tables,ignore_index=True).to_csv(results/"modified_points.csv.gz",
            index=False,encoding="utf-8-sig",compression="gzip")
    assert len(table)==12 and table.observed_frames.sum()==13589 and table.inferred_slots.sum()==1828
    commit=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    provenance=dict(git_commit=commit,mapping_sha256=digest(mapping),model_sha256=digest(HERE/"model.py"),
        q0_calibration_sha256=digest(q0/"q0_half_second_calibration_summary.csv"),
        raw_cache_sha256=raw_hashes,policy=policy,thresholds=POLICIES[policy],max_adjacent_s=MAX_ADJACENT_S,
        repair_bits=FLAG_BITS,quality_bits=QUALITY_BITS)
    (results/"provenance.json").write_text(json.dumps(provenance,indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path.home()/"Desktop/APMCM2026")
    parser.add_argument("--raw",type=Path,default=HERE.parent/"B题第一问/data")
    parser.add_argument("--out",type=Path,default=HERE)
    parser.add_argument("--policy",choices=POLICIES,default="balanced")
    args=parser.parse_args()
    run(args.repo.resolve(),args.raw.resolve(),args.out.resolve(),args.policy)
