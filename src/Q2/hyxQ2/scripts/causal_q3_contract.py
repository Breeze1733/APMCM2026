"""Q2 -> Q3 training/issue-time contract and executable prefix replay.

The two-channel linear predictor is a replay witness and a usable baseline.
Training looks up later detector observations only after the issue-time horizon
has been fixed. A prediction can be issued even if its label is never observed.
"""
import hashlib
import json
from pathlib import Path
import os

import numpy as np
from numba import njit

from data_io_q2 import CACHE, PACKAGE, Q1_HANDOFF, ROOT
from delay_q2 import Plug, Transport

FIELDS = ("row_id","segment_id","t_nominal","clock","last_update_clock","single_tick_reference",
          "window_left_row","seconds_since_update","cum_o2","q_backward","spectrum_589",
          "spectrum_766","reset","uncertain_window","valid","conditional_dead_time",
          "prediction_horizon","target_clock","co2_prediction","co_prediction","low_flow_extrapolation")
INDEX = {name:i for i,name in enumerate(FIELDS)}
FEATURES = ("intercept","cum_o2/3400","q_backward","log1p(spectrum_589)/10",
            "log1p(spectrum_766)/10","(cum_o2/3400)^2")


@njit
def _stream(sequence, spectrum, volume, co2, co, params, beta):
    n=len(volume)
    out=np.empty((n,21),np.float64)
    seg=-1
    first=left=0
    last_tick=last_nom=last_gap=ref=0.
    for i in range(n):
        nom=.5*(sequence[i]-1)
        dv=0. if i==0 else volume[i]-volume[i-1]
        reset=(i==0 or dv<0. or (dv>20. and (co2[i]-co2[i-1])+(co[i]-co[i-1]) < -10.))
        if reset:
            seg+=1
            first=left=i
            clock=last_tick=0.
            last_nom=nom
            last_gap=-1e9
            ref=2.35
        else:
            elapsed=nom-.5*(sequence[i-1]-1)
            clock=out[i-1,3]+elapsed
            if dv>0:
                single=.65*ref <= dv <= 1.52*ref
                duration=1. if single else max(1.,dv/ref)
                # Commit time only at receipt. Never backfill a previous row.
                clock=max(out[i-1,3]+min(.25,elapsed),last_tick+duration)
                if single:
                    ref=.65*ref+.35*dv
                last_tick=clock
                last_nom=nom
                if dv>15. or elapsed>3.:
                    last_gap=clock
            if elapsed>3.:
                last_gap=clock
        while left+1<i and out[left+1,3]<=clock-6.:
            left+=1
        ready=i>first and out[left,3]<=clock-6.
        q=max(0.,(volume[i]-volume[left])/(clock-out[left,3])) if ready else np.nan
        age=nom-last_nom
        uncertain=clock-last_gap<=6.
        valid=ready and age<=3. and not uncertain and q>0.
        delay=horizon=target=p1=p2=np.nan
        if valid:
            delay=params[0]+params[1]/(q+params[2])
            horizon=delay+np.log(2.)*params[3]
            target=clock+horizon
            v=volume[i]/3400.
            a=np.log1p(float(spectrum[i,0]))/10.
            b=np.log1p(float(spectrum[i,1]))/10.
            pred=np.empty(2)
            for j in range(2):
                pred[j]=max(0.,beta[0,j]+v*beta[1,j]+q*beta[2,j]+a*beta[3,j]+b*beta[4,j]+v*v*beta[5,j])
            p1,p2=pred[0],pred[1]
        out[i]=np.array((float(sequence[i]-1),float(seg),nom,clock,last_tick,ref,float(left),
                         age,volume[i],q,float(spectrum[i,0]),float(spectrum[i,1]),1.*reset,
                         1.*uncertain,1.*valid,delay,horizon,target,p1,p2,1.*(valid and q<4.)))
    return out


def causal_rows(sequence,intensity,wavelengths,cum_o2,co2,co,params,beta):
    """Only raw observed inputs are accepted. All current gas use is for break detection."""
    if not (len(sequence)==len(intensity)==len(cum_o2)==len(co2)==len(co)):
        raise ValueError("Unpaired stream inputs")
    cols=[int(np.argmin(abs(wavelengths-w))) for w in (589.,766.)]
    spec=np.ascontiguousarray(intensity[:,cols])
    p=np.array([params.tau0,params.V_eff,params.q0,params.T_lag])
    return _stream(sequence,spec,cum_o2,co2,co,p,np.asarray(beta,float))


def _from_heat(h,p,beta):
    return causal_rows(h.sequence,h.intensity,h.wavelengths,h.cum_o2,h.co2,h.co,p,beta)


def _train_witness(heats,train,p):
    gram=np.zeros((6,6))
    rhs=np.zeros((6,2))
    ntrain=0
    for i in train:
        h=heats[i]
        rows=_from_heat(h,p,np.zeros((6,2)))
        grams=[]
        for seg in np.unique(rows[:,1]):
            idx=np.flatnonzero(rows[:,1]==seg)
            part=rows[idx]
            clock=part[:,INDEX["clock"]]
            target=part[:,INDEX["target_clock"]]
            right=np.searchsorted(clock,target)
            clipped=np.minimum(right,len(clock)-1)
            # Score actual detector observations in the same segment, with
            # bounded timing tolerance. Never snap an issue horizon online.
            valid=(part[:,INDEX["valid"]]==1)&(right<len(clock))&(clock[clipped]-target<=1.)
            if not valid.any():
                continue
            gas=np.stack([h.co2[idx[clipped[valid]]],h.co[idx[clipped[valid]]]],axis=1)
            v=part[valid,INDEX["cum_o2"]]/3400.
            X=np.column_stack([np.ones(len(v)),v,part[valid,INDEX["q_backward"]],
                               np.log1p(part[valid,INDEX["spectrum_589"]])/10,
                               np.log1p(part[valid,INDEX["spectrum_766"]])/10,v*v])
            grams.append((X.T@X,X.T@gas,len(v)))
        n=sum(row[2] for row in grams)
        if n:
            gram+=sum(row[0] for row in grams)/n
            rhs+=sum(row[1] for row in grams)/n
            ntrain+=n
    return np.linalg.solve(gram+1e-4*np.eye(6),rhs),ntrain


def prefix_replay(h,p,beta):
    """For every cutoff re-run the public entry on a true prefix and on a full
    workbook with poisoned suffix. Restore one newly observed raw row at a time.
    """
    full=_from_heat(h,p,beta)
    dirty=h.intensity.copy()
    np.bitwise_xor(dirty,np.uint16(65535),out=dirty)
    v=h.cum_o2+5000.+np.arange(len(full))*.1
    a=h.co2+77.
    b=h.co+99.
    # Include a positive control for sensitivity to current spectra and oxygen.
    changed=causal_rows(h.sequence,dirty,h.wavelengths,v,a,b,p,beta)
    if np.array_equal(full[:,[8,10,11]],changed[:,[8,10,11]]):
        raise AssertionError("Mutation failed to modify current features")
    for i in range(len(full)):
        dirty[i]=h.intensity[i]
        v[i],a[i],b[i]=h.cum_o2[i],h.co2[i],h.co[i]
        end=i+1
        prefix=causal_rows(h.sequence[:end],h.intensity[:end],h.wavelengths,
                           h.cum_o2[:end],h.co2[:end],h.co[:end],p,beta)
        mutated=causal_rows(h.sequence,dirty,h.wavelengths,v,a,b,p,beta)
        # Including NaN payloads, state, validity, horizon and predictions.
        expected=full[:end].view(np.uint64)
        if not (np.array_equal(prefix.view(np.uint64),expected) and
                np.array_equal(mutated[:end].view(np.uint64),expected)):
            raise AssertionError(f"Noncausal output: heat {h.att_idx}, cutoff {i}")
    return dict(held_out=h.att_idx,cutoffs=len(full),valid_issues=int(full[:,INDEX["valid"]].sum()),
                compared_columns=list(FIELDS),mutated_future=["native_spectrum","cum_o2","co2","co"],
                comparisons="full prefix bit patterns including NaN",bit_mismatches=0,
                current_row_positive_control=True)


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def _offline(s,f,p):
    t=s.t_phys
    mapping=Transport(f.o2).table(t,p)
    u=s.clock.updates[1:]
    arrays=dict(row_id=s.row_id,segment_id=np.full(len(t),s.segment_id,int),
                t_nominal=s.t_nominal,t_phys=t,t_o2_clock=s.t_o2_clock,cum_o2=s.cum_o2,
                V_reconstructed=f.o2.volume(t),q_o2=f.o2(t),co2_raw=s.co2,co_raw=s.co,
                co2_reconstructed=f.co2(t),co_reconstructed=f.co(t),
                Q_co2=f.co2.volume(t),Q_co=f.co.volume(t),gap_after=s.gap_after,**mapping)
    for name,values,default in (("update_dt",s.clock.dt,np.nan),("dt_lo",s.clock.dt_lo,np.nan),
                                ("dt_hi",s.clock.dt_hi,np.nan),("large_jump",s.clock.jump,False),
                                ("multi_quantum",~s.clock.single,False)):
        arr=np.full(len(t),default)
        arr[u]=values
        arrays[name]=arr
    arrays["forward_valid"]=np.isfinite(mapping["t_det_forward"])
    return arrays


def build_handoff(heats,segments,fits,folds,lineage):
    """Publish local, content-addressed offline arrays then atomically replace the contract."""
    cache=CACHE/"handoff"
    cache.mkdir(parents=True,exist_ok=True)
    q1=json.loads(Q1_HANDOFF.read_bytes())
    by_id={h.att_idx:h for h in heats}
    checks={r["att_idx"]:r for r in q1["fold_checks"]}
    if set(checks)!=set(by_id) or set(folds)!=set(by_id) or set(by_id)!=set(range(1,11)):
        raise ValueError("Expected the ten Q1 holdouts")
    contract=dict(schema_version=1,provenance=dict(q1_contract=str(Q1_HANDOFF.relative_to(ROOT)),
        upstream_lineage=lineage, q1_sha256=_digest(Q1_HANDOFF),
        source_sha256={i:h.provenance["source_sha256"] for i,h in by_id.items()},
        module_sha256={p.name:_digest(p) for p in (PACKAGE/"scripts").glob("*q2.py")
                       if p.name != "verify_q2.py"},
        units=dict(time="s",volume="m3",flow="m3/s"),row_id_base=0),
        folds={},offline_training_assets=dict(format="NumPy NPZ, no pickle; paths relative to repository",
        segments=[],timing="t_phys and t_o2_clock reset per segment. Detector-time integrals reset at zero.",
        dt_definition="dt_lo/hi are integer bounds on the entire update ending at this row; NaN on holds.",
        gap_definition="gap_after masks the open interval to the following row for event scoring."),
        online_causal_assets=dict(entry="causal_q3_contract.causal_rows",fields=list(FIELDS),
        allowlist=["sequence through issue","native spectra through issue","cum_o2 through issue",
                   "observed co2/co through issue for reset only","fixed wavelength calibration","frozen fold coefficients"],
        features=list(FEATURES),backward_estimator="max(0, (V_now - V_left)/(clock_now - clock_left)); last row at least 6 s ago",
        clock="segment-local receipt clock; held rows advance by nominal increments, updates advance from the previous tick using past single-tick reference",
        reset="At first row, oxygen rollback, or observed dV>20 with gas sum drop >10. Clear window, clock and tick reference.",
        stale="Invalidate until 6 s of history, after 3 nominal seconds without an update, during 6 s after a >15 m3 jump or missing receipt >3 s, and on zero flow.",
        forbidden=["offline clocks or smoothing","total heat oxygen","future signals","future-flow forward horizon selection"]),
        alignment=dict(direction="offline only",backward="inverse F(F(t_det-tau0)-V_eff)",
                       forward="tau0+inverse F(F(t_src)+V_eff)",incomplete_history="NaN and validity masks"),
        prediction=dict(issue="online receipt clock s",targets=["co2","co"],units="m3/s",
            horizon="H=tau0+V_eff/(q_backward+q0)+log(2)*T_lag; conditional constant-flow half response",
            label="first detector observation at/after s+H within 1 s in same segment; exclude unavailable labels offline",
            prediction_model="training-only linear ridge replay witness; coefficient rows follow online features",
            extrapolation="q_backward < 4 m3/s receives low_flow_extrapolation"),
        causality_checks=[])
    contract["provenance"]["module_sha256"][Path(__file__).name]=_digest(Path(__file__))
    fold_file=ROOT/".cache/q1-hyx/models"/q1["fold_file"]
    with np.load(fold_file,allow_pickle=False) as saved:
        for i,h in by_id.items():
            shared=checks[i]["shared"]["train_ids"]
            group=checks[i]["group"]["train_ids"]
            for mode,ids in (("shared",shared),("group",group)):
                if i in ids or list(saved[f"att{i:02}_{mode}_train_ids"])!=ids:
                    raise ValueError(f"Mismatch in Q1 {mode} fold {i}")
            if set(shared)!=set(by_id)-{i} or set(shared)!=set(folds[i]["train_ids"]):
                raise ValueError(f"Q2 delay calibration overlaps or differs from Q1 for heat {i}")
            params=folds[i]["models"]["D1_plug"]["parameters"]
            p=Plug(**params)
            beta,n=_train_witness(by_id,shared,p)
            contract["folds"][i]=dict(held_out=i,train_ids=shared,q1_group_train_ids=group,
                zero_overlap=True,tau_parameters=params,training_labels=n,witness_beta=beta.tolist())
            contract["causality_checks"].append(prefix_replay(h,p,beta))
            for s in (s for s in segments if s.att==i):
                arrays=_offline(s,fits[i,s.segment_id],p)
                stem = cache / f"att{i:02}_seg{s.segment_id}.npz"
                tmp = stem.with_name(f"{stem.name}.tmp.{os.getpid()}")
                try:
                    with open(tmp, "wb") as stream:
                        np.savez_compressed(stream, **arrays)
                    digest = _digest(tmp)
                    path = cache / f"att{i:02}_seg{s.segment_id}_{digest[:16]}.npz"
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
                contract["offline_training_assets"]["segments"].append(dict(att=i,segment_id=s.segment_id,
                    path=str(path.relative_to(ROOT)),sha256=digest,fields=list(arrays),rows=len(s.row_id),
                    break_increment_m3=s.break_increment))
    dest=PACKAGE/"results/q2_q3_handoff.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
    try:
        with open(temp, "w", encoding="utf8") as stream:
            json.dump(contract, stream, indent=2, allow_nan=False)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    return contract

