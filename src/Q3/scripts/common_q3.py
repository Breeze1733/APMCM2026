import sys
sys.dont_write_bytecode = True

import json
import math
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from numba import njit

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
FROZEN = PROJECT / "results/reference"
from data_bridge_q3 import IDS, OfflineAlignment, load_contracts, raw_streams
from models_q3 import PERIODS, lookbacks

MODES = ("B+C", "A+C", "MoE+C")
SOFT = dict(zip(MODES, ("SO", "S", "Hierarchical")))
GASES = ("CO2", "CO")
CADENCES = (*PERIODS, np.inf)


def load_inputs():
    raw = raw_streams()
    plugs = load_contracts()
    # OfflineAlignment reads the verified Q0 map and reconstructs same-segment Q2 transport.
    return raw, OfflineAlignment(raw), plugs


def match_observed_same_segment(t, dest, inside):
    matched = np.full(len(dest), -1, dtype=int)
    rows = np.flatnonzero(inside & np.isfinite(dest) & (dest >= t[0]) & (dest <= t[-1]))
    right = np.searchsorted(t, dest[rows]).clip(0, len(t)-1)
    left = (right-1).clip(0)
    near = np.where(abs(t[left]-dest[rows]) <= abs(t[right]-dest[rows]), left, right)
    ok = abs(t[near]-dest[rows]) <= .5
    matched[rows[ok]] = near[ok]
    return matched


def build_fold_inner_targets(raw, alignment, plugs):
    result = {}
    for h, plug in plugs.items():
        for i, stream in raw.items():
            n = len(stream["gas"])
            item = dict(sequence=stream["sequence"], gas=stream["gas"], volume=stream["oxygen"],
                        segment=np.full(n, -1), match=np.full(n, -1), inside=np.zeros(n, bool),
                        ok=np.zeros(n, bool), t=np.full(n, np.nan), dest=np.full(n, np.nan),
                        y=np.full((n, 2), np.nan), measured_gas=np.full((n, 2), np.nan))
            for (heat, seg), section in alignment.segments.items():
                if heat != i:
                    continue
                target = alignment.target(i, seg, plug)
                idx = target["idx"]
                if seg == 0:
                    item["target"] = target
                for key in ("y", "ok", "inside", "dest"):
                    item[key][idx] = target[key]
                item["t"][idx] = section["t"]
                item["segment"][idx] = seg
                matched = match_observed_same_segment(section["t"], target["dest"], target["inside"])
                valid = matched >= 0
                item["match"][idx[valid]] = idx[matched[valid]]
                item["measured_gas"][idx[valid]] = section["gas"][matched[valid]]
            item["idx"] = np.flatnonzero(item["segment"] == 0)
            item["measured_mask"] = (item["segment"] == 0) & (item["match"] >= 0)
            for mode in MODES[:2]:
                oxygen = mode == "B+C"
                volume = stream["oxygen"] if oxygen else np.zeros(n)
                item["source_"+mode] = lookbacks(volume, plug["tau0"], plug["V_eff"], plug["q0"], oxygen)
            item["source_MoE+C"] = item["source_A+C"]
            result[h, i] = item
    return result


def frozen_frame(h):
    return np.load(FROZEN / "frames" / f"heat_{h:02}.npz", allow_pickle=False)


def self_test_targets(targets):
    counts = []
    for h in IDS:
        t = targets[h, h]
        with frozen_frame(h) as z:
            for key in ("match", "dest", "inside", "segment", "sequence", "gas", "volume", "t",
                        *("source_"+m for m in MODES)):
                np.testing.assert_array_equal(t[key], z[key])
            np.testing.assert_array_equal(t["ok"], z["target_ok"])
            np.testing.assert_array_equal(t["y"], z["curve"])
        counts.append(int(t["measured_mask"].sum()))
    assert sum(counts) == 12538
    np.testing.assert_array_equal(match_observed_same_segment(
        np.array([0., 1., 3.]), np.array([.5, 2., 3.]), np.ones(3, bool)), [0, -1, 2])
    return counts


@njit
def observer_column(soft, gas, valid, source, first, second, eps, ou, excess, kappa):
    """The two parameter slots are (T,D) for exponential and (D,q) for OU."""
    out = np.empty(len(soft))
    decay = math.exp(-.5 / (first if ou else second))
    stationary = second * first / 2 if ou else 0.
    variance = stationary
    bias = 0.
    last = -1
    for k in range(len(soft)):
        bias *= decay
        if ou:
            variance = decay**2 * variance + (1-decay**2) * stationary
        if valid[k]:
            j = source[k]
            i = int(j)
            old = soft[i] + (j-i)*(soft[min(i+1, k)]-soft[i])
            if ou:
                gain = variance/(1.+variance)
                variance *= 1.-gain
            else:
                effective = first
                if kappa:
                    effective *= math.exp(-kappa*excess[k])
                gain = -math.expm1(-.5*(k-last)/effective) if effective > 0 else 1.
            bias += gain*(gas[k]-old-bias)
            last = k
        scale = soft[k]/(soft[k]+eps) if eps else 1.
        out[k] = max(0., soft[k]+scale*bias)
    return out


def valid_updates(gas, mask, source):
    return mask & (source >= 0) & (source <= np.arange(len(source))) & np.isfinite(gas).all(axis=1)


def _observe(soft, gas, mask, source, first, second, eps, ou, excess, kappa):
    valid = valid_updates(gas, mask, source)
    return np.column_stack([observer_column(soft[:, g], gas[:, g], valid, source, first[g],
                            second[g], eps[g], ou, excess, kappa[g]) for g in range(2)])


def observe_exp(soft, gas, mask, source, T_pair, D_pair, eps_pair):
    return _observe(soft, gas, mask, source, T_pair, D_pair, eps_pair, False, source, (0., 0.))


def observe_ou(soft, gas, mask, source, D_pair, q_pair, eps_pair):
    return _observe(soft, gas, mask, source, D_pair, q_pair, eps_pair, True, source, (0., 0.))


def observe_exp_ood(soft, gas, mask, source, T_pair, D_pair, eps_pair, ood_score, c95, kappa_pair):
    return _observe(soft, gas, mask, source, T_pair, D_pair, eps_pair, False,
                    np.maximum(0., ood_score-c95), kappa_pair)


def observe_reference(soft, gas, mask, source, first, second, eps, ou=False, excess=None, kappa=None):
    """Independent per-receipt reference using two-element NumPy state vectors."""
    first, second, eps = (np.asarray(pair, dtype=float) for pair in (first, second, eps))
    decay = np.exp(-.5/(first if ou else second))
    prior = first*second/2
    variance, bias, last = prior.copy(), np.zeros(2), -1
    out = np.empty_like(soft)
    for k, j in enumerate(source):
        bias *= decay
        variance = decay**2*variance+(1-decay**2)*prior
        if mask[k] and 0 <= j <= k and np.isfinite(gas[k]).all():
            old = soft[int(j)] + (j-int(j))*(soft[min(int(j)+1, k)]-soft[int(j)])
            if ou:
                gain = variance/(1+variance)
                variance *= 1-gain
            else:
                T = first if excess is None else first*np.exp(-np.asarray(kappa)*excess[k])
                gain = -np.expm1(-(.5*(k-last))/T)
            bias += gain*(gas[k]-old-bias)
            last = k
        scale = np.divide(soft[k], soft[k]+eps, out=np.ones(2), where=eps!=0)
        out[k] = np.maximum(0., soft[k]+scale*bias)
    return out


def score_predictions(pred, z_frozen, mask=None):
    """Return gas-pair metrics; mask is the effective observer-update mask (all receipts)."""
    segment, match, gas, volume = (z_frozen[k] for k in ("segment","match","gas","volume"))
    main = (segment == 0) & (match >= 0)
    assert pred.shape == gas.shape and np.isfinite(pred).all() and main.any()
    err = pred - gas[match.clip(0)]
    def mae(rows):
        return abs(err[rows]).mean(axis=0) if rows.any() else np.full(2, np.nan)
    y = gas[match[main]]
    sst = ((y-y.mean(axis=0))**2).sum(axis=0)
    k = int(np.ceil(.05*main.sum()))
    out = dict(measured_mae=mae(main), measured_rmse=np.sqrt((err[main]**2).mean(axis=0)),
               tail5_mae=np.partition(abs(err[main]), -k, axis=0)[-k:].mean(axis=0),
               r2=1-np.divide((err[main]**2).sum(axis=0), sst, out=np.full(2,np.nan), where=sst>0))
    groups = dict(early=main & (volume<600), middle=main & (volume>=600) & (volume<2400),
                  late=main & (volume>=2400), stop=(segment!=0) & (match>=0))
    updated = np.flatnonzero(mask & (segment==0)) if mask is not None else []
    since = .5*(np.arange(len(main))-(updated[0] if len(updated) else len(main)))
    for name, bucket in (("before_first",since<0),("first_60s",(since>=0)&(since<60)),("after_60s",since>=60)):
        groups[name] = groups["early"] & bucket
    for name, rows in groups.items():
        out[name+"_mae"] = mae(rows)
        out[name+"_n"] = int(rows.sum())
    out["measured_n"] = int(main.sum())
    return out


def paired_verdict(before_by_heat, after_by_heat, Y_pct=10., tie_eps=1e-12):
    before, after = map(lambda x: np.asarray(x, dtype=float), (before_by_heat,after_by_heat))
    assert before.shape == after.shape == (10,) and np.isfinite(before+after).all()
    gain = before-after
    delete = (gain.sum()-gain)/9
    wins = int((gain>tie_eps).sum())
    useful = wins>=6 and delete.min()>0 and np.all(after<=(1+Y_pct/100)*before)
    verdict = "No gain / Harmful" if gain.mean()<=tie_eps else ("Useful" if useful else "Heat-dependent")
    increase = np.divide(after,before,out=np.where(after==0,1.,np.inf),where=before!=0)-1
    return dict(mean_gain=gain.mean(), improved=wins, delete_min=delete.min(), delete_max=delete.max(),
                worst_increase_pct=100*increase.max(), worst_heat=int(increase.argmax()+1), verdict=verdict)


def period_recommendation(scores_by_heat_period, X_pct=10., W_min=8):
    """Columns in CADENCES order, with shape (10,6) or (10,6,2)."""
    scores = np.asarray(scores_by_heat_period, dtype=float)
    assert scores.shape in ((10,6),(10,6,2)) and np.isfinite(scores).all() and (scores[:,0]>0).all()
    if scores.ndim==2:
        scores = scores[:,:,None]
    macro = scores.mean(axis=0)
    growth = macro/macro[0]-1
    within = ((scores/scores[:,:1]-1)<=X_pct/100+1e-12).sum(axis=0)
    qualifies = (growth<=X_pct/100+1e-12)&(within>=W_min)
    longest = np.array([max(np.asarray(CADENCES)[q]) for q in qualifies.T])
    return dict(mean_increase_pct=growth*100, within=within, qualifies=qualifies,
                longest=longest, joint=min(longest))

