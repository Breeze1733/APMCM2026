"""Replay all configurations on identical issue keys after the archive check."""
import json
import os
import pickle
import sys
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[1]
REPLAY = PROJECT / "scratch/replay"
OUT = PROJECT / "results/stage2"
sys.path.insert(0, str(REPLAY / "src/Q3/hyxQ3/scripts"))

from data_bridge_q3 import CACHE, IDS, OfflineAlignment, load_contracts, raw_streams
from features_q3 import NativeSpectrum, oxygen_features
from models_q3 import (A_MAIN, B_MAIN, B_O2, MOE, PERIODS, SOFT_MODE, masked_gas,
                       observe_per_gas, persistence, scheduled)
from training_q3 import FoldTraining
from stage2_controls import ar_forecast, fit_controls, primary_indices


def label_arrays(h, raw, alignment, plug):
    n = len(raw["gas"])
    data = dict(sequence=raw["sequence"], gas=raw["gas"], volume=raw["oxygen"],
                segment=np.full(n, -1), match=np.full(n, -1), hyx_ok=np.zeros(n, bool),
                inside=np.zeros(n, bool), curve=np.full((n, 2), np.nan),
                dest=np.full(n, np.nan), t=np.full(n, np.nan))
    for (heat, seg), section in alignment.segments.items():
        if heat != h:
            continue
        target = alignment.target(h, seg, plug)
        idx = target["idx"]
        data["segment"][idx] = seg
        for name, values in (("t", section["t"]), ("dest", target["dest"]),
                             ("inside", target["inside"]), ("hyx_ok", target["ok"]),
                             ("curve", target["y"])):
            data[name][idx] = values
        match = primary_indices(section, target)
        ok = match >= 0
        data["match"][idx[ok]] = idx[match[ok]]
    assert (data["segment"] >= 0).all() and np.all(np.diff(data["sequence"]) > 0)
    data["blow_phase"] = np.digitize(data["volume"], [600., 2400.])
    return data


def replay_fold(fold, alignment, trace, bundle):
    h = fold.outer
    raw, plug = fold.raw[h], fold.plug
    gas = raw["gas"]
    n = len(gas)
    data = label_arrays(h, raw, alignment, plug)
    control, hgb_o, hgb_so, o_params, phi, mu, choice = fit_controls(fold, alignment, bundle, trace)
    assert np.array_equal(control, trace[B_O2])
    configs = []
    never = np.full(n, np.inf)
    empty = np.zeros(n, bool)

    def add(model, period, phase, shutoff, pred, age, mask, soft=None):
        key = f"c{len(configs):03}"
        assert pred.shape == (n, 2) and np.isfinite(pred).all()
        configs.append(dict(id=key, model=model, period="inf" if np.isinf(period) else period,
                            phase=float(phase), shutoff=shutoff, soft_model=soft))
        data[key + "_pred"] = pred
        data[key + "_age"] = age
        data[key + "_read"] = mask

    for model, pred in (("S", trace[A_MAIN]), ("O", control), ("SO", trace[B_MAIN]),
                         ("HGB-O", hgb_o), ("HGB-SO", hgb_so)):
        add(model, np.inf, 0, False, pred, never, empty)
    skip = {A_MAIN, B_O2, B_MAIN, *SOFT_MODE}
    for model in ("Hierarchical", "Q3-A-Base-Ridge", "Q3-A-Fallback-RidgeHGBBlend",
                  "Q3-B-Base-AdditiveRidge", "Unweighted", "Administrative", "Cross_group",
                  "posthoc_explanatory_only"):
        if model not in skip:
            add(model, np.inf, 0, False, trace[model], never, empty)

    fixed_lead = plug["tau0"] + plug["V_eff"] / (4.74 + plug["q0"])
    choice["history_fixed_lead_s"] = float(fixed_lead)
    soft_names = {"A+C": "S", "MoE+C": MOE, "B+C": "SO", "O2Only+C": "O"}
    for mode, soft_id in {**SOFT_MODE, "O2Only+C": B_O2}.items():
        source_mode = "B+C" if mode == "O2Only+C" else mode
        source = fold.source[h][source_mode]
        data["source_" + mode] = source
        soft = trace[soft_id]
        params = o_params if mode == "O2Only+C" else bundle.observer[mode]
        for period, stop in [*((p, False) for p in (*PERIODS, np.inf)), (30., True)]:
            enabled = None
            if stop:
                enabled = (np.logical_and.accumulate(raw["oxygen"] < 2900)
                           if source_mode == "B+C" else .5 * np.arange(n) < 600)
            for phase in ([0.] if np.isinf(period) else np.arange(4) * period / 4):
                mask = scheduled(n, period, phase, enabled)
                sampled = masked_gas(gas, mask)
                pred, age = observe_per_gas(soft, sampled, mask, source, params)
                np.testing.assert_array_equal(pred[np.isinf(age)], soft[np.isinf(age)])
                if period == 30 and not stop and phase == 0 and mode in SOFT_MODE:
                    np.testing.assert_array_equal(pred, trace[mode])
                add(mode, period, phase, stop, pred, age, mask, soft_names[mode])
                if mode == "B+C" and np.isfinite(period):
                    last = np.maximum.accumulate(np.where(mask, np.arange(n), -1))
                    read_age = np.where(last >= 0, .5 * (np.arange(n) - last), np.inf)
                    hold = persistence(sampled, mask, np.zeros(2))
                    ar = ar_forecast(gas, mask, mu, phi, fixed_lead)
                    np.testing.assert_array_equal(
                        ar_forecast(gas, mask, mu, np.ones(2), fixed_lead), hold)
                    add("Hold", period, phase, stop, hold, read_age, mask)
                    add("AR1", period, phase, stop, ar, read_age, mask)
    data["configs"] = json.dumps(configs)
    return data, choice


def run():
    comparison = json.loads((REPLAY / "comparison.json").read_text(encoding="utf-8"))
    if not (comparison["passed"] and comparison["exact_selected_parameters"]):
        raise ValueError("Archive replay has not passed")
    raw, plugs = raw_streams(), load_contracts()
    alignment = OfflineAlignment(raw)
    alignment.fixtures(plugs)
    bases = {h: NativeSpectrum(r["wl"], r["group"]).batch(r["frames"]) for h, r in raw.items()}
    oxygen = {h: oxygen_features(r["oxygen"]) for h, r in raw.items()}
    out = OUT / "frames"
    out.mkdir(parents=True, exist_ok=True)
    choices = {}
    for h in IDS:
        fold = FoldTraining(raw, bases, oxygen, alignment, h, plugs[h])
        with (CACHE / f"fold_{h:02}.pkl").open("rb") as f:
            bundle = pickle.load(f)
        with np.load(CACHE / f"trace_{h:02}.npz") as trace:
            data, choices[h] = replay_fold(fold, alignment, trace, bundle)
        tmp = out / f".heat_{h:02}.tmp.npz"
        np.savez_compressed(tmp, **data)
        tmp.replace(out / f"heat_{h:02}.npz")
        print(f"Heat {h:02}: {len(data['sequence'])} issue rows", flush=True)
    (OUT / "selected.json").write_text(json.dumps(choices, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
