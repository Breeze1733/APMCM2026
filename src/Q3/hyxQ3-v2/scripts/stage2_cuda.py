"""CUDA float64 observer/AR selection and replay, checked against the frozen CPU run."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
REPLAY = PROJECT / "scratch/replay"
SCRATCH = PROJECT / "scratch/stage2_cuda"
OUT = PROJECT / "results/stage2"
FROZEN = PROJECT.parent / "Q3-hyx-v1"
sys.path.insert(0, str(REPLAY / "src/Q3/hyxQ3/scripts"))
sys.path.append(str(FROZEN / "scripts"))
from data_bridge_q3 import OfflineAlignment, load_contracts
from models_q3 import OBSERVERS, OBSERVER_PERIODS, PERIODS, lookbacks, observe_per_gas, scheduled
from stage2_controls import PHI_GRID, ar_forecast, primary_indices

DEVICE = torch.device("cuda")


def gpu(x, dtype=torch.float64):
    return torch.as_tensor(x, dtype=dtype, device=DEVICE)


def host(x):
    return x.detach().cpu().numpy()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def masks_for(n, schedules, volume=None):
    """Each receipt is purchased at the first nominal half-second tick after its phase."""
    tick = torch.arange(n, device=DEVICE)
    period = gpu([int(2*p) if np.isfinite(p) else n+1 for p, _, _ in schedules], torch.int64)
    start = gpu([int(np.ceil(2*ph)) if np.isfinite(p) else n for p, ph, _ in schedules], torch.int64)
    stop = gpu([s for _, _, s in schedules], torch.bool)
    elapsed = tick[None, :] - start[:, None]
    masks = (elapsed >= 0) & (elapsed.remainder(period[:, None]) == 0)
    if volume is not None:
        enabled = torch.cummax(volume, dim=0).values < 2900.
        masks &= (~stop[:, None]) | enabled[None, :]
    return masks


def observer(soft, gas, source, masks, params):
    """Parallel scan of b[k]=a[k]*b[k-1]+u[k]; dims mask,candidate,time,gas."""
    n = len(soft)
    tick = torch.arange(n, device=DEVICE)
    i = source.floor().long().clamp(0, n-1)
    j = torch.minimum(i+1, tick)
    old_soft = soft[i] + (source-i)[:, None] * (soft[j]-soft[i])
    valid = masks & ((source >= 0) & (source <= tick) & gas.isfinite().all(dim=1))[None, :]
    latest = torch.cummax(torch.where(valid, tick, -1), dim=1).values
    prev = torch.nn.functional.pad(latest[:, :-1], (1, 0), value=-1)
    age = torch.where(latest >= 0, .5*(tick-latest).double(), torch.inf)
    elapsed = .5 * (tick-prev).double()
    gain = -torch.expm1(-elapsed[:, None, :, None] / params[None, :, None, :, 0])
    gain = torch.where(valid[:, None, :, None], gain, 0.)
    a = (1.-gain) * torch.exp(-.5 / params[None, :, None, :, 1])
    difference = torch.where(valid[:, :, None], gas-old_soft, 0.)
    b = gain * difference[:, None, :, :]
    step = 1
    while step < n:
        b = torch.cat((b[:, :, :step], b[:, :, step:] + a[:, :, step:]*b[:, :, :-step]), dim=2)
        a = torch.cat((a[:, :, :step], a[:, :, step:]*a[:, :, :-step]), dim=2)
        step *= 2
    return (soft[None, None] + b).clamp_min(0.), age


def ar(gas, masks, mu, phi, lead):
    """All schedules and per-gas phi candidates evaluated on GPU."""
    tick = torch.arange(len(gas), device=DEVICE)
    latest = torch.cummax(torch.where(masks, tick, -1), dim=1).values
    age = torch.where(latest >= 0, .5*(tick-latest).double(), torch.inf)
    last_gas = gas[latest.clamp_min(0)]
    elapsed = age[:, None, :, None] + lead
    toward_mean = 1. - phi[None, :, None, :].pow(elapsed)
    out = last_gas[:, None] + (mu-last_gas[:, None])*toward_mean
    return torch.where(latest[:, None, :, None]>=0, out, 0.), age


def delta(a, b, tol):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)
    finite = np.isfinite(a)
    return float(np.max(np.abs(a[finite]-np.broadcast_to(b, a.shape)[finite]), initial=0.))


def small_check(data=None):
    """Time identical inputs with both methods, excluding JIT/context warm-up."""
    if data is None:
        rng = np.random.default_rng(655)
        soft = rng.uniform(0., 30., (192, 2))
        gas = rng.uniform(0., 30., soft.shape)
        source = np.arange(len(gas)) - 12.35
        data = "seeded fixture"
    else:
        soft, gas, source = data
        data = "first 192 receipts of attachment 1"
    n = len(soft)
    schedule = [(.5, 0., False), (15., 3.75, False), (60., 0., False)]
    plans = [scheduled(n, p, ph) for p, ph, _ in schedule]
    params = np.array([[[.5, 35.], [12., 240.]], [[6., 100.], [1., 60.]]])
    means, phis, lead = np.array([5., 6.]), np.array([[.98,1.],[.995,.95]]), 37.
    def cpu_call():
        forecasts = [[observe_per_gas(soft, gas, m, source, p)[0] for p in params] for m in plans]
        ar_values = [[ar_forecast(gas, m, means, ph, lead) for ph in phis] for m in plans]
        return np.asarray(forecasts), np.asarray(ar_values)
    ts, tg, tj = gpu(soft), gpu(gas), gpu(source)
    tm, tp, tmu, tphi = masks_for(n, schedule), gpu(params), gpu(means), gpu(phis)
    def cuda_call():
        return observer(ts, tg, tj, tm, tp)[0], ar(tg, tm, tmu, tphi, lead)[0]
    expected = cpu_call()
    cuda_call()
    torch.cuda.synchronize()
    ct, gt = [], []
    for _ in range(5):
        start = time.perf_counter()
        expected = cpu_call()
        ct.append(time.perf_counter()-start)
        start = time.perf_counter()
        actual = cuda_call()
        torch.cuda.synchronize()
        gt.append(time.perf_counter()-start)
    err = [delta(host(v), ref, 1e-10) for v, ref in zip(actual, expected)]
    return dict(input=data, n=n, methods=["observer","AR1"], max_abs_error=err,
                warmed_repetitions=5, cpu_median_s=float(np.median(ct)), cuda_median_s=float(np.median(gt)),
                cuda_timing="device-resident tensors, synchronized; data transfer excluded",
                device=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda)


def fit(outer, raw, align, plug, softs, means, cpu):
    ids = [i for i in raw if i != outer]
    params = gpu(OBSERVERS)[:, None, :].expand(-1, 2, -1)
    phis = gpu(PHI_GRID)[:, None].expand(-1, 2)
    obs_scores = torch.zeros((len(params), 2), dtype=torch.float64, device=DEVICE)
    ar_scores = torch.zeros_like(phis)
    lead = plug["tau0"] + plug["V_eff"]/(4.74+plug["q0"])
    obs_schedule = [(p, 0., False) for p in OBSERVER_PERIODS]
    ar_schedule = [(p, p*j/4, False) for p in PERIODS for j in range(4)]
    for v in ids:
        src = lookbacks(raw[v]["oxygen"], plug["tau0"], plug["V_eff"], plug["q0"], True)
        target = align.target(v, 0, plug)
        s = align.segments[v, 0]
        matched = primary_indices(s, target)
        good = matched >= 0
        rows = gpu(target["idx"][target["ok"]], torch.int64)
        p_rows = gpu(target["idx"][good], torch.int64)
        curve = gpu(target["y"][target["ok"]])
        measured = gpu(s["gas"][matched[good]])
        soft = gpu(softs[f"soft_{v:02d}"])
        gas = gpu(raw[v]["gas"])
        forecast, _ = observer(soft, gas, gpu(src), masks_for(len(gas), obs_schedule), params)
        obs_scores += (forecast[:, :, rows]-curve).square().mean(dim=2).sqrt().mean(dim=0)
        mu = torch.stack([means[i] for i in ids if i != v]).mean(dim=0)
        forecast, _ = ar(gas, masks_for(len(gas), ar_schedule), mu, phis, lead)
        ar_scores += (forecast[:, :, p_rows]-measured).abs().mean(dim=2).mean(dim=0)
    obs_scores /= len(ids)
    ar_scores /= len(ids)
    g = torch.arange(2, device=DEVICE)
    chosen_obs = params[torch.argmin(obs_scores,dim=0), g]
    chosen_phi = phis[torch.argmin(ar_scores,dim=0), g]
    mu = torch.stack([means[i] for i in ids]).mean(dim=0)
    report = dict(observer_params=host(chosen_obs).tolist(), phi=host(chosen_phi).tolist(), mean=host(mu).tolist(),
                  observer_mean_curve_rmse=host(obs_scores).tolist(), ar_mean_measured_mae=host(ar_scores).tolist(),
                  inner_heats=ids, lead_s=lead)
    errors = dict(observer_grid=delta(host(obs_scores), np.array(cpu["observer_mean_curve_rmse"]), 1e-8),
                  ar_grid=delta(host(ar_scores), np.array(cpu["ar_mean_measured_mae"]), 1e-9))
    np.testing.assert_array_equal(report["observer_params"], cpu["o2_observer_params"])
    np.testing.assert_array_equal(report["phi"], cpu["ar_phi"])
    return chosen_obs, chosen_phi, mu, report, errors


def outer_replay(z, o_soft, obs_params, phi, mu, b_params, lead):
    configs = json.loads(z["configs"].item())
    gas, volume = gpu(z["gas"]), gpu(z["volume"])
    source = gpu(z["source_B+C"])
    np.testing.assert_array_equal(z["source_B+C"], z["source_O2Only+C"])
    predictions, errors = {}, {}
    for model in ("B+C", "O2Only+C", "AR1"):
        members = [c for c in configs if c["model"] == model]
        schedule = [(float(c["period"]), c["phase"], c["shutoff"]) for c in members]
        masks = masks_for(len(gas), schedule, volume)
        if model == "AR1":
            out, age = ar(gas, masks, mu, phi[None], lead)
        else:
            if model == "B+C":
                name = next(c["id"] for c in configs if c["model"] == "SO")
                soft, params = gpu(z[name+"_pred"]), b_params
            else:
                soft, params = gpu(o_soft), obs_params
            out, age = observer(soft, gas, source, masks, params[None])
        local = 0.
        for i, cfg in enumerate(members):
            name = cfg["id"]
            val, age_i = host(out[i, 0]), host(age[i])
            np.testing.assert_array_equal(host(masks[i]), z[name+"_read"])
            np.testing.assert_array_equal(age_i, z[name+"_age"])
            local = max(local, delta(val, z[name+"_pred"], 1e-8))
            predictions[name+"_pred"], predictions[name+"_age"] = val, age_i
        errors[model] = local
    return predictions, errors


def main(sample_only=False):
    if not torch.cuda.is_available():
        raise RuntimeError("This stage requires CUDA")
    sample = small_check()
    print("Small CPU/GPU check:", sample, flush=True)
    if sample_only:
        save_json(SCRATCH/"sample_check.json", sample)
        return
    gate = json.loads((REPLAY/"comparison.json").read_bytes())
    if not (gate["passed"] and gate["exact_selected_parameters"]):
        raise RuntimeError("Reproduction gate is closed")
    choices = json.loads((OUT/"selected.json").read_bytes())
    # A standalone repeat can follow the final GPU merge. Use the preserved
    # CPU predictions in that case so parity always refers to two devices.
    cpu_directory = SCRATCH/"cpu_frames"
    if not all((cpu_directory/f"heat_{h:02d}.npz").is_file() for h in range(1, 11)):
        cpu_directory = OUT/"frames"
    archived = json.loads((FROZEN/"results/q3_summary.json").read_bytes())["selected"]
    raw = {}
    for h in range(1, 11):
        with np.load(cpu_directory/f"heat_{h:02d}.npz", allow_pickle=False) as z:
            raw[h] = dict(gas=z["gas"], oxygen=z["volume"], sequence=z["sequence"])
            if h == 1:
                configs = json.loads(z["configs"].item())
                key = next(c["id"] for c in configs if c["model"] == "SO")
                sample = small_check((z[key+"_pred"][:192],z["gas"][:192],z["source_B+C"][:192]))
    align = OfflineAlignment(raw)
    plugs = load_contracts()
    means = {h:gpu(align.segments[h, 0]["gas"]).mean(dim=0) for h in raw}
    selected, checks = {}, {}
    directory = SCRATCH/"observer_frames"
    directory.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    for h in raw:
        begin = time.perf_counter()
        with np.load(SCRATCH/f"o2_fold_{h:02d}.npz", allow_pickle=False) as softs:
            obs, phi, mu, report, errors = fit(h,raw,align,plugs[h],softs,means,choices[str(h)])
            with np.load(cpu_directory/f"heat_{h:02d}.npz", allow_pickle=False) as z:
                preds, differences = outer_replay(z, softs[f"soft_{h:02d}"], obs, phi, mu,
                                                   gpu(archived[str(h)]["observer"]["B+C"]), report["lead_s"])
        torch.cuda.synchronize()
        tmp = directory/f".heat_{h:02d}.tmp.npz"
        np.savez_compressed(tmp, **preds)
        tmp.replace(directory/f"heat_{h:02d}.npz")
        selected[str(h)] = report
        checks[str(h)] = dict(inner_score_max_abs=errors, outer_forecast_max_abs=differences,
                              forecast_vectors=sum(len(v) for k,v in preds.items() if k.endswith("_pred")),
                              compute_io_s=time.perf_counter()-begin)
        print(f"CUDA fold {h:02d}, maximum prediction differences {differences}", flush=True)
    save_json(OUT/"cuda/selected.json", selected)
    save_json(OUT/"cuda/verification.json", dict(status="passed", dtype="float64", device=sample["device"],
              torch=sample["torch"], cuda=sample["cuda"], sample_check=sample, folds=checks,
              cpu_reference=str(cpu_directory.relative_to(PROJECT).as_posix()),
              paired_prediction_scalars=2*sum(x["forecast_vectors"] for x in checks.values()),
              max_abs_outer_cpu_gpu=max(max(x["outer_forecast_max_abs"].values()) for x in checks.values()),
              total_compute_io_s=time.perf_counter()-start, outer_modes=["B+C","O2Only+C","AR1"],
              b_observer_selection="frozen archive parameters", training_data="8 inner training heats per validation"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="run only the small CPU/CUDA diagnostic")
    with torch.inference_mode():
        main(parser.parse_args().sample)
