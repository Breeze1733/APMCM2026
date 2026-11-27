"""Run the approved Wave 2 reconstruction, validation and causal fold checks."""
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import threading
from time import perf_counter

import numpy as np
import psutil
from threadpoolctl import threadpool_limits, threadpool_info
from data_io import list_attachments, load_heat
from reconstruct import (fit_routeA_tensor_bspline, fit_routeB_rflr_bspline, evaluate_routeA,
                         evaluate_routeB, prepare, COMMON, certify_temporal_surface,
                         temporal, grid, scale)
from validate import (ablations, benchmark, fixture, peak_metrics, residual_metrics, triggers, q3_fold, common_centroids)

PKG_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT/".cache/q1-hyx/models"
REPORTS = PKG_ROOT/"results"
LAMBDAS = (.0005,.0002,.0001)
LONG_GAP_SECONDS = 2.5  # Unified with Q2 data_io_q2.LONG_GAP_SECONDS (dt > 2.5 s, i.e. >= 3.0 s on 0.5 s grid)


class MemorySampler:
    """Sample process RSS (including native BLAS) at 20 ms intervals."""
    def __enter__(self):
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.done = threading.Event()
        def sample():
            while not self.done.wait(.02):
                self.peak = max(self.peak,self.process.memory_info().rss)
        self.worker = threading.Thread(target=sample,daemon=True)
        self.worker.start()
        return self

    def __exit__(self,*exc):
        self.done.set()
        self.worker.join()
        self.peak = max(self.peak,self.process.memory_info().rss)


def atomic_file(path,binary,writer):
    options = {} if binary else dict(encoding="utf-8",newline="")
    name = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with open(name,"wb" if binary else "w",**options) as stream:
            writer(stream)
        os.replace(name,path)
    finally:
        name.unlink(missing_ok=True)


def dump_json(path,value):
    atomic_file(path,False,lambda f:json.dump(value,f,ensure_ascii=True,indent=2,allow_nan=False))


def build_observation_support(h):
    """Build exact integer 0.5 s Q0 tick observed_mask arrays per segment."""
    masks = {}
    summary = []
    for s in np.unique(h.segment_id):
        s_int = int(s)
        rows = h.segment_id == s_int
        ticks = h.q0_tick[rows].astype(np.int64)
        n_ticks = int(ticks[-1]) + 1
        obs_mask = np.zeros(n_ticks, dtype=bool)
        obs_mask[ticks] = True
        dt = np.diff(h.t_phys[rows])
        masks[f"observed_mask_{s_int}"] = obs_mask
        summary.append(dict(
            segment_id=s_int,
            n_observed=int(obs_mask.sum()),
            n_empty=int((~obs_mask).sum()),
            n_grid_ticks=n_ticks,
            duration_s=float(h.t_phys[rows][-1]),
            long_gap_threshold_s=LONG_GAP_SECONDS,
            n_long_gaps_gt_2p5s=int(np.count_nonzero(dt > LONG_GAP_SECONDS)),
            max_bracket_s=float(dt.max()) if len(dt) else 0.0,
        ))
    return masks, summary


def extended_fidelity_diagnostics(h, m, s0, g):
    """Framewise Na fidelity, near-ceiling unsaturated flank errors, and wide-clip regional residuals."""
    x = h.intensity.astype(float)
    rec = m["reconstructed"]
    wl = h.wavelengths
    fl = m["flags"]
    bad = (fl[0] & (2 | 4)) != 0
    # 1. Framewise Na fidelity on fully unclipped seg-0 rows (top-quartile continuum-subtracted area)
    na = (wl >= 584.0) & (wl <= 594.0)
    unsat0 = np.all(x < 65535.0, axis=1) & (h.segment_id == 0)
    w_na = wl[na]
    frac = (w_na - w_na[0]) / (w_na[-1] - w_na[0])
    i0, i1 = int(np.flatnonzero(na)[0]), int(np.flatnonzero(na)[-1])
    rb = (1.0 - frac)[None, :] * x[unsat0][:, [i0]] + frac[None, :] * x[unsat0][:, [i1]]
    pb = (1.0 - frac)[None, :] * rec[unsat0][:, [i0]] + frac[None, :] * rec[unsat0][:, [i1]]
    ra = np.trapezoid(np.maximum(x[unsat0][:, na] - rb, 0.0), w_na, axis=1)
    pa = np.trapezoid(np.maximum(rec[unsat0][:, na] - pb, 0.0), w_na, axis=1)
    topq = ra >= np.percentile(ra, 75.0)
    rel_err = np.abs(pa[topq] - ra[topq]) / np.maximum(ra[topq], 1.0)
    na_diag = dict(
        n_fully_unclipped_seg0=int(unsat0.sum()),
        n_top_quartile=int(topq.sum()),
        n_area_err_gt_20pct=int(np.count_nonzero(rel_err > 0.20)),
        pct_area_err_gt_20pct=float(100.0 * np.mean(rel_err > 0.20)) if topq.any() else 0.0,
        worst_pixel_abs_error=float(np.max(np.abs(x[unsat0][:, na] - rec[unsat0][:, na]))) if unsat0.any() else 0.0,
    )
    # 2. Near-ceiling unsaturated flank readings [64000, 65535) adjacent to 65535
    sat = x >= 65535.0
    adj = np.zeros_like(sat)
    adj[:, 1:] |= sat[:, :-1]
    adj[:, :-1] |= sat[:, 1:]
    flank = adj & (~sat) & (~bad[None, :]) & (x >= 64000.0)
    if flank.any():
        diff_f = rec[flank] - x[flank]
        sig_f = scale(x[flank], s0, g)
        z_f = diff_f / sig_f
        flank_diag = dict(
            n_pixels=int(flank.sum()),
            n_reconstructed_gt_65535=int(np.count_nonzero(rec[flank] > 65535.0)),
            n_overshoot_gt_5sigma=int(np.count_nonzero(z_f > 5.0)),
            n_undershoot_lt_neg5sigma=int(np.count_nonzero(z_f < -5.0)),
            n_overshoot_gt_5sigma_with_bit16=int(np.count_nonzero((z_f > 5.0) & ((fl[flank] & 16) != 0))),
            median_signed_diff_counts=float(np.median(diff_f)),
            p95_abs_diff_counts=float(np.percentile(np.abs(diff_f), 95.0)),
        )
    else:
        flank_diag = dict(n_pixels=0, n_reconstructed_gt_65535=0, n_overshoot_gt_5sigma=0,
                          n_undershoot_lt_neg5sigma=0, n_overshoot_gt_5sigma_with_bit16=0,
                          median_signed_diff_counts=None, p95_abs_diff_counts=None)
    # 3. Wide-clip regional UV/Vis/NIR observed-vs-fitted discrepancy (frames with n_sat >= 100)
    heavy = np.flatnonzero(sat.sum(axis=1) >= 100)
    regional = {}
    if len(heavy):
        for bname, lo_w, hi_w in (("uv_350_420", 350.0, 420.0), ("vis_420_700", 420.0, 700.0), ("nir_700_1000", 700.0, 1000.0)):
            cm = (wl >= lo_w) & (wl <= hi_w) & (~bad)
            sub_ok = (~sat[heavy][:, cm])
            if sub_ok.any():
                ad = np.abs(rec[heavy][:, cm][sub_ok] - x[heavy][:, cm][sub_ok])
                regional[bname] = dict(
                    n_frames=int(len(heavy)),
                    n_pixels=int(sub_ok.sum()),
                    median_abs_counts=float(np.median(ad)),
                    p95_abs_counts=float(np.percentile(ad, 95.0)),
                )
    return dict(framewise_na=na_diag, near_ceiling_flanks=flank_diag, wide_clip_regional=regional)


def save_model(h,m,route,tag):
    obs_masks, _ = build_observation_support(h)
    m.update(t_nominal=h.t_nominal,t_phys=h.t_phys,t_phys_continuous=h.t_phys_continuous,
             t_phys_lo=h.t_phys_lo,t_phys_hi=h.t_phys_hi,
             q0_tick=h.q0_tick,q0_empty_slots_before=h.q0_empty_slots_before,
             t_o2_clock=h.t_o2_clock,time_axis="t_phys_half_second_0p5s",
             q0_config=h.q0_timebase_meta["config"],
             q0_operational=h.q0_timebase_meta["operational"],
             q0_half_second_sha256=h.q0_timebase_meta["q0_half_second_sha256"],
             q0_handoff_sha256=h.q0_timebase_meta["q0_handoff_sha256"],
             sequence=h.sequence,interval_quality_flags=h.interval_quality_flags,
             att_idx=h.att_idx,heat_no=h.heat_no,source_sha256=h.provenance["source_sha256"],
             schema_version=2,degree=3,route=route,**obs_masks)
    path = MODELS/f"att{h.att_idx:02d}_{h.heat_no}_{tag}.npz"
    atomic_file(path,True,lambda f:np.savez(f,**m))
    evaluate = evaluate_routeB if route=="B" else evaluate_routeA
    err = 0.
    midpoint_min = np.inf
    midpoint_count = 0
    with np.load(path,allow_pickle=False) as disk:
        for s in np.unique(h.segment_id):
            rows = h.segment_id==s
            for wl,key in ((h.wavelengths,"reconstructed"),(COMMON,"common_grid_I")):
                pred = evaluate(disk,h.t_phys[rows],wl,s)
                err = max(err,float(np.max(abs(pred-disk[key][rows]))))
            # Segment membership is part of the evaluator contract.
            bounds = disk[f"knots_t_{s}"][[0,-1]]
            if route=="B":
                t = h.t_phys[rows]
                mid = evaluate(disk,(t[:-1]+t[1:])/2,(h.wavelengths[:-1]+h.wavelengths[1:])/2,s)
                assert np.isfinite(mid).all() and mid.min() >= -1e-9
                midpoint_min = min(midpoint_min,float(mid.min()))
                midpoint_count += mid.size
            else:
                mid = evaluate(disk,[np.mean(bounds)],[(wl[512]+wl[513])/2],s)
                assert np.isfinite(mid).all()
    assert np.isfinite(err) and err<1e-9, (path,err)
    return dict(filename=path.name,bytes=path.stat().st_size,max_reload_error=err,
                midpoint_minimum=midpoint_min if midpoint_count else None,midpoint_count=midpoint_count)


def evaluate_fit(h,m,f,route,s0,g,**opts):
    metrics = assess(h,m,benchmark(h,f,route,**opts),s0,g)
    metrics["known_mask"] = benchmark(h,f,route,known=True,**opts)
    return metrics


def assess(h,m,blind,s0,g,continuum_only=False):
    sat = h.intensity==65535
    pred = m["reconstructed"]
    metrics = dict(blind=blind,
                   peaks=peak_metrics(h,pred), residuals=residual_metrics(h,m,s0,g,continuum_only),
                   sat_max=float(pred[sat].max()) if sat.any() else None,
                   sat_median=float(np.median(pred[sat])) if sat.any() else None,
                   sat_above_pct=float(100*np.mean(pred[sat]>=65535)) if sat.any() else None,
                   min_native=float(pred.min()),negative_native_count=int((pred<0).sum()))
    if h.heat_no.startswith("6C"):
        frac = ((h.wavelengths[118]-h.wavelengths[117])/
                (h.wavelengths[120]-h.wavelengths[117]))
        def excess(x):
            return float(np.median(x[:,118]-(1-frac)*x[:,117]-frac*x[:,120]))
        raw,fit = excess(h.intensity),excess(pred)
        metrics["hot118"] = dict(raw_exc=raw,fit_exc=fit,reduction_pct=100*(1-abs(fit/raw)),
                                 reference_columns=[117,120])
    else:
        frac = ((h.wavelengths[1412]-h.wavelengths[1411])/
                (h.wavelengths[1413]-h.wavelengths[1411]))
        raw_bg = (1-frac)*h.intensity[:,1411].astype(float)+frac*h.intensity[:,1413].astype(float)
        raw = float(np.median(h.intensity[:,1412].astype(float)-raw_bg))
        fit_vs_raw = float(np.median(pred[:,1412]-raw_bg))
        fit_vs_fit = float(np.median(pred[:,1412]-(1-frac)*pred[:,1411]-frac*pred[:,1413]))
        metrics["hot1412"] = dict(raw_exc=raw,fit_exc_vs_raw_neighbors=fit_vs_raw,
                                  fit_exc_vs_fit_neighbors=fit_vs_fit,
                                  reduction_pct=100*(1-abs(fit_vs_raw/raw)),
                                  reference_columns=[1411,1413])
    peaks = [metrics["peaks"][k] for k in ("Na","K766","K770")]
    clean = metrics["blind"]["hold"]
    hot1412_info = metrics.get("hot1412")
    hot1412_ok = True if hot1412_info is None else (
        abs(hot1412_info["fit_exc_vs_raw_neighbors"]) <= 25.0 and hot1412_info["reduction_pct"] >= 90.0
    )
    metrics["acceptance"] = dict(clean=clean["rmse_over_sigma"]<3 and clean["medre_pct"]<2,
                                 artificial_clipping=metrics["blind"]["plateau"]["rel_l2"]<.08,
                                 peak_position_prominence_correlation=all(
                                     abs(p["shift_nm"])<=.7 and .9<=p["prom_ratio"]<=1.1
                                     and p["time_corr"]>=.99 for p in peaks),
                                 hot118=metrics.get("hot118",{}).get("reduction_pct",100)>=90,
                                 hot1412=hot1412_ok,
                                 saturation_warning=bool(sat.any() and metrics["sat_max"]>2.5*65535))
    return metrics


def passes(gates):
    return (all(gates[key] for key in ("clean","artificial_clipping",
                                       "peak_position_prominence_correlation","hot118","hot1412"))
            and not gates["saturation_warning"])


def prepare_comparison(h):
    """Share one spatial fit per dataset across the three temporal settings."""
    started = perf_counter()
    args = h.intensity,h.wavelengths,h.t_phys,h.segment_id
    prepared = prepare(h.intensity,h.wavelengths,h.segment_id)
    prep_time = perf_counter()-started
    ts = perf_counter()
    m,meta,state = fit_routeB_rflr_bspline(*args,prepared=prepared,common=False,nodal_only=True)
    fit_time = perf_counter()-ts
    f = fixture(h)
    blind = benchmark(h,f,"B",comparison=LAMBDAS)
    s0,g = meta["noise"]["sigma0"],meta["noise"]["g"]
    trials = {}
    for lam in LAMBDAS:
        temporal(m,state["scores"],h.t_phys,h.segment_id,lam,"B")
        m["reconstructed"] = grid(m,"B",h.wavelengths)
        trials[lam] = assess(h,m,blind[lam],s0,g,continuum_only=True)
    del m["reconstructed"]
    return dict(model=m,meta=meta,state=state,prepared=prepared,trials=trials,
                preparation_seconds=prep_time,fit_seconds=fit_time,elapsed=perf_counter()-started)


def select_global(comparisons):
    summary = {}
    for lam in LAMBDAS:
        heats = []
        for att,c in enumerate(comparisons,1):
            v = c["trials"][lam]
            ac = v["residuals"]["unclipped_continuum"]
            heats.append(dict(att_idx=att, acceptance=v["acceptance"],clean=v["blind"]["hold"],
                              artificial_clip_rel_l2=v["blind"]["plateau"]["rel_l2"],
                              peaks=v["peaks"],hot118=v.get("hot118"),sat_max=v["sat_max"],
                              sat_coverage_pct=v["sat_above_pct"],ac1_time=ac["ac1_time"],ac1_wl=ac["ac1_wl"]))
        summary[lam] = dict(heats=heats,all_pass=all(passes(h["acceptance"]) for h in heats),
                            mean_abs_ac1=float(np.mean([abs(h[k]) for h in heats for k in ("ac1_time","ac1_wl")])),
                            mean_heat_coverage_pct=float(np.mean([h["sat_coverage_pct"] for h in heats
                                                                  if h["sat_coverage_pct"] is not None])))
    base = summary[LAMBDAS[0]]
    eligible = [lam for lam in LAMBDAS[1:] if summary[lam]["all_pass"]
                and summary[lam]["mean_abs_ac1"] < base["mean_abs_ac1"]
                and summary[lam]["mean_heat_coverage_pct"] > base["mean_heat_coverage_pct"]]
    selected = min(eligible,key=lambda lam:summary[lam]["mean_abs_ac1"],default=LAMBDAS[0])
    return selected,summary


def run_heat(h,comparison,lam):
    total_start = perf_counter()
    args = h.intensity,h.wavelengths,h.t_phys,h.segment_id
    prepared = comparison["prepared"]
    prep_time = comparison["preparation_seconds"]
    f = fixture(h)
    expected = [118] if h.heat_no.startswith("6C") else [1412]
    assert prepared[1]["sensor"]["hot_primary"]==expected,(h.heat_no,prepared[1]["sensor"]["hot_primary"])
    _, obs_support_summary = build_observation_support(h)
    seg0 = h.segment_id == 0
    report = dict(att_idx=h.att_idx, heat_no=h.heat_no,n_rows=len(h.sequence),
                  segments=np.unique(h.segment_id,return_counts=True)[1].tolist(),
                  observation_support=obs_support_summary,
                  timebase=dict(
                      primary_axis="t_phys_half_second_0p5s",
                      seg0_t_nominal_s=float(h.t_nominal[seg0][-1]),
                      seg0_t_phys_s=float(h.t_phys[seg0][-1]),
                      seg0_t_phys_continuous_s=float(h.t_phys_continuous[seg0][-1]),
                      seg0_t_phys_lo_s=float(h.t_phys_lo[seg0][-1]),
                      seg0_t_phys_hi_s=float(h.t_phys_hi[seg0][-1]),
                      seg0_t_o2_clock_s=float(h.t_o2_clock[seg0][-1]),
                      seg0_empty_slots=int(h.q0_timebase_meta["seg0_empty_slots"]),
                      q0_config=h.q0_timebase_meta["config"],
                      q0_operational=h.q0_timebase_meta["operational"],
                      post_stop_segments=h.q0_timebase_meta["post_stop_segments"],
                  ),
                  breakpoints=h.breakpoints,timing_uncertain_jumps=h.timing_uncertain_jumps,
                  fixture=dict(start=f["start"],length=len(f["t"]),seed=20261126+h.att_idx,
                               scoring_sigma0=f["s0"],scoring_g=f["g"],artificial_plateaus=f["injected"]),
                  preparation_seconds=prep_time)
    ts = perf_counter()
    m,meta,state = (comparison.pop(k) for k in ("model","meta","state"))
    m["lam_t"] = lam
    temporal(m,state["scores"],h.t_phys,h.segment_id,lam,"B")
    certify_temporal_surface(m)
    m["reconstructed"] = grid(m,"B",h.wavelengths)
    m["common_grid_I"] = grid(m,"B",COMMON)
    bt = comparison["fit_seconds"]+perf_counter()-ts
    s0,g = meta["noise"]["sigma0"],meta["noise"]["g"]
    b = comparison["trials"][lam]
    b["residuals"] = residual_metrics(h,m,s0,g)
    b["known_mask"] = benchmark(h,f,"B",known=True,lam_t=lam)
    development = fixture(h,varied=True)
    b["development_varied_blind"] = dict(seed=development["seed"],
                                          **benchmark(h,development,"B",lam_t=lam))
    varied = fixture(h,varied=True,seed_base=20281126)
    b["varied_blind"] = dict(seed=varied["seed"],**benchmark(h,varied,"B",lam_t=lam))
    control = benchmark(h,varied,"B",lam_t=lam,repair_patches=False)
    b["varied_blind"]["same_fixture_without_patch_repair"] = {
        key:control[key] for key in ("block","hold","worst_block_rmse_over_sigma")}
    for d,(i,_,_,_,censor) in zip(meta["saturated_frames"],state["saturated"],strict=True):
        pred = m["reconstructed"][i,censor]
        pre = state["V"][censor]@state["scores"][i]
        d.update(post_stepB_max=float(pred.max()),sub_threshold_count=int((pred<65535).sum()),
                 max_deficit_sigma=float(max(0.,65535-pred.min())/scale(65535,s0,g)))
        for stage,vals in (("pre",pre),("post",pred)):
            deficit = (65535-vals)/scale(65535,s0,g)
            d[stage+"_deficit_counts"] = {str(k):int((deficit>k).sum()) for k in (0,1,3,5)}
    report["common_centroids"] = common_centroids(h,m)
    report["ablations"] = ablations(h,m,meta,state,prepared)
    b["extended_diagnostics"] = extended_fidelity_diagnostics(h,m,s0,g)
    b.update(runtime_s=bt,artifact=save_model(h,m,"B","routeB"),**meta)
    b["surface"] = dict(minimum_bezier_control=m["minimum_bezier_control"],
                        n_slope_limited_frames=m["n_slope_limited_frames"])
    b["bit_counts"] = {str(bit):int(np.count_nonzero(m["flags"]&bit)) for bit in (1,2,4,8,16,32)}
    report["routeB"] = b
    del m,state
    ts = perf_counter()
    m,_ = fit_routeA_tensor_bspline(*args,prepared=prepared)
    at = perf_counter()-ts
    a = evaluate_fit(h,m,f,"A",s0,g)
    a["extended_diagnostics"] = extended_fidelity_diagnostics(h,m,s0,g)
    a.update(runtime_s=at,artifact=save_model(h,m,"A","routeA"))
    a["bit_counts"] = {str(bit):int(np.count_nonzero(m["flags"]&bit)) for bit in (1,2,4,8,16,32)}
    report["routeA"] = a
    del m
    reasons = triggers(b,a)
    for key,value in b["acceptance"].items():
        if value != (key!="saturation_warning") and key not in reasons:
            reasons.append(key)
    report["fallback"] = dict(reasons=reasons,selected="routeB",paired={})
    if reasons:
        # The conditional candidate must clear all active warnings and
        # acceptance gates. Prefer the smaller repair if both qualify.
        for route,opts,tag in (("B",dict(rank=28,lam_t=lam),"routeB28"),("A",dict(irls=True),"routeA_irls")):
            if route=="B":
                alt,_,extra = fit_routeB_rflr_bspline(*args,prepared=prepared,**opts)
                del extra
            else:
                alt,_ = fit_routeA_tensor_bspline(*args,prepared=prepared,**opts)
            paired = evaluate_fit(h,alt,f,route,s0,g,**opts)
            warnings = triggers(paired,a)
            hold = paired["blind"]["hold"]
            clears = not warnings and passes(paired["acceptance"])
            # Require clean recovery non-inferiority and a win on the failing band.
            wins = True
            for line in ("Na","K766","K770"):
                if line in reasons:
                    orig,new = b["peaks"][line],paired["peaks"][line]
                    if orig["time_corr"]<.99:
                        wins &= new["time_corr"]>orig["time_corr"]
                    if not .9<=orig["prom_ratio"]<=1.1:
                        wins &= abs(new["prom_ratio"]-1)<abs(orig["prom_ratio"]-1)
            if "clean" in reasons:
                wins &= hold["rmse_over_sigma"]<b["blind"]["hold"]["rmse_over_sigma"]
            if "saturation" in reasons:
                wins &= paired["sat_max"]<b["sat_max"]
            paired["remaining_triggers"] = warnings
            paired["eligible"] = bool(clears and wins)
            if paired["eligible"] and report["fallback"]["selected"]=="routeB":
                paired["artifact"] = save_model(h,alt,route,tag)
                report["fallback"]["selected"] = tag
            report["fallback"]["paired"][tag] = paired
            del alt
    if reasons and report["fallback"]["selected"]=="routeB":
        raise ValueError(f"Attachment {h.att_idx}: no eligible route ({reasons})")
    report["heat_elapsed_s"] = comparison["elapsed"]+perf_counter()-total_start
    return report


def summary_row(r):
    tb = r["timebase"]
    row = dict(attachment=r["att_idx"],heat=r["heat_no"],rows=r["n_rows"],segments=len(r["segments"]),
               seg0_t_nominal_s=tb["seg0_t_nominal_s"],seg0_t_phys_s=tb["seg0_t_phys_s"],
               seg0_t_phys_lo_s=tb["seg0_t_phys_lo_s"],seg0_t_phys_hi_s=tb["seg0_t_phys_hi_s"],
               fallback_reasons="|".join(r["fallback"]["reasons"]),selected=r["fallback"]["selected"],
               peak_rss_mib=r["peak_rss_mib"],wave2_heat_s=r["heat_elapsed_s"])
    for route in ("routeB","routeA"):
        d = r[route]
        for key in ("runtime_s","sat_max","sat_above_pct","negative_native_count"):
            row[f"{route}_{key}"] = d[key]
        row[f"{route}_reload_error"] = d["artifact"]["max_reload_error"]
        for mode in ("known_mask","blind"):
            for part in ("hold","spikes","block","plateau"):
                for key in ("rmse_over_sigma","medre_pct","rel_l2"):
                    row[f"{route}_{mode}_{part}_{key}"] = d[mode][part][key]
            for key in ("mean_block_rmse_over_sigma","mean_block_medre_pct","worst_block_rmse_over_sigma","worst_block_medre_pct"):
                row[f"{route}_{mode}_{key}"] = d[mode][key]
        for line in ("Na","K766","K770"):
            for key,v in d["peaks"][line].items():
                row[f"{route}_{line}_{key}"] = v
        for stratum,metrics in d["residuals"].items():
            for key,v in metrics.items():
                row[f"{route}_{stratum}_{key}"] = v
    for mode,info in r["q3"].items():
        row["q3_"+mode+"_prefix_max_diff"] = info["max_absolute_difference"]
    abl = r["ablations"]
    for tag in ("secondary1150","healthy1143"):
        for key in ("default_neighbor_excess","masked_neighbor_excess","masked_minus_observed_mae"):
            row[tag+"_"+key] = abl.get(tag,{}).get(key)
    row["spill119_median_counts"] = abl.get("spill119_median_counts")
    row["clock_segment0_rel_l2"] = abl.get("clock",{}).get("relative_l2")
    for strength in ("0.5","1.0","2.0"):
        row["sat_max_prior_"+strength] = abl.get("real_saturation_priors",{}).get(strength,{}).get("max")
    for route in ("routeA","routeB"):
        row[route+"_hot118_reduction_pct"] = r[route].get("hot118",{}).get("reduction_pct")
        row[route+"_hot1412_reduction_pct"] = r[route].get("hot1412",{}).get("reduction_pct")
        row[route+"_hot1412_fit_exc_vs_raw"] = r[route].get("hot1412",{}).get("fit_exc_vs_raw_neighbors")
        row.update({route+"_gate_"+k:v for k,v in r[route]["acceptance"].items()})
    for line,v in r["common_centroids"].items():
        row.update({line+"_common_"+k:n for k,n in v.items()})
    return row


def main():
    MODELS.mkdir(parents=True,exist_ok=True)
    REPORTS.mkdir(parents=True,exist_ok=True)
    started = perf_counter()
    source_dir = Path(__file__).resolve().parent
    fingerprints = {name:hashlib.sha256((source_dir/name).read_bytes()).hexdigest()
                    for name in ("data_io.py","anomalies.py","reconstruct.py","causal_q3.py",
                                 "validate.py","run_q1.py")}
    with threadpool_limits(limits=2), MemorySampler() as overall:
        heats = [load_heat(idx) for idx in list_attachments()]
        comparisons = []
        for h in heats:
            with MemorySampler() as mem:
                c = prepare_comparison(h)
            c["peak_rss_mib"] = mem.peak/2**20
            comparisons.append(c)
        lam,comparison_summary = select_global(comparisons)
        print(f"Selected one global temporal penalty: {lam}",flush=True)
        reports,fold_arrays,sample_cache = [],{},{}
        for h,c in zip(heats,comparisons,strict=True):
            with MemorySampler() as mem:
                r = run_heat(h,c,lam)
                ts = perf_counter()
                r["q3"] = {}
                for mode in ("group","shared"):
                    info,payload = q3_fold(heats,h,mode,sample_cache)
                    r["q3"][mode] = info
                    fold_arrays.update({f"att{h.att_idx:02d}_{mode}_{k}":v for k,v in payload.items()})
                r["q3_seconds"] = perf_counter()-ts
                r["heat_elapsed_s"] += r["q3_seconds"]
            r["peak_rss_mib"] = max(mem.peak/2**20,c["peak_rss_mib"])
            c.clear()
            reports.append(r)
            print(f"Att {h.att_idx:02d} {h.heat_no} B/A clean RMS sigma "
                  f"{r['routeB']['blind']['hold']['rmse_over_sigma']:.3f}/"
                  f"{r['routeA']['blind']['hold']['rmse_over_sigma']:.3f}, "
                  f"triggers={r['fallback']['reasons']}, selected={r['fallback']['selected']}",flush=True)
            gc.collect()
        fold_file = MODELS/"q3_causal_demo_folds.npz"
        atomic_file(fold_file,True,lambda f:np.savez(f,**fold_arrays))
        registration = {}
        for line in ("Na","K766","K770"):
            registration[line] = {}
            for key in ("raw_centroid_nm","fit_centroid_nm"):
                means = [float(np.mean([r["common_centroids"][line][key] for r in reports
                                        if r["heat_no"].startswith(group)])) for group in ("6B","6C")]
                registration[line][key] = dict(mean_6B=means[0],mean_6C=means[1],delta_6C_minus_6B_nm=means[1]-means[0])
        threads = [dict(library=z["internal_api"],threads=z["num_threads"]) for z in threadpool_info()]
        solver_s = sum(r["routeB"]["runtime_s"]+r["routeA"]["runtime_s"]+r["preparation_seconds"] for r in reports)
    compute = dict(total_seconds_before_report_serialization=perf_counter()-started,
                   production_reconstruction_both_routes_seconds=solver_s,
                   sampled_process_peak_rss_mib=overall.peak/2**20,threads=threads,
                   peak_process_working_set_mib=getattr(psutil.Process().memory_info(),"peak_wset",overall.peak)/2**20)
    q0_meta0 = heats[0].q0_timebase_meta
    timebase_lineage = dict(
        source=q0_meta0["source"],
        continuous_source=q0_meta0["continuous_source"],
        q0_half_second_sha256=q0_meta0["q0_half_second_sha256"],
        q0_handoff_sha256=q0_meta0["q0_handoff_sha256"],
        timebase_mode=q0_meta0["timebase_mode"],
        q0_config=q0_meta0["config"],
        operational=q0_meta0["operational"],
        continuous_operational=q0_meta0["continuous_operational"],
        offline_only=True,
        seg0_policy="Q0 0.5 s calibrated grid (exact SHA-verified read from q0_half_second_row_mapping.csv)",
        seg1_policy="Q0 0.5 s calibrated grid (segment-local independent after stop-blow breakpoint)",
        t_phys_continuous_retained=True,
        t_nominal_retained=True,
        t_o2_clock_retained=True,
        q3_causal_isolated=True,
    )
    metrics = dict(schema_version=2,heats=reports,compute=compute,registration=registration,
                   timebase_lineage=timebase_lineage,
                   source_fingerprints=fingerprints,
                   global_temporal_comparison=dict(selected=lam,candidates=comparison_summary,
                       rule="Require all five gates on every heat, smaller equal-heat mean absolute continuum lag correlations and greater equal-heat clipped coverage than 0.0005; choose smallest mean absolute correlation."),
                   validation_protocol=dict(rmse_over_sigma="sqrt(mean(((prediction-target)/sigma(target))**2))",
                      medre_pct="100 * median(abs(error)/max(abs(target),1))",
                      fixture="240 contiguous mid-blow frames per heat on Q0 t_phys; identical seeded coordinates for both routes and mask modes",
                      synthetic_clip="Per-frame threshold chosen for target longest plateau. Depth above threshold is known only to scorer.",
                      bootstrap="Held-out cells are NaN before sensor detection, scale estimation and initialization.",
                      residuals="25-channel mask centered on true clips; adjacent valid pairs only and no cross-segment pairs.",
                      causal_prefix="Rows 0..31 checked on original, truncated and future/gas-overwritten stream per held-out heat.",
                      column_policy="1150 is tagged as suspect. True offset and target at that channel are not separately measured."))
    dump_json(REPORTS/"q1_validation_metrics.json",metrics)
    rows = [summary_row(r) for r in reports]
    def write_csv(f):
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    atomic_file(REPORTS/"q1_summary_table.csv",False,write_csv)
    targets = [dict(att_idx=h.att_idx,heat_no=h.heat_no,group=h.heat_no[:2],
                    co2_available=bool(np.isfinite(h.co2).all() and np.any(h.co2)),
                    co_available=bool(np.isfinite(h.co).all() and np.any(h.co)),
                    seg0_t_phys_s=h.q0_timebase_meta["seg0_t_phys_end_s"],
                    seg0_t_nominal_s=float(h.t_nominal[h.segment_id==0][-1]),
                    source_sha256=h.provenance["source_sha256"]) for h in heats]
    eligible = [v for v in targets if v["co2_available"] and v["co_available"]]
    obs_support_totals = dict(
        total_segments=sum(len(r["observation_support"]) for r in reports),
        total_observed_rows=sum(seg["n_observed"] for r in reports for seg in r["observation_support"]),
        total_empty_ticks=sum(seg["n_empty"] for r in reports for seg in r["observation_support"]),
        per_heat=[dict(att_idx=r["att_idx"], heat_no=r["heat_no"], segments=r["observation_support"]) for r in reports],
    )
    handoff = dict(schema_version=2,
                   offline="Interpolation is segment-local on Q0 0.5 s calibrated grid t_phys (seg 0 and seg 1). Values between recorded ticks, including empty Q0 slots, are model estimates. Stop-blow segments are evaluated independently with no cross-segment interpolation.",
                   online="CausalSpectralProjector.transform_frame accepts only the current native spectrum, wavelength grid and group (zero Q0/t_phys dependency).",
                   fold_file=fold_file.name,fold_keys="attNN_{group|shared}_{field}",common_wl_range_nm=COMMON[[0,-1]].tolist(),
                   exported_arrays="knots, coeff (mean then mode columns), score_sd, noise, native_wl_GROUP, bad_GROUP, train_ids, common_wl",
                   timing="Offline Q1 surfaces use latest Q0 0.5 s calibrated grid (q0_half_second_row_mapping.csv, matching Q2); continuous Q0 P0_IVS_Clock, t_nominal and legacy t_o2_clock are retained for reference. Q0 timebase is strictly offline_only and excluded from Q3 online projection.",
                   timebase_lineage=timebase_lineage,
                   observation_support=obs_support_totals,
                   labels="Observed gas series are eligible for supervised scoring. Retain valid zero measurements.",
                   score_units="Native modal scores z * score_sd, with z the prior-whitened coordinates.",
                   source_fingerprints=fingerprints,targets=targets,
                   eligible_heat_ids=[v["att_idx"] for v in eligible],
                   eligible_by_group={g:sum(v["group"]==g for v in eligible) for g in ("6B","6C")},
                   registration=registration,fold_checks=[dict(att_idx=r["att_idx"],**r["q3"]) for r in reports])
    dump_json(REPORTS/"q1_q3_handoff.json",handoff)
    print(json.dumps(compute),flush=True)


if __name__=="__main__":
    main()

