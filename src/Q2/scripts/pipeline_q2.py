"""Run the fused half-second Q2 pipeline: reconstruction, mechanisms, open-bound delay & Q3 handoff."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from delay_q2 import (
    run_delay_identification,
    synthetic_open_recovery,
    unconstrained_sliding_windows,
)
from plotting_q2 import (
    plot_all10_curves_2x3,
    plot_delay_validation_and_robustness,
    plot_dynamic_delay,
    plot_reconstruction_diagnostics,
    plot_relations_and_mechanisms,
)
from mechanisms_q2 import (
    analyze_cross_heat_relations,
    analyze_stage_mechanisms,
    gas_quantities,
)
from causal_q3_contract import build_q3_handoff
from events_q2 import estimate_delays
from startup_dose_q2 import add_conditional_delays, constant_flow_lookup, recorded_doses
from data_io_q2 import TICK_SECONDS, load_grid_segments
from reconstruct_q2 import evaluate_reconstruction, fit_segment_r1


PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]
RESULTS = PACKAGE / "results"
FIGURES = PACKAGE / "figures"
SIGNAL_COLS = ("q_O2", "V_O2", "q_CO2", "q_CO", "Q_CO2", "Q_CO")


def _mapping_provenance(mapping):
    if mapping is None:
        return None, None
    path = Path(mapping).resolve()
    name = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
    with path.open("rb") as stream:
        return name, hashlib.file_digest(stream, "sha256").hexdigest()


def _json_ready(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_ready(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _build_curve_frame(s, f):
    t = s.t
    grid = np.arange(int(round(t[-1] / TICK_SECONDS)) + 1) * TICK_SECONDS
    q_o2, v_o2 = f.o2(grid), f.o2.volume(grid)
    q_co2, q_co = f.co2(grid), f.co(grid)
    Q_co2, Q_co = f.co2.volume(grid), f.co.volume(grid)
    carbon, pcr, o_gas = gas_quantities(q_co2, q_co)
    return pd.DataFrame(dict(
        att=s.att, heat_no=s.heat_no, group=s.group, segment_id=s.segment_id,
        time_source=s.time_source, t_s=grid, observed=np.isin(grid, t),
        supported=s.supported(grid),
        q_O2=q_o2, V_O2=v_o2, q_CO2=q_co2, q_CO=q_co, Q_CO2=Q_co2, Q_CO=Q_co,
        q_C_gas=carbon, q_O_gas=o_gas, PCR=pcr, pcr_valid=np.isfinite(pcr),
    ))


def _oxygen_level_relations(curves):
    records = []
    for (att, segment), g in curves.loc[curves.observed].groupby(["att", "segment_id"]):
        for target in ("q_CO2", "q_CO", "Q_CO2", "Q_CO"):
            rho = (spearmanr(g.V_O2, g[target]).statistic
                   if g.V_O2.nunique() > 1 and g[target].nunique() > 1 else np.nan)
            records.append(dict(
                att=att, segment_id=segment, target=target, observed_rows=len(g),
                time_source=g.time_source.iloc[0], spearman_rho=rho,
            ))
    return pd.DataFrame(records)


def _flow_event_summary(events):
    interior = events.loc[events.event.eq("interior")].copy()
    edges = [0, 3, 4, 4.5, 5, np.inf]
    rows = []
    for gas, group in interior.groupby("gas"):
        bins = pd.cut(group.flow_after_m3_s, edges, right=False)
        for band in bins.cat.categories:
            candidates = group.loc[bins == band]
            usable = candidates.loc[candidates.status.isin(["identified", "identified_zero"])]
            per_heat = usable.groupby("attachment").observed_lag_s.median()
            rows.append(dict(
                gas=gas, flow_min_m3_s=band.left, flow_max_m3_s=band.right,
                source_events=len(candidates), identified_events=len(usable),
                contributing_heats=len(per_heat), median_heat_lag_s=per_heat.median(),
            ))
    return pd.DataFrame(rows)


def run(mapping=None, output=None, *, run_nominal_check=True):
    t0 = perf_counter()
    if output is not None:
        dest = Path(output)
        fig_dest = dest / "figures"
    else:
        dest = RESULTS
        fig_dest = FIGURES
    segments = load_grid_segments(mapping)
    fits = {}
    frames, events = [], []
    with threadpool_limits(limits=1, user_api="blas"):
        for s in segments:
            f = fit_segment_r1(s, refine_gas=True)
            fits[s.att, s.segment_id] = f
            frames.append(_build_curve_frame(s, f))
            events.extend(dict(e, time_source=s.time_source) for e in estimate_delays(s))

        curves = pd.concat(frames, ignore_index=True)
        if int(curves.observed.sum()) != sum(len(s.t) for s in segments):
            raise ValueError("Half-second output lost input observations")
        if not np.isfinite(curves[list(SIGNAL_COLS)].to_numpy()).all():
            raise ValueError("Non-finite reconstructed signals")

        # 1. Reconstruction benchmarks (R1 vs R2 holdouts, closure, step fidelity, 1/2/3-burst replay)
        recon_df, recon_detail = evaluate_reconstruction(segments, fits)

        # 2. Direct observable startup & interior events + startup-dose conditional lookup
        records = pd.DataFrame(events)
        doses = recorded_doses(segments, records)
        add_conditional_delays(curves, segments, doses)
        cond_lookup = constant_flow_lookup(doses)

        # 3. Open-bound physical dynamic delay identification (D1_plug + LOHO + 500-draw bootstrap)
        delay_res = run_delay_identification(segments, fits, bootstrap_draws=500, seed=2026)

        # 4. Open-lag unconstrained sliding-window flow-bin statistics (0..120 s)
        sliding_bins, sliding_trends = unconstrained_sliding_windows(curves)

        # 5. Open-bound synthetic recovery (0 s & >65 s included)
        synth_scores = synthetic_open_recovery(seeds=(17, 31, 53, 79))

        # 6. Dual-clock resilience check: verify uncalibrated nominal data does NOT collapse to ~0 s
        if run_nominal_check and mapping is not None:
            nom_segs = load_grid_segments(None)
            nom_fits = {(s.att, s.segment_id): fit_segment_r1(s, refine_gas=True)
                        for s in nom_segs if s.segment_id == 0}
            nominal_res = run_delay_identification(nom_segs, nom_fits, bootstrap_draws=200, seed=2026)
        else:
            nominal_res = delay_res

        # 7. Cross-heat LOHO relations, peak order, 20 s increments & Stage I/II/III mechanisms
        peaks_df, cross_heat_df, primary_curve = analyze_cross_heat_relations(curves)
        fold_d1_map = {att: fold["D1_plug"]["params"] for att, fold in delay_res["fold_params"].items()}
        mech_df, mech_details = analyze_stage_mechanisms(segments, fits, fold_d1_map)

        # 8. Causal Q2->Q3 handoff contract
        q3_handoff = build_q3_handoff(segments, delay_res)

    elapsed = perf_counter() - t0
    mapping_path, mapping_sha256 = _mapping_provenance(mapping)
    summary = dict(
        schema_version=2,
        pipeline="fused_half_second_open_bound_q2",
        time_source="ticks" if mapping is not None else "nominal",
        mapping_path=mapping_path,
        mapping_sha256=mapping_sha256,
        n_segments=len(segments),
        n_grid_rows=int(len(curves)),
        n_observed_rows=int(curves.observed.sum()),
        elapsed_seconds=round(elapsed, 2),
        reconstruction=dict(
            burst_summary=recon_detail["burst_summary"],
            step_1401_1402=recon_detail["step_1401_1402"],
            max_quadrature_rel_err=float(np.nanmax(recon_df[["o2_quadrature_relative", "co2_quadrature_relative", "co_quadrature_relative"]].to_numpy())),
            max_co_pre_onset_peak=float(np.nanmax(recon_df["co_pre_onset_peak"].to_numpy())),
        ),
        delay=dict(
            open_bounds=dict(tau_min_s=0.0, tau_max_s=120.0, V_eff_max_m3=360.0, T_lag_max_s=20.0, no_6_65_fence=True),
            best_all=delay_res["best_all"],
            loho_summary=delay_res["model_summary"],
            bootstrap={k: v for k, v in delay_res["bootstrap"].items() if k != "profiles"},
            nominal_resilience=dict(
                best_all=nominal_res["best_all"],
                loho_summary=nominal_res["model_summary"],
                tau_474_calibrated_s=float(delay_res["lookup_df"].loc[np.isclose(delay_res["lookup_df"].q_O2_m3_s, 4.74), "D1_plug_tau_ss_s"].iloc[0]),
                tau_474_nominal_s=float(nominal_res["lookup_df"].loc[np.isclose(nominal_res["lookup_df"].q_O2_m3_s, 4.74), "D1_plug_tau_ss_s"].iloc[0]),
            ),
            unconstrained_trends=sliding_trends,
            synthetic_recovery=synth_scores,
        ),
        q3_handoff_verification=q3_handoff["causal_prefix_verification"],
    )

    dest.mkdir(exist_ok=True, parents=True)
    fig_dest.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest) as temp:
        stage = Path(temp)
        tables = (
            ("curves", curves),
            ("reconstruction_metrics", recon_df),
            ("oxygen_relations", _oxygen_level_relations(curves)),
            ("oxygen_relations_peak_increment", peaks_df),
            ("oxygen_relations_cross_heat", cross_heat_df),
            ("mechanisms_summary", mech_df),
            ("delay_table", delay_res["lookup_df"]),
            ("delay_models_loho", delay_res["loho_df"]),
            ("delay_unconstrained_bins", sliding_bins),
            ("delay_events", records),
            ("delay_by_flow", _flow_event_summary(records)),
            ("startup_doses", doses),
            ("conditional_delay_at_flow", cond_lookup),
        )
        for name, table in tables:
            table.to_csv(stage / f"{name}.csv", index=False, float_format="%.10g")
        (stage / "q2_validation_summary.json").write_text(
            json.dumps(_json_ready(summary), indent=2, allow_nan=False), encoding="utf-8"
        )
        (stage / "q2_q3_handoff.json").write_text(
            json.dumps(_json_ready(q3_handoff), indent=2, allow_nan=False), encoding="utf-8"
        )
        for file in stage.iterdir():
            file.replace(dest / file.name)

    with TemporaryDirectory(dir=fig_dest) as temp_fig:
        fstage = Path(temp_fig)
        plot_all10_curves_2x3(curves, segments, fstage / "fig_q2_01_all10_6curves_2x3.pdf")
        plot_reconstruction_diagnostics(segments, fits, recon_df, recon_detail,
                                        fstage / "fig_q2_02_reconstruction_diagnostics.pdf")
        plot_relations_and_mechanisms(curves, cross_heat_df, primary_curve, mech_details,
                                      fstage / "fig_q2_03_oxygen_relations_and_mechanisms.pdf")
        plot_dynamic_delay(delay_res, curves, fits, sliding_bins, records, doses,
                           fstage / "fig_q2_04_dynamic_delay_tau_q.pdf")
        plot_delay_validation_and_robustness(delay_res, nominal_res, synth_scores, records, cond_lookup,
                                             fstage / "fig_q2_05_delay_validation_and_robustness.pdf")
        for file in fstage.iterdir():
            file.replace(fig_dest / file.name)

    p_d1 = delay_res["best_all"]["D1_plug"]
    print(
        f"Fused Q2 complete ({elapsed:.1f}s): {len(segments)} segments, {len(curves)} grid rows, "
        f"D1_plug={p_d1} | nominal tau(4.74)={summary['delay']['nominal_resilience']['tau_474_nominal_s']:.2f}s. "
        f"Results: {dest} | Figures: {fig_dest}"
    )
    return summary
