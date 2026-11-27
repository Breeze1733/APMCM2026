"""Causal Q2->Q3 handoff contract with strict prefix-replay zero-leakage verification."""
from dataclasses import asdict
import numpy as np

from delay_q2 import Plug


def causal_backward_features(t, cum_o2, co2, co, plug: Plug, window_s=6.0):
    """Strictly causal receipt-time features using ONLY observations <= current index."""
    n = len(t)
    q_back = np.full(n, np.nan, dtype=float)
    tau_cond = np.full(n, np.nan, dtype=float)
    for k in range(n):
        j = int(np.searchsorted(t[:k + 1], t[k] - window_s, side="left"))
        dt = t[k] - t[j]
        if dt >= 1.0:
            q_back[k] = max(0.0, (cum_o2[k] - cum_o2[j]) / dt)
            tau_cond[k] = float(plug.tau(q_back[k]))
    return np.column_stack([t, cum_o2, co2, co, q_back, tau_cond])


def build_q3_handoff(segments, delay_result):
    """Build Q2->Q3 contract and verify zero bit-mismatch across prefix cutoffs."""
    p_all = Plug(**delay_result["best_all"]["D1_plug"])
    prefix_checks = 0
    bit_mismatches = 0
    heat_meta = []

    for s in segments:
        if s.segment_id != 0:
            continue
        full = causal_backward_features(s.t, s.cum_o2, s.co2, s.co, p_all)
        # Verify strict prefix causality at 25 evenly spaced cutoffs + final row per heat
        cutoffs = np.unique(np.r_[np.linspace(1, len(s.t), 25, dtype=int), len(s.t)])
        for m in cutoffs:
            sub = causal_backward_features(s.t[:m], s.cum_o2[:m], s.co2[:m], s.co[:m], p_all)
            equal = np.array_equal(full[:m], sub, equal_nan=True)
            prefix_checks += 1
            if not equal:
                bit_mismatches += 1
        heat_meta.append(dict(
            att=s.att, heat_no=s.heat_no, time_source=s.time_source,
            n_rows=int(len(s.t)), duration_s=float(s.t[-1]),
            end_cum_o2_m3=float(s.cum_o2[-1]),
            fold_D1_plug=delay_result["fold_params"][s.att]["D1_plug"]["params"],
        ))

    if bit_mismatches != 0:
        raise AssertionError(f"Causal prefix check failed with {bit_mismatches} mismatches")

    return dict(
        schema_version=2,
        model="fused_half_second_open_bound_D1_plug",
        offline_only_warning="Calibrated Q0 half-second ticks and spline reconstructions are for offline training/alignment only; real-time Q3 inference must use causal receipt-time features.",
        global_D1_plug=asdict(p_all),
        online_causal_feature_names=[
            "t_receipt_s", "cum_o2_m3", "co2_m3_s", "co_m3_s",
            "q_o2_backward_6s_m3_s", "conditional_tau_ss_s",
        ],
        causal_prefix_verification=dict(
            checked_cutoffs=int(prefix_checks),
            bit_mismatches=int(bit_mismatches),
            passed=True,
        ),
        heats=heat_meta,
    )
