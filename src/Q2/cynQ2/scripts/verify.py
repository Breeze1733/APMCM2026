"""Independently check all delivered coordinates, mass balance, curves, and held-out metrics."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from oxygen_input import HEAT1_CORRECTED_SHA256

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results"


def main():
    signals = pd.read_csv(RESULT / "signals/series.csv")
    knots = pd.read_csv(RESULT / "signals/knots.csv")
    source = pd.read_csv(RESULT / "signals/sources.csv")
    assert len(source) in (10, 11) and source.used.sum() == 10
    assert source.loc[source.used & (source.attachment == 1), 'sha256'].item() == HEAT1_CORRECTED_SHA256
    assert (signals.groupby("attachment").t.apply(lambda t: np.allclose(np.diff(t), .5))).all()
    assert signals.attachment.nunique() == 10 and not signals.duplicated(["heat", "t"]).any()
    assert all((signals[k] >= 0).all() for k in ("q", "co2", "co", "e_co2", "e_co"))
    assert np.array_equal(signals.groupby("attachment").size(), source.loc[source.used].sort_values("attachment").rows)
    assert signals.loc[signals.attachment == 1, "co"].max() > 0
    arrival = pd.read_csv(RESULT / "lag/nominal_alignment.csv")
    lag = pd.read_csv(RESULT / "lag/flow_delay.csv")
    doses = lag.groupby("gas").dose_m3.first()
    max_arrival_approx_s = 0.
    summary = []
    max_o_err, max_g_err = 0., 0.
    for a, one in signals.groupby("attachment"):
        summary.append({"attachment": a, "heat": one.heat.iloc[0], "frames": len(one),
                        "end_s": one.t.iloc[-1], "segments": one.segment.nunique(),
                        "delta_O_m3": one.oxygen.iloc[-1] - one.oxygen.iloc[0],
                        "E_CO2_m3": one.e_co2.iloc[-1], "E_CO_m3": one.e_co.iloc[-1]})
        for seg, group in one.groupby("segment"):
            dense = knots[(knots.attachment == a) & (knots.segment == seg)]
            oxygen = np.trapezoid(dense.q, dense.t)
            max_o_err = max(max_o_err, abs(oxygen - (group.oxygen.iloc[-1] - group.oxygen.iloc[0])))
            for gas in ("co2", "co"):
                target = group.oxygen.to_numpy() + doses[gas]
                subset = arrival[(arrival.attachment == a) & (arrival.segment == seg)]
                approximate = subset[gas + "_arrival_s"].to_numpy()
                valid = np.isfinite(approximate)
                if valid.any():
                    v, q, t = (dense[k].to_numpy() for k in ("oxygen", "q", "t"))
                    idx = np.clip(np.searchsorted(v, target[valid], side="right") - 1, 0, len(t)-2)
                    residual = target[valid] - v[idx]
                    slope = (q[idx+1] - q[idx]) / (t[idx+1] - t[idx])
                    exact = t[idx] + 2*residual / (q[idx] + np.sqrt(q[idx]**2 + 2*slope*residual))
                    max_arrival_approx_s = max(max_arrival_approx_s, np.max(abs(exact - approximate[valid])))
                increments = .5 * np.diff(group.t) * (group[gas].to_numpy()[1:] + group[gas].to_numpy()[:-1])
                expected = group["e_" + gas].iloc[0] + np.r_[0., increments.cumsum()]
                max_g_err = max(max_g_err, np.max(abs(expected - group["e_" + gas])))
    assert max_o_err < 1e-5 and max_g_err < 1e-5
    for _, rows in lag.groupby("gas"):
        assert np.allclose(rows.flow_m3s * rows.nominal_delay_s, rows.dose_m3)
        assert (np.diff(rows.sort_values("flow_m3s").nominal_delay_s) < 0).all()
        assert rows.early_effective_q_anchor_heats.sum() == 10
    relation = pd.read_csv(RESULT / "relations/loho_summary.csv")
    relation = relation[relation.dx == 100]
    assert relation.n_scored.nunique() == 1
    agg = pd.DataFrame(summary)
    events = pd.read_csv(RESULT / "lag/onset_markers.csv")
    events = events[(events.threshold_m3_per_s == 1) & (events.persistence_s == 3) & ~events.raw]
    event_table = events.pivot(index="attachment", columns="gas", values="observed_marker_s").rename(columns={"co2": "CO2_start_response_s", "co": "CO_start_response_s"})
    agg = agg.join(event_table, on="attachment")
    agg.to_csv(RESULT / "heat_summary.csv", index=False, float_format="%.8f")
    out = ROOT / "robustness/Q2"
    out.mkdir(exist_ok=True, parents=True)
    tests = {"raw_and_segments": {"status": "PASS", "frames": len(signals), "heats": len(agg), "segments": int(agg.segments.sum())},
             "volume_check_exported_csv": {"status": "PASS", "oxygen_max_abs_m3": max_o_err, "gas_max_abs_m3": max_g_err, "sources":["results/signals/knots.csv","results/signals/series.csv"]},
             "relations": {"status":"CONDITIONAL","n_common":int(relation.n_scored.iloc[0]),"common_oxygen_range_m3":[0,3300],"metrics":"results/relations/loho_summary.csv","limitation":"Cumulative trends share a clock; CO2 total is fit at least as well by time alone."},
             "delay_by_flow": {"status":"CONDITIONAL","positive_monotone_scenarios":True,"sources":["results/lag/onset_validation.csv","results/lag/interior_validation.csv","results/optical/flow_folds.csv"],"limitation":"Form-constrained onset response; no independent physical delay label or stable interior advantage."},
             "maximum_linear_inverse_timing_error_s":max_arrival_approx_s,
             "observed_total_m3":agg[["E_CO2_m3","E_CO_m3"]].sum().round(5).to_dict()}
    (out / "q2_robustness_summary.json").write_text(json.dumps(tests, indent=2), encoding="utf-8")
    print(json.dumps(tests["volume_check_exported_csv"]))


if __name__ == "__main__":
    main()
