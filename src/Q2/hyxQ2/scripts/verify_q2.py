"""Regression and integrity checks for the fused open-bound half-second Q2 pipeline."""
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from delay_q2 import synthetic_open_recovery
from events_q2 import estimate_delays
from startup_dose_q2 import passage_bounds
from data_io_q2 import make_grid_segment


PACKAGE = Path(__file__).resolve().parents[1]
RESULTS = PACKAGE / "results"
FIGURES = PACKAGE / "figures"


class FusedQ2Tests(unittest.TestCase):
    def test_optional_ticks(self):
        signals = ([0, 1, 4, 5], [1] * 4, [2] * 4)
        nominal = make_grid_segment(*signals)
        explicit = make_grid_segment(*signals, ticks=[10, 11, 12, 13])
        np.testing.assert_array_equal(nominal.t, explicit.t)
        self.assertEqual(estimate_delays(nominal), estimate_delays(explicit))
        g = make_grid_segment(*signals, ticks=[10, 11, 14, 15])
        np.testing.assert_array_equal(g.t, [0, 0.5, 2.0, 2.5])
        lo, hi = passage_bounds(g, 3.0)
        np.testing.assert_equal(lo, [0.5, 0.0, np.nan, np.nan])
        np.testing.assert_equal(hi, [2.0, 1.5, np.nan, np.nan])
        with self.assertRaises(ValueError):
            make_grid_segment(*signals, ticks=[0, 1, 1, 2])

    def test_zero_and_long_event_lags(self):
        t = np.arange(0.0, 401.0, 0.5)
        volume = 2 * t + 3 * np.maximum(t - 111, 0.0)
        for delay in (0.0, 83.5):
            with self.subTest(delay=delay):
                gas = 1.0 + 2 * (t >= 111 + delay)
                rows = estimate_delays(make_grid_segment(volume, gas, gas))
                hits = [r for r in rows if r["event"] == "interior" and r["gas"] == "CO2"
                        and r["observed_lag_s"] is not None]
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0]["observed_lag_s"], delay)

    def test_flat_channel_has_no_estimated_lag(self):
        t = np.arange(0.0, 401.0, 0.5)
        volume = t + np.maximum(t - 111, 0.0)
        baseline = np.ones_like(t)
        rows = estimate_delays(make_grid_segment(volume, baseline, baseline))
        self.assertTrue(all(row["observed_lag_s"] is None for row in rows))

    def test_open_bound_synthetic_recovery_zero_and_gt65(self):
        scores = synthetic_open_recovery(seeds=(17,))
        by_case = {r["case"]: r for r in scores}
        # Zero-lag truth recovered near 0 s (proves no 6 s floor)
        self.assertLess(abs(by_case["D0_const_zero"]["tau_474_est"] - 0.0), 1.5)
        # Long plug-flow truth (>65 s) recovered accurately (proves no 65 s cap)
        self.assertGreater(by_case["D1_plug_long_gt65"]["tau_474_est"], 68.0)
        self.assertLess(abs(by_case["D1_plug_long_gt65"]["tau_474_est"] - by_case["D1_plug_long_gt65"]["tau_474_true"]), 2.5)
        # Zero false-positive slope on constant truths
        self.assertFalse(by_case["D0_const_pos"]["false_positive_slope"])
        self.assertFalse(by_case["D0_const_zero"]["false_positive_slope"])

    def test_published_calibrated_outputs_and_nominal_resilience(self):
        if not (RESULTS / "q2_validation_summary.json").exists():
            self.skipTest("Run run_q2.py first")
        summary = json.loads((RESULTS / "q2_validation_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["delay"]["open_bounds"]["no_6_65_fence"])
        # Calibrated and uncalibrated nominal both remain physically positive (no 0 s collapse!)
        self.assertGreater(summary["delay"]["nominal_resilience"]["tau_474_calibrated_s"], 20.0)
        self.assertGreater(summary["delay"]["nominal_resilience"]["tau_474_nominal_s"], 20.0)
        # Q3 causal prefix verification passed with zero mismatches
        self.assertTrue(summary["q3_handoff_verification"]["passed"])
        self.assertEqual(summary["q3_handoff_verification"]["bit_mismatches"], 0)
        # All 5 English-annotated 300-DPI PNGs exist and are non-empty
        for name in (
            "fig_q2_01_all10_6curves_2x3.png",
            "fig_q2_02_reconstruction_diagnostics.png",
            "fig_q2_03_oxygen_relations_and_mechanisms.png",
            "fig_q2_04_dynamic_delay_tau_q.png",
            "fig_q2_05_delay_validation_and_robustness.png",
        ):
            p = FIGURES / name
            self.assertTrue(p.exists() and p.stat().st_size > 20_000, f"Missing/tiny figure {name}")
        # 10/10 heats CO2 peaks before CO
        peaks = pd.read_csv(RESULTS / "oxygen_relations_peak_increment.csv")
        p_co2 = peaks.loc[peaks.target.eq("q_CO2")].set_index("att")["peak_oxygen_share"]
        p_co = peaks.loc[peaks.target.eq("q_CO")].set_index("att")["peak_oxygen_share"]
        self.assertTrue((p_co2 < p_co).all())


if __name__ == "__main__":
    unittest.main()
