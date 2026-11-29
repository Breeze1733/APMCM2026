"""Diagnose half-second differencing and the recording-clock assumption on original readings."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = pd.read_csv(ROOT / "results/signals/raw.csv")
    rows = []
    for a, g in data.groupby("attachment"):
        v = g.oxygen_raw.to_numpy()
        t = g.t.to_numpy()
        diff = np.diff(v)
        times = np.interp([700, 2700], v, t)
        above = np.flatnonzero(g.co2_raw > 5)
        fractions = np.mean(diff == 0)
        # Constant denominator response contrasts the hypothesis of one common physical time base.
        rows.append(dict(attachment=int(a), frames=len(t), zero_diff_fraction=float(fractions),
                         time_700_to_2700_s=float(np.diff(times)[0]),
                         start_to_first_co2_above_5_s=float(t[above[0]]),
                         max_raw_diff_rate=float(2*max(diff))))
    out = ROOT / "methods/Q2/probes"
    out.mkdir(exist_ok=True, parents=True)
    report = dict(source="results/signals/raw.csv", unit="nominal s, m³, m³/s",
                  purpose="Before selecting the final method, contrast direct derivatives and between-heat clock consistency.",
                  finding="Frequent repeated counts generate artificial zero flow after half-second differencing. Heat 5 traverses a fixed oxygen interval unusually fast; retain it and additionally assess leverage.",
                  event_caution="Time since the first record to a concentration threshold mixes process and gas transport.",
                  heat_profiles=rows)
    (out / "risk_probe_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
