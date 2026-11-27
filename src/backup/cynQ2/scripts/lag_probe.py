"""Run on the unmodified three process-channel records before fitting response delays."""
from pathlib import Path
import json
from itertools import groupby

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "lag"


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    data = pd.read_csv(ROOT / "results" / "signals" / "raw.csv")
    rows = []
    for number, frame in data.groupby("attachment"):
        o = frame.oxygen_raw.to_numpy()
        record = {
            "attachment": int(number),
            "initial_oxygen_m3": o[0],
            "recorded_first_20s_q": (o[40] - o[0]) / 20,
            "longest_constant_counter_s": 0.5 * max(
                sum(1 for _ in members)
                for flat, members in groupby(np.diff(o) == 0) if flat
            ),
        }
        for gas in ("co2", "co"):
            y = frame[gas + "_raw"].to_numpy()
            active = y >= np.median(y[:10]) + 1.0
            first = np.flatnonzero(np.convolve(active, np.ones(7), mode="valid") == 7)[0]
            record[gas + "_threshold_s"] = first * 0.5
            record[gas + "_oxygen_at_threshold_m3"] = o[first] - o[0]
        rows.append(record)
    pd.DataFrame(rows).to_csv(OUT / "pre_fit_event_probe.csv", index=False)
    design = {
        "data": "ten raw three-channel attachment records; nominal sampling 0.5 s",
        "observed": "Early records show oxygen delivery in all heats; the first counter is zero for attachments 7 and 8. Maximum unchanged counter span <= 1.5 s; no independently bracketed pre-blow platform and full blow-on/off transition. Attachment 5 uniquely high initial q.",
        "primary_marker": "first three-second sustained 1.0 m3/s rise above first 5 s median, separately for CO2 and CO",
        "candidates": ["constant time to startup marker", "constant effective consumed oxygen to startup marker"],
        "validation": "leave one entire heat out, absolute error of predicted crossing time, repeat after removing attachment 5; threshold and persistence sensitivity",
        "interior_check": "cross-heat predictive skill for gas band-pass deviations from oxygen-flow fluctuations, comparing no flow, zero lag, constant startup lag and dose-transfer lag on common observed time points",
        "interpretation": "Startup marker is process and instrument response time relative to first recorded sample. Uncorroborated extension to the interior is a scenario. Gas generation and duct transport separately unidentifiable.",
    }
    (OUT / "pre_fit_design.json").write_text(json.dumps(design, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
