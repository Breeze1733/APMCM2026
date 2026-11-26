"""Check direction and the effect of searching only positive lags, without using external estimates.

A window-order control preserves each complete receiver block but pairs it with
a different source window in the same heat. It diagnoses specificity to timing
and is neither a confidence interval nor a transport-delay calibration.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend

HERE = Path(__file__).resolve().parent
DT = 0.5
SPAN = round(150 / DT) + 1
RADIUS = round(90 / DT)
STEP = round(30 / DT)
REPEATS = 5000
SEED = 20261126


def correlation_profile(x, y):
    """Windowwise Pearson correlation after separate linear detrending."""
    n = len(x)
    residual = detrend(x)
    axis = np.arange(n) - (n - 1) / 2
    y = y - np.mean(y)
    totals = np.correlate(y, np.ones(n))
    power = np.correlate(y * y, np.ones(n)) - totals**2 / n
    power -= np.correlate(y, axis)**2 / (axis @ axis)
    den = np.sqrt(np.maximum(power, 0) * (residual @ residual))
    return np.divide(np.correlate(y, residual), den, out=np.full(len(den), np.nan), where=den > 1e-8)


def shifted_pairs(q, y):
    starts = np.arange(0, len(q) - SPAN - RADIUS + 1, STEP)
    heat_medians, peak_strength = [], []
    for shift in range(len(starts)):
        lags, peaks = [], []
        for start, shifted in zip(starts, np.roll(starts, -shift)):
            r = correlation_profile(q[start:start + SPAN], y[shifted:shifted + SPAN + RADIUS])
            i = np.nanargmax(r)
            lags.append(i * DT)
            peaks.append(r[i])
        heat_medians.append(np.median(lags))
        peak_strength.append(np.median(peaks))
    return np.array(heat_medians), np.array(peak_strength)


def forward_backward(q, y, synthetic=False):
    results = []
    # Positive control uses a copy of q delayed by 30 s; avoid padded samples.
    start_min = RADIUS + (round(30 / DT) if synthetic else 0)
    for start in range(start_min, len(q) - SPAN - RADIUS + 1, STEP):
        r = correlation_profile(q[start:start + SPAN], y[start - RADIUS:start + SPAN + RADIUS])
        left, right = np.nanmax(r[:RADIUS]), np.nanmax(r[RADIUS + 1:])
        results.append((right - left, (np.nanargmax(r) - RADIUS) * DT))
    return np.array(results)


def main():
    signals = pd.read_csv(HERE.parents[1] / "results/signals/series.csv")
    rng = np.random.default_rng(SEED)
    summaries, details = [], []
    for channel in ["co2", "co"]:
        shifted_lags, shifted_r, gains, positive_control = [], [], [], []
        for heat, frame in signals[signals.segment == 1].groupby("attachment"):
            q = frame.q.to_numpy()
            y = frame[channel].to_numpy()
            lags, peaks = shifted_pairs(q, y)
            shifted_lags.append(lags)
            shifted_r.append(peaks)
            both = forward_backward(q, y)
            gain = np.mean(both[:, 0])
            gains.append(gain)
            synthetic = np.roll(q, round(30 / DT))
            reference = forward_backward(q, synthetic, synthetic=True)
            positive_control.extend(reference[:, 1])
            details.append(dict(gas=channel, heat=heat, positive_windows=len(lags), symmetric_windows=len(both),
                                matched_median_lag_s=lags[0], matched_median_r=peaks[0],
                                signed_peak_advantage=gain, positive_wins=int((both[:, 0] > 0).sum())))
        # Draw one non-identity cyclic permutation per heat; all offsets keep the receiver block intact.
        placebo_lags, placebo_strength = [], []
        for lags, peaks in zip(shifted_lags, shifted_r):
            offset = rng.integers(1, len(lags), REPEATS)
            placebo_lags.append(lags[offset])
            placebo_strength.append(peaks[offset])
        null = np.median(placebo_lags, axis=0)
        null_r = np.median(placebo_strength, axis=0)
        summaries.append(dict(gas=channel,
            paired_median_lag_s=np.median([v[0] for v in shifted_lags]),
            wrong_window_median_s=np.median(null), wrong_window_p05_s=np.quantile(null,.05), wrong_window_p95_s=np.quantile(null,.95),
            paired_peak_r=np.median([v[0] for v in shifted_r]), wrong_window_peak_r=np.median(null_r),
            positive_peak_stronger_heats=int((np.array(gains)>0).sum()), heats=len(gains),
            typical_positive_minus_negative_r=np.median(gains),
            synthetic_30s_recovered=int(np.sum(np.isclose(positive_control,30))), synthetic_control_windows=len(positive_control)))
    table = pd.DataFrame(summaries)
    table.to_csv(HERE / "direction_control.csv", index=False)
    pd.DataFrame(details).to_csv(HERE / "direction_by_heat.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
