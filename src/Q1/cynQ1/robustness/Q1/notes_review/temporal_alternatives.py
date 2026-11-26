"""Compare two options from the supplied Q1 notes on the existing held-out observations.

The gas-station note does not specify an axis/window/cutoff for MAD detection. The
9-frame time-only Hampel settings are explicit experimental choices. A further
7-frame / factor-three setting checks a value given by the separate 小达人 note.
The gas-station note does specify the
priority of the interpolation axes. No unquantified final smoothing is introduced.
Run from any directory: python .../notes_review/temporal_alternatives.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[2]
sys.path.insert(0, str(PROJECT / "scripts"))
from reconstruct import detect, repair
from validate import CENTRES, SEED, interior, make_masks, structures, window_bounds


def time_first_repair(t, wavelength, observed, mask):
    """Interpolate masked points in time, then fill wholly unobserved columns in wavelength."""
    out = observed.copy()
    valid = ~mask & np.isfinite(observed)
    good_columns = valid.any(axis=0)
    if not good_columns.any():
        raise ValueError("No data support this window")
    for j in np.flatnonzero(mask.any(axis=0) & good_columns):
        anchors = valid[:, j]
        out[~anchors, j] = np.interp(t[~anchors], t[anchors], observed[anchors, j])
    if not good_columns.all():
        for i in range(len(t)):
            out[i, ~good_columns] = np.interp(wavelength[~good_columns], wavelength[good_columns], out[i, good_columns])
    return out


def time_hampel(raw, factor, frames=9):
    """Centered exact sliding MAD of each column; withhold judgment at its boundaries."""
    if frames < 3 or frames % 2 != 1:
        raise ValueError("Hampel window width must be odd and at least three")
    radius = frames // 2
    windows = sliding_window_view(raw, frames, axis=0)
    median = np.median(windows, axis=-1)
    mad = np.median(np.abs(windows - median[:, :, None]), axis=-1)
    flags = np.zeros(raw.shape, dtype=bool)
    flags[radius:-radius] = np.abs(raw[radius:-radius] - median) > factor * np.maximum(1.0, 1.4826 * mad)
    return flags & (raw < 65535)


def h6_frame_audit():
    """Complete attachment 6, retaining full per-frame evidence for the two time-only rules."""
    with np.load(PROJECT / "data" / "heat06.npz") as data:
        raw, t = data["intensity"], data["t"]
    with np.load(PROJECT / "data" / "surface06.npz") as final:
        current = final["mask"]
    tested = np.zeros(raw.shape, dtype=bool)
    tested[4:-4] = True  # Time-window support. All physical wavelength channels are observed.
    rows = np.median(raw, axis=1)
    evidence = {"sequence": np.arange(1,len(t)+1), "time_s": t, "median_intensity": rows,
                "original_ceiling_count": (raw == 65535).sum(axis=1),
                "current_full_count": current.sum(axis=1), "tested_frame": tested[:,0]}
    for cutoff in (3, 6):
        flags = np.zeros(raw.shape, dtype=bool)
        for start in range(0, raw.shape[1], 128):
            stop = min(start+128, raw.shape[1])
            flags[:,start:stop] = time_hampel(raw[:,start:stop].astype(np.float64), cutoff)
        counts = flags.sum(axis=1)
        large = counts >= .25 * raw.shape[1]
        high = np.zeros_like(counts)
        low = np.zeros_like(counts)
        high[1:-1] = (flags[1:-1] & (raw[1:-1] > np.maximum(raw[:-2], raw[2:]))).sum(axis=1)
        low[1:-1] = (flags[1:-1] & (raw[1:-1] < np.minimum(raw[:-2], raw[2:]))).sum(axis=1)
        evidence[f"hampel{cutoff}_flags"] = counts
        evidence[f"hampel{cutoff}_flags_above_adjacent_frames"] = high
        evidence[f"hampel{cutoff}_flags_below_adjacent_frames"] = low
        evidence[f"hampel{cutoff}_flags_also_current"] = (flags & current).sum(axis=1)
        peak = int(np.argmax(counts))
        print(f"H6 k={cutoff}: {counts.sum()} flags, {large.sum()} frames each flag >=25% of channels, "
              f"containing {counts[large].sum()} flags; {np.sum(flags & current)} also current. "
              f"Most flagged at {t[peak]}s: {counts[peak]}, above both neighbor frames={high[peak]}, "
              f"below both={low[peak]}, frame medians about peak={rows[peak-1:peak+2]}")
    pd.DataFrame(evidence).to_csv(OUT / "heat06_temporal_flags.csv", index=False)


def run():
    repair_rows, flags_rows = [], []
    for heat in range(1, 11):
        with np.load(PROJECT / "data" / f"heat{heat:02}.npz") as d:
            time, wave, signal = d["t"], d["wavelength"], d["intensity"]
        for idx, frac in enumerate(CENTRES):
            sl = window_bounds(time, frac)
            t, raw = time[sl], signal[sl].astype(np.float64)
            valid = np.isfinite(raw) & (raw >= 0)
            eligible = valid & (raw < 65535)
            region = interior(raw.shape) & valid
            peaks, jumps = structures(raw, valid, region)
            row_ids = dict(heat=heat, window=idx+1, start_s=t[0], end_s=t[-1])
            count_by_area = {"all": region, "persistent_peak": peaks, "coherent_frame": jumps}
            for name, frames, factor, flags in (("current", None, None, detect(raw) != 0),
                                ("time_hampel_3", 9, 3.0, time_hampel(raw, 3.0)),
                                ("time_hampel_6", 9, 6.0, time_hampel(raw, 6.0)),
                                ("time_hampel_7frames_3", 7, 3.0, time_hampel(raw, 3.0, frames=7))):
                for kind, area in count_by_area.items():
                    flags_rows.append(dict(**row_ids, method=name, region=kind,
                                           hampel_window_frames=frames, hampel_factor=factor,
                                           eligible=int(area.sum()), flagged=int((area & flags).sum())))
            rng = np.random.default_rng([SEED, heat, idx, 0])
            for kind, mask in make_masks(raw, eligible, rng):
                observed = raw.copy()
                observed[mask] = np.nan
                score = mask & eligible
                for name, fn in (("current", repair), ("time_first", time_first_repair)):
                    completed = fn(t, wave, observed, mask)
                    err = completed[score].astype(np.float64) - raw[score]
                    if not np.isfinite(err).all():
                        raise ValueError("Nonfinite withheld residual")
                    repair_rows.append(dict(**row_ids, method=name, pattern=kind, n=len(err),
                                            sum_abs=float(abs(err).sum()), sum_sq=float(err @ err)))
    return pd.DataFrame(repair_rows), pd.DataFrame(flags_rows)


if __name__ == "__main__":
    h6_frame_audit()
    errors, flags = run()
    errors["mae"] = errors.sum_abs / errors.n
    errors["rmse"] = (errors.sum_sq / errors.n) ** .5
    errors.to_csv(OUT / "temporal_repair.csv", index=False)
    flags.to_csv(OUT / "temporal_detection.csv", index=False)
    totals = errors.groupby(["pattern", "method"])[["n", "sum_abs", "sum_sq"]].sum()
    print(totals.assign(mae=totals.sum_abs/totals.n, rmse=(totals.sum_sq/totals.n)**.5))
    print(flags.groupby(["method", "region"])[["eligible", "flagged"]].sum())
