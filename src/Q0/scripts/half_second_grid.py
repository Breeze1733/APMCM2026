"""Export a half-second row mapping for comparison with the continuous Q0 clock."""
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.optimize import isotonic_regression

from timebase_q0 import SEGMENT_FILE


def assign_ticks(seconds):
    """Minimize squared time displacement, keeping every row and fixing both endpoints."""
    seconds = np.asarray(seconds, dtype=float)
    if (seconds.ndim != 1 or not len(seconds) or not np.isfinite(seconds).all()
            or seconds[0] != 0 or np.any(np.diff(seconds) < 0)):
        raise ValueError("Expected finite, ordered segment-local times starting at zero")
    rows = np.arange(len(seconds))
    last_tick = int(np.floor(2 * seconds[-1] + 0.5))
    spare = last_tick - rows[-1]
    if spare < 0:
        raise ValueError("Segment duration provides fewer half-second slots than observations")
    # tick[i] = i + skips[i]. The cumulative skipped-slot count is nondecreasing.
    skips = np.zeros(len(rows), dtype=np.int64)
    skips[-1] = spare
    if len(rows) > 2:
        target = 2 * seconds[1:-1] - rows[1:-1]
        pooled = isotonic_regression(target).x
        skips[1:-1] = np.floor(np.clip(pooled, 0, spare) + 0.5).astype(np.int64)
    return rows + skips


def export_mapping(source=SEGMENT_FILE, destination=None):
    destination = Path(destination or source.with_name("q0_half_second_row_mapping.csv"))
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", delete=False,
                            dir=destination.parent) as stream:
        temporary = Path(stream.name)
    try:
        with np.load(source, allow_pickle=False) as data, temporary.open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(["attachment", "segment_id", "sequence", "q0_seconds", "tick",
                             "grid_seconds", "empty_slots_before", "heat_no", "nominal_segment_s",
                             "cum_o2", "co2", "co"])
            for att in range(1, 11):
                for segment in range(int(data[f"h{att}_count"])):
                    prefix = f"h{att}_s{segment}_"
                    sequence = data[prefix + "row_id"] + 1
                    seconds = data[prefix + "clock_time"]
                    ticks = assign_ticks(seconds)
                    empty = np.r_[0, np.diff(ticks) - 1]
                    heat_no = data[prefix + "heat_no"].item()
                    nominal = data[prefix + "t_nominal"]
                    observations = zip(data[prefix + "cum_o2"], data[prefix + "co2"],
                                       data[prefix + "co"], strict=True)
                    for row, t, tick, skipped, tn, obs in zip(
                            sequence, seconds, ticks, empty, nominal - nominal[0], observations, strict=True):
                        writer.writerow([att, segment, row, t, tick, tick / 2, skipped, heat_no, tn, *obs])
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


if __name__ == "__main__":
    print(export_mapping())
