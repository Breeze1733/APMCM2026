"""Raw Q2 observations with optional externally supplied half-second ticks."""

import csv
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
TICK_SECONDS = 0.5
LONG_GAP_SECONDS = 2.5


@dataclass(frozen=True)
class GridSegment:
    att: int
    heat_no: str
    segment_id: int
    sequence: np.ndarray
    t: np.ndarray
    cum_o2: np.ndarray
    co2: np.ndarray
    co: np.ndarray
    time_source: str = "nominal"

    @property
    def group(self) -> str:
        return self.heat_no[:2] if self.heat_no else ""

    @property
    def gap_after(self) -> np.ndarray:
        """Flag intervals wider than LONG_GAP_SECONDS (multi-tick unobserved gaps)."""
        return np.diff(self.t) > LONG_GAP_SECONDS

    def supported(self, query_t) -> np.ndarray:
        """True where query_t lies inside the segment and not strictly inside a long gap."""
        q = np.asarray(query_t, dtype=float)
        ok = np.isfinite(q) & (q >= self.t[0] - 1e-9) & (q <= self.t[-1] + 1e-9)
        for j in np.flatnonzero(self.gap_after):
            ok &= ~((q > self.t[j] + 1e-9) & (q < self.t[j + 1] - 1e-9))
        return ok


def _ordered_integers(values, size, name):
    values = np.asarray(values, dtype=np.float64)
    if (values.shape != (size,) or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(values >= 2**53)
            or np.any(values != np.floor(values)) or np.any(np.diff(values) <= 0)):
        raise ValueError(f"{name} must have one nonnegative, strictly increasing integer per row")
    return values.astype(np.int64)


def make_grid_segment(cum_o2, co2, co, *, ticks=None, att=0, heat_no="",
                      segment_id=0, sequence=None):
    """Build one segment from observations. Time is relative to the first row."""
    signals = tuple(np.asarray(signal, dtype=float) for signal in (cum_o2, co2, co))
    size = signals[0].size
    if size == 0 or any(signal.shape != (size,) or not np.isfinite(signal).all()
                       for signal in signals):
        raise ValueError("Oxygen, CO2 and CO must be finite, row-aligned, nonempty vectors")
    sequence = (np.arange(1, size + 1) if sequence is None
                else _ordered_integers(sequence, size, "Sequence"))
    tick = (np.arange(size) if ticks is None else _ordered_integers(ticks, size, "Tick"))
    times = TICK_SECONDS * (tick - tick[0])
    return GridSegment(att, heat_no, segment_id, sequence, times, *signals,
                       time_source="nominal" if ticks is None else "ticks")


def _read_mapping(path):
    """Collect ticks by (attachment, segment) and original workbook sequence."""
    mapping = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = {"attachment", "segment_id", "sequence", "tick"}
        if not fields.issubset(reader.fieldnames or []):
            raise ValueError(f"Tick mapping must contain {', '.join(sorted(fields))}")
        for row in reader:
            try:
                att, segment, sequence, tick = (
                    int(row[name]) for name in ("attachment", "segment_id", "sequence", "tick")
                )
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid tick mapping at CSV line {reader.line_num}") from exc
            group = mapping.setdefault((att, segment), {})
            if sequence in group:
                raise ValueError(f"Duplicate sequence {sequence} for attachment {att}, segment {segment}")
            group[sequence] = (tick, row.get("heat_no"))
    return mapping


def load_grid_segments(mapping=None):
    """Read source workbooks, optionally applying a CSV to any complete segments."""
    sys.path.insert(0, str(ROOT))
    try:
        from src.Q1.hyxQ1.scripts.data_io import list_attachments, read_xlsb_measurements
    finally:
        sys.path.pop(0)

    mapped = {} if mapping is None else _read_mapping(mapping)
    result = []
    for path in list_attachments().values():
        att, heat_no, raw, _ = read_xlsb_measurements(path)
        # Keep the workbook stop/reblow boundary in both input modes.
        stop = (np.diff(raw["cum_o2"]) > 20) & (np.diff(raw["co2"] + raw["co"]) < -10)
        cuts = np.flatnonzero(stop) + 1
        for segment, rows in enumerate(np.split(np.arange(raw["sequence"].size), cuts)):
            sequence = raw["sequence"][rows]
            group = mapped.pop((att, segment), None)
            ticks = None
            if group is not None:
                if set(group) != set(sequence):
                    raise ValueError(f"Tick mapping must cover all rows for attachment {att}, segment {segment}")
                ticks, heats = zip(*(group[number] for number in sequence))
                if any(source is not None and source != heat_no for source in heats):
                    raise ValueError(f"Tick mapping heat number mismatch for attachment {att}, segment {segment}")
            result.append(make_grid_segment(
                raw["cum_o2"][rows], raw["co2"][rows], raw["co"][rows],
                ticks=ticks, att=att, heat_no=heat_no, segment_id=segment, sequence=sequence,
            ))
    if mapped:
        raise ValueError(f"Unknown attachment/segment in tick mapping: {sorted(mapped)}")
    return result
