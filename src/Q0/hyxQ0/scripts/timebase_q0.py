"""Q0 offline timebase reconstruction and the segment handoff consumed by Q2."""
from dataclasses import dataclass, fields
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
import sys

import numpy as np
from scipy.ndimage import percentile_filter

ROOT = Path(__file__).resolve().parents[4]
SEGMENT_FILE = Path(__file__).resolve().parents[1] / "results/q0_preprocessed_segments.npz"
sys.path.insert(0, str(ROOT / "src/Q1/hyxQ1/scripts"))
from data_io import compute_time_metadata, list_attachments, read_xlsb_measurements


def read_observations(path):
    att, heat_no, raw, provenance = read_xlsb_measurements(path)
    return SimpleNamespace(att_idx=att, heat_no=heat_no, provenance=provenance, **raw)


def read_for_preprocessing(path):
    heat = read_observations(path)
    metadata = compute_time_metadata(heat.sequence, heat.cum_o2, heat.co2, heat.co)
    return SimpleNamespace(**vars(heat), **metadata)


@dataclass
class Clock:
    time: np.ndarray
    updates: np.ndarray       # includes segment origin
    dt: np.ndarray            # indexed by update interval
    dt_lo: np.ndarray
    dt_hi: np.ndarray
    single: np.ndarray
    jump: np.ndarray
    scale_status: str = "local_envelope"
    scale_ambiguous: bool = False

    def bracket_time(self, side):
        durations = self.dt.copy()
        bound = {"lo": self.dt_lo, "hi": self.dt_hi}[side]
        durations[self.jump] = bound[self.jump]
        return row_clock(self.time.size, self.updates, durations)


def row_clock(size, updates, dt):
    rows = np.arange(size)
    end = updates[-1]
    return np.interp(rows, updates, np.r_[0., np.cumsum(dt)]) + .5 * np.maximum(rows-end, 0)


def physical_clock(volume, quantile=.25, window=12, direction="both"):
    volume = np.asarray(volume, float)
    if volume.size == 0 or not np.isfinite(volume).all() or np.any(np.diff(volume) < 0):
        raise ValueError("Expected finite, non-decreasing cumulative oxygen")
    updates = np.r_[0, 1 + np.flatnonzero(np.diff(volume) > 0)]
    dv = np.diff(volume[updates])
    if not len(dv):
        return Clock(row_clock(volume.size, updates, []), updates, dv, dv, dv,
                     dv.astype(bool), dv.astype(bool))
    reference = percentile_filter(dv, 100*quantile, size=2*window+1, mode="nearest")
    # Refine the local envelope using only plausible isolated one-second ticks.
    for _ in range(4):
        single = (dv > .67*reference) & (dv < 1.48*reference)
        clean = np.flatnonzero(single)
        if not len(clean):
            raise ValueError("No resolvable PLC tick")
        pos = np.searchsorted(clean, np.arange(len(dv)))
        neighbor = np.clip(pos[:, None] + np.arange(-window//2, (window+1)//2),
                           0, len(clean)-1)
        updated = np.median(dv[clean[neighbor]], axis=1)
        if np.array_equal(updated, reference):
            break
        reference = updated
    left = dv[clean[np.maximum(pos-1, 0)]]
    right = dv[clean[np.minimum(pos, len(clean)-1)]]
    local = {"both": reference, "left": left, "right": right}[direction]
    dt = np.where(single, 1., dv/local)
    status = "local_envelope"
    ambiguous = False
    if len(dv) <= 25 and np.min(dt) < .67:
        # A short holdout can leave mostly two-tick updates. Only accept an
        # observed fundamental with repeated singles and a consistent integer
        # explanation of every surviving increment.
        scales = {}
        for observed in np.unique(dv):
            flank = abs(dv / observed - 1) < .18
            if flank.sum() < 2:
                continue
            scale = np.median(dv[flank])
            ratio = dv / scale
            ticks = np.rint(ratio).astype(int)
            if (ticks == 1).sum() >= 2 and ticks.min() >= 1 and max(abs(ratio - ticks)) <= .20:
                scales[tuple(ticks)] = scale
        ambiguous = len(scales) > 1
        status = "ambiguous" if ambiguous else "unresolved"
        if len(scales) == 1:
            ticks, scale = next(iter(scales.items()))
            single = np.asarray(ticks) == 1
            left = right = scale
            dt = np.where(single, 1., dv / scale)
            status = "observed_integer_ticks"
    candidates = np.stack([dt, dv/left, dv/right])
    lo = np.where(single, 1, np.maximum(1, np.floor(candidates.min(axis=0))))
    hi = np.where(single, 1, np.maximum(lo, np.ceil(candidates.max(axis=0))))
    return Clock(row_clock(volume.size, updates, dt), updates, dt, lo.astype(int),
                 hi.astype(int), single, dv > 15., status, ambiguous)


@dataclass
class Segment:
    att: int
    heat_no: str
    segment_id: int
    row_id: np.ndarray
    t_nominal: np.ndarray
    t_o2_clock: np.ndarray
    clock: Clock
    cum_o2: np.ndarray
    co2: np.ndarray
    co: np.ndarray
    gap_after: np.ndarray
    break_increment: float

    @property
    def t_phys(self):
        return self.clock.time

    def observed(self, times, axis=None):
        t = self.t_phys if axis is None else axis
        valid = (times >= t[0]) & (times <= t[-1])
        for i in np.flatnonzero(self.gap_after):
            valid &= ~((times > t[i]) & (times < t[i+1]))
        return valid


def prepare_segments(heat):
    cuts = {5: [752], 7: [1435]}.get(heat.att_idx, [])
    if list(np.flatnonzero(np.diff(heat.segment_id))+1) != cuts:
        raise ValueError("Unexpected Q1 break map")
    result = []
    for seg, rows in enumerate(np.split(np.arange(len(heat.sequence)), cuts)):
        vol = heat.cum_o2[rows]
        gaps = (heat.att_idx == 6) & np.isin(rows, [192, 193])
        result.append(Segment(heat.att_idx, heat.heat_no, seg, rows, heat.t_nominal[rows],
                              heat.t_o2_clock[rows], physical_clock(vol), vol,
                              heat.co2[rows], heat.co[rows], gaps,
                              float(vol[0]-heat.cum_o2[rows[0]-1]) if seg else 0.))
    return result


def export_segments(destination=SEGMENT_FILE):
    """Publish all main-blow and reblow segments as one atomic, pickle-free file."""
    arrays = {"version": 1}
    for att, path in list_attachments().items():
        heat = read_for_preprocessing(path)
        segments = prepare_segments(heat)
        arrays[f"h{att}_source"] = heat.provenance["source_sha256"]
        arrays[f"h{att}_count"] = len(segments)
        for segment in segments:
            prefix = f"h{att}_s{segment.segment_id}_"
            for field in fields(Segment):
                if field.name != "clock":
                    arrays[prefix + field.name] = getattr(segment, field.name)
            for field in fields(Clock):
                arrays[prefix + "clock_" + field.name] = getattr(segment.clock, field.name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".npz", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def read_segments(heat, path=SEGMENT_FILE):
    """Load the Q0 records for one source workbook and check row identity."""
    stem = f"h{heat.att_idx}_"
    with np.load(path, allow_pickle=False) as data:
        if data["version"].item() != 1 or data[stem+"source"].item() != heat.provenance["source_sha256"]:
            raise ValueError(f"Q0 segment schema or workbook hash mismatch for heat {heat.att_idx}")
        def unpack(cls, prefix):
            result = {}
            for field in fields(cls):
                if field.name != "clock":
                    value = data[prefix + field.name]
                    result[field.name] = value.item() if value.ndim == 0 else value
            return result
        result = []
        for number in range(int(data[stem+"count"])):
            prefix = f"{stem}s{number}_"
            clock = Clock(**unpack(Clock, prefix+"clock_"))
            segment = Segment(clock=clock, **unpack(Segment, prefix))
            if (segment.att != heat.att_idx or segment.heat_no != heat.heat_no
                    or segment.segment_id != number or len(clock.time) != len(segment.row_id)):
                raise ValueError(f"Invalid Q0 segment identity: {stem}{number}")
            result.append(segment)
    np.testing.assert_array_equal(np.concatenate([s.row_id for s in result]), heat.sequence - 1)
    return result


if __name__ == "__main__":
    export_segments()
