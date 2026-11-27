"""Read the ten converter heats and reconstruct their segmented time metadata."""

import csv
import hashlib
import json
import os
import struct
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile, ZipFile

import numpy as np
from numba import njit
from scipy.ndimage import percentile_filter


_PKG_ROOT = Path(__file__).resolve().parents[1]
_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = _ROOT / "Data" if (_ROOT / "Data").exists() else _PKG_ROOT / "data"
Q0_HANDOFF_PATH = _ROOT / "src" / "Q0" / "results" / "q0_timebase_handoff.json"
Q0_HALF_SECOND_PATH = _ROOT / "src" / "Q0" / "results" / "q0_half_second_row_mapping.csv"
CACHE_RAW_DIR = ".cache/q1-hyx/raw"
_Q0_HANDOFF_CACHE: tuple[str, dict] | None = None
_Q0_HALF_SECOND_CACHE: tuple[str, dict] | None = None
COMMON_WL_RANGE = (340.535, 1023.303)
INTERVAL_FLAG_BITS = {
    "held_plc_step": 1,
    "multi_quantum_drop": 2,
    "timing_uncertain_jump": 4,
    "post_blow_stop": 8,
}

_HEAT_NUMBERS = (
    "6B03205", "6B03206", "6B03270", "6B03271", "6C02057",
    "6C02058", "6C02059", "6C02060", "6C02107", "6C02108",
)
_PARSER_VERSION = "2"
_N_WAVELENGTHS = 2047
_N_COLUMNS = 2051
_RAW_DTYPES = {
    "sequence": np.int32,
    "wavelengths": np.float64,
    "intensity": np.uint16,
    "cum_o2": np.float64,
    "co2": np.float64,
    "co": np.float64,
}

_ROW_HDR = 0x00
_CELL_BLANK = 0x01
_CELL_RK = 0x02
_CELL_REAL = 0x05
_CELL_ISST = 0x07
_SST_ITEM = 0x13
_BEGIN_SHEET_DATA = 0x91
_END_SHEET_DATA = 0x92
_WS_DIM = 0x94
_BEGIN_SST = 0x9F
_END_SST = 0xA0


@dataclass
class HeatRecord:
    """Raw measurements in workbook order and row-aligned time coordinates.

    Wavelengths are in nm, intensity is in integer ADC counts, and cum_o2
    is in m³. Event dictionaries use zero-based row_before and row_after;
    interval_quality_flags[k] applies to the transition from row k to k+1.
    """

    att_idx: int
    heat_no: str
    sequence: np.ndarray
    wavelengths: np.ndarray
    intensity: np.ndarray
    cum_o2: np.ndarray
    co2: np.ndarray
    co: np.ndarray
    t_nominal: np.ndarray
    t_o2_clock: np.ndarray
    t_phys: np.ndarray
    t_phys_continuous: np.ndarray
    t_phys_lo: np.ndarray
    t_phys_hi: np.ndarray
    q0_tick: np.ndarray
    q0_empty_slots_before: np.ndarray
    segment_id: np.ndarray
    interval_quality_flags: np.ndarray
    flue_gas_all_zero: bool
    breakpoints: list[dict]
    timing_uncertain_jumps: list[dict]
    provenance: dict
    q0_timebase_meta: dict


def list_attachments() -> dict[int, Path]:
    """Return the ten source paths keyed by attachment number, in order."""
    return {
        i: DATA_DIR / f"Attachment {i}. Heat No. {heat_no}.xlsb"
        for i, heat_no in enumerate(_HEAT_NUMBERS, start=1)
    }


@njit
def _read_record(data, offset):
    """Return the BIFF12 record type and the start/end of its payload."""
    kind = int(data[offset])
    pos = offset + 1
    if kind & 0x80:
        if pos == data.size or data[pos] & 0x80:
            raise ValueError("Invalid BIFF12 record type at byte offset", offset)
        kind = (kind & 0x7F) | (int(data[pos]) << 7)
        pos += 1

    size = 0
    for shift in range(0, 28, 7):
        if pos == data.size:
            raise ValueError("Truncated BIFF12 record length at byte offset", offset)
        byte = int(data[pos])
        pos += 1
        size |= (byte & 0x7F) << shift
        if byte < 0x80:
            end = pos + size
            if end > data.size:
                raise ValueError("Truncated BIFF12 record payload at byte offset", offset)
            return kind, pos, end
    raise ValueError("Invalid BIFF12 record length at byte offset", offset)


@njit(inline="always")
def _uint32(data, pos):
    return (
        int(data[pos])
        | (int(data[pos + 1]) << 8)
        | (int(data[pos + 2]) << 16)
        | (int(data[pos + 3]) << 24)
    )


@njit(inline="always")
def _decode_rk(encoded):
    if encoded & 2:
        value = encoded >> 2
        if encoded & 0x80000000:
            value -= 1 << 30
        decoded = float(value)
    else:
        bits = np.uint64(np.uint64(encoded & 0xFFFFFFFC) << np.uint64(32))
        decoded = bits.view(np.float64)
    if encoded & 1:
        decoded /= 100.0
    return decoded


def _shared_strings(raw):
    data = np.frombuffer(raw, dtype=np.uint8)
    strings = []
    unique_count = None
    offset = 0
    while offset < data.size:
        kind, start, offset = _read_record(data, offset)
        payload_size = offset - start
        if kind == _BEGIN_SST and payload_size == 8 and unique_count is None:
            _, unique_count = struct.unpack_from("<II", raw, start)
        elif kind == _SST_ITEM and payload_size >= 5 and unique_count is not None:
            char_count = struct.unpack_from("<I", raw, start + 1)[0]
            text_end = start + 5 + 2 * char_count
            if text_end > offset:
                raise ValueError("Truncated BIFF12 shared string at byte offset", start)
            strings.append(raw[start + 5:text_end].decode("utf-16le"))
        elif kind == _END_SST and payload_size == 0 and len(strings) == unique_count:
            return strings
        else:
            raise ValueError("Invalid BIFF12 shared-string record", kind, start)
    raise ValueError("Missing BIFF12 end of shared strings")


@njit
def _decode_sheet_data(data, offset, last_row):
    cells = np.full((last_row + 1, _N_COLUMNS), np.nan, dtype=np.float64)
    header_string_ids = np.full(_N_COLUMNS, -1, dtype=np.int64)
    row = -1
    previous_col = -1
    while offset < data.size:
        record_offset = offset
        kind, start, offset = _read_record(data, offset)
        size = offset - start
        if kind == _END_SHEET_DATA:
            if size != 0 or row != last_row:
                raise ValueError("Invalid BIFF12 end of sheet data", row, last_row)
            return cells, header_string_ids
        if kind == _ROW_HDR:
            row += 1
            if size < 4 or row > last_row or _uint32(data, start) != row:
                raise ValueError("Invalid BIFF12 row header at byte offset", record_offset)
            previous_col = -1
            continue

        if kind == _CELL_BLANK:
            expected_size = 8
        elif kind == _CELL_RK or kind == _CELL_ISST:
            expected_size = 12
        elif kind == _CELL_REAL:
            expected_size = 16
        else:
            raise ValueError("Unexpected BIFF12 sheet-data record (type, row, byte offset)",
                             kind, row, record_offset)
        if row < 0 or size != expected_size:
            raise ValueError("Invalid BIFF12 cell at byte offset", record_offset)
        col = _uint32(data, start)
        if col <= previous_col or col >= _N_COLUMNS:
            raise ValueError("Invalid BIFF12 cell column (row, column)", row, col)
        previous_col = col
        if kind == _CELL_RK:
            cells[row, col] = _decode_rk(_uint32(data, start + 8))
        elif kind == _CELL_REAL:
            low = np.uint64(_uint32(data, start + 8))
            high = np.uint64(_uint32(data, start + 12))
            bits = np.uint64(low | (high << np.uint64(32)))
            cells[row, col] = bits.view(np.float64)
        elif kind == _CELL_ISST:
            if row != 0:
                raise ValueError("Unexpected BIFF12 string in measurement row", row, col)
            header_string_ids[col] = _uint32(data, start + 8)
        # Blank cells retain NaN and are rejected if required by the schema.
    raise ValueError("Missing BIFF12 end of sheet data")


def _sheet_cells(raw):
    data = np.frombuffer(raw, dtype=np.uint8)
    last_row = None
    offset = 0
    while offset < data.size:
        kind, start, offset = _read_record(data, offset)
        if kind == _WS_DIM:
            if last_row is not None or offset - start != 16:
                raise ValueError("Invalid BIFF12 worksheet dimension record")
            first_row, last_row, first_col, last_col = struct.unpack_from("<4I", raw, start)
            # Even a blank cell takes at least ten bytes including its record header.
            if (
                (first_row, first_col, last_col) != (0, 0, _N_COLUMNS - 1)
                or not 1 <= last_row < 1_048_576
                or (last_row + 1) * _N_COLUMNS * 10 > data.size
            ):
                raise ValueError("Unexpected worksheet bounds", first_row, last_row, first_col, last_col)
        elif kind == _BEGIN_SHEET_DATA:
            if last_row is None or offset != start:
                raise ValueError("Invalid BIFF12 start of sheet data")
            return _decode_sheet_data(data, offset, last_row)
    raise ValueError("Missing BIFF12 start of sheet data")


def _validate_text_headers(header, att_idx):
    if len(header) != _N_COLUMNS or not all(isinstance(label, str) for label in header):
        raise ValueError("Invalid workbook header")
    signatures = {("序列Sequence" if att_idx == 5 else "Sequence",
                   "YQXH" if att_idx == 2 else "Cumulative oxygen consumption",
                   "CO₂ concentration", "CO concentration")}
    if att_idx == 1:
        signatures.add(("序列", "累积耗氧量", "CO2浓度", "CO浓度"))
    actual = tuple(header[j] for j in (0, 2048, 2049, 2050))
    if actual not in signatures:
        raise ValueError(f"Unexpected attachment {att_idx} header signature: {actual!r}")


def parse_xlsb_heat(source: str | Path) -> HeatRecord:
    """Parse a workbook and attach the released time coordinates."""
    return _heat_record(*read_xlsb_measurements(source))


def read_xlsb_measurements(source: str | Path):
    """Read validated workbook observations independently of any fitted time axis."""
    source = Path(source)
    attachment_ids = {path.name: idx for idx, path in list_attachments().items()}
    if source.name not in attachment_ids:
        raise ValueError(f"Unexpected attachment filename {source.name!r}")
    att_idx = attachment_ids[source.name]
    heat_no = _HEAT_NUMBERS[att_idx - 1]

    source_stat = source.stat()
    with source.open("rb") as stream:
        source_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with ZipFile(stream) as workbook:
            strings = _shared_strings(workbook.read("xl/sharedStrings.bin"))
            cells, string_ids = _sheet_cells(workbook.read("xl/worksheets/sheet1.bin"))
    current_stat = source.stat()
    if (source_stat.st_size, source_stat.st_mtime_ns) != (
        current_stat.st_size, current_stat.st_mtime_ns
    ):
        raise ValueError(f"Attachment changed while being parsed: {source.name}")

    wavelength_cols = slice(1, _N_WAVELENGTHS + 1)
    if np.any(string_ids >= len(strings)) or not np.array_equal(
        np.flatnonzero(np.isfinite(cells[0])), np.arange(1, _N_WAVELENGTHS + 1)
    ):
        raise ValueError(f"Expected exactly 2047 numeric wavelength headers: {source.name}")
    header = [
        strings[string_id] if string_id >= 0 else str(value)
        for string_id, value in zip(string_ids, cells[0], strict=True)
    ]
    if np.any(string_ids[[0, 2048, 2049, 2050]] < 0):
        raise ValueError(f"Missing required text headers: {source.name}")

    measurements = cells[1:]
    if not np.all(np.isfinite(measurements)):
        raise ValueError(f"Non-finite or missing measurements: {source.name}")
    sequence = measurements[:, 0]
    if not np.array_equal(sequence, np.arange(1, sequence.size + 1, dtype=np.int32)):
        raise ValueError(f"Expected Sequence equal to 1..N_t: {source.name}")
    intensity = measurements[:, wavelength_cols]
    if intensity.min() < 1 or intensity.max() > 65535 or np.any(intensity != np.floor(intensity)):
        raise ValueError(f"Expected exact integer intensities in [1, 65535]: {source.name}")

    raw = {
        "sequence": sequence.astype(np.int32),
        "wavelengths": cells[0, wavelength_cols].copy(),
        "intensity": intensity.astype(np.uint16),
        "cum_o2": measurements[:, 2048].copy(),
        "co2": measurements[:, 2049].copy(),
        "co": measurements[:, 2050].copy(),
    }
    provenance = {
        "source_filename": source.name,
        "source_size_bytes": source_stat.st_size,
        "source_sha256": source_sha256,
        "header_strs_json": json.dumps(header, ensure_ascii=False, separators=(",", ":")),
        "parser_version": _PARSER_VERSION,
    }
    _validate_text_headers(header, att_idx)
    return att_idx, heat_no, raw, provenance


def compute_time_metadata(
    sequence: np.ndarray, cum_o2: np.ndarray, co2: np.ndarray, co: np.ndarray
) -> dict:
    """Return nominal seconds, segment-relative O2 seconds, and interval events.

    Nominal time is 0.5 * (sequence - 1). A stop splits the series after
    interval k if dO2[k] > 20 and d(CO2 + CO)[k] < -10 with observed gas.
    Every segment starts at 0.0 s and uses only its own oxygen increments.

    Assign each dO2 to its destination row. For an update at row b, q_loc
    is the median of increments 1.5 < dO2 < 6.0 in rows b-25 through b+25,
    clipped to the segment. Use the segment median of all positive increments
    if the segment has fewer than ten single ticks or the window is empty.
    Anchor a at the segment start, then visit positive update rows b in order.
    Set dt_seg = max(0.25 * (b - a), (o2[b] - o2[a]) / max(q_loc, 0.5)).
    Each row a+j for j = 1..b-a gets t[a] + dt_seg * (j / (b-a)).
    Advance a to b. After the last update (or from the start if there are
    no positive updates), advance by 0.5 s per remaining row.
    """
    t_nominal = 0.5 * (sequence - 1)
    d_o2 = np.diff(cum_o2)
    d_gas = np.diff(co2 + co)
    gas_all_zero = not (np.any(co2) or np.any(co))
    gas_collapse = (d_gas < -10.0) & (not gas_all_zero)
    stops = (d_o2 > 20.0) & gas_collapse
    uncertain = (d_o2 > 15.0) & ~gas_collapse
    flags = np.zeros(d_o2.size, dtype=np.uint8)
    flags[d_o2 == 0.0] |= INTERVAL_FLAG_BITS["held_plc_step"]
    flags[(d_o2 > 6.5) & ~stops] |= INTERVAL_FLAG_BITS["multi_quantum_drop"]
    flags[uncertain] |= INTERVAL_FLAG_BITS["timing_uncertain_jump"]
    flags[stops] |= INTERVAL_FLAG_BITS["post_blow_stop"]

    segment_id = np.zeros(sequence.size, dtype=np.int32)
    segment_id[1:] = np.cumsum(stops, dtype=np.int32)
    break_rows = np.flatnonzero(stops)
    boundaries = [0, *(break_rows + 1), sequence.size]
    t_o2_clock = np.zeros(sequence.size, dtype=np.float64)
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        updates = d_o2[start:end - 1]
        positive_rows = np.flatnonzero(updates > 0.0) + start + 1
        tick_rows = np.flatnonzero((updates > 1.5) & (updates < 6.0)) + start + 1
        a = start
        if positive_rows.size:
            segment_median = np.median(d_o2[positive_rows - 1])
            for b in positive_rows:
                local_ticks = tick_rows[(tick_rows >= b - 25) & (tick_rows <= b + 25)]
                q_loc = segment_median
                if tick_rows.size >= 10 and local_ticks.size:
                    q_loc = np.median(d_o2[local_ticks - 1])
                dt_seg = max(0.25 * (b - a), (cum_o2[b] - cum_o2[a]) / max(q_loc, 0.5))
                fractions = np.arange(1, b - a + 1, dtype=np.float64) / (b - a)
                t_o2_clock[a + 1:b + 1] = t_o2_clock[a] + dt_seg * fractions
                a = b
        t_o2_clock[a + 1:end] = t_o2_clock[a] + 0.5 * np.arange(1, end - a)

    def event(k):
        return {
            "row_before": int(k),
            "row_after": int(k) + 1,
            "d_o2": float(d_o2[k]),
            "d_gas": float(d_gas[k]),
        }

    return {
        "t_nominal": t_nominal,
        "t_o2_clock": t_o2_clock,
        "segment_id": segment_id,
        "interval_quality_flags": flags,
        "flue_gas_all_zero": gas_all_zero,
        "breakpoints": [event(k) for k in break_rows],
        "timing_uncertain_jumps": [
            dict(event(k), segment_id=int(segment_id[k])) for k in np.flatnonzero(uncertain)
        ],
    }


def _load_q0_handoff() -> tuple[str, dict]:
    global _Q0_HANDOFF_CACHE
    if _Q0_HANDOFF_CACHE is None:
        raw_bytes = Q0_HANDOFF_PATH.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        payload = json.loads(raw_bytes.decode("utf-8"))
        if payload.get("offline_only") is not True:
            raise ValueError("Q0 timebase handoff must declare offline_only=true")
        _Q0_HANDOFF_CACHE = (digest, payload)
    return _Q0_HANDOFF_CACHE


def _load_q0_half_second_mapping() -> tuple[str, dict[int, dict]]:
    global _Q0_HALF_SECOND_CACHE
    if _Q0_HALF_SECOND_CACHE is None:
        raw_bytes = Q0_HALF_SECOND_PATH.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        rows_by_att: dict[int, list[tuple[int, int, float, int, float, int, str]]] = {}
        with Q0_HALF_SECOND_PATH.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {
                "attachment", "segment_id", "sequence", "q0_seconds",
                "tick", "grid_seconds", "empty_slots_before", "heat_no",
            }
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Q0 half-second mapping missing columns: {sorted(required)}")
            for row in reader:
                att = int(row["attachment"])
                rows_by_att.setdefault(att, []).append((
                    int(row["sequence"]),
                    int(row["segment_id"]),
                    float(row["q0_seconds"]),
                    int(row["tick"]),
                    float(row["grid_seconds"]),
                    int(row["empty_slots_before"]),
                    str(row["heat_no"]),
                ))
        parsed: dict[int, dict] = {}
        for att, items in rows_by_att.items():
            items.sort(key=lambda item: item[0])
            seq = np.array([item[0] for item in items], dtype=np.int32)
            if not np.array_equal(seq, np.arange(1, len(items) + 1, dtype=np.int32)):
                raise ValueError(f"Q0 half-second mapping sequence mismatch for Att {att}")
            heats = {item[6] for item in items}
            if len(heats) != 1:
                raise ValueError(f"Multiple heat_no entries in Q0 half-second mapping for Att {att}")
            tick = np.array([item[3] for item in items], dtype=np.int64)
            grid_s = np.array([item[4] for item in items], dtype=np.float64)
            if not np.array_equal(grid_s, 0.5 * tick):
                raise ValueError(f"Q0 half-second grid_seconds != 0.5 * tick for Att {att}")
            parsed[att] = {
                "heat_no": next(iter(heats)),
                "segment_id": np.array([item[1] for item in items], dtype=np.int32),
                "q0_seconds": np.array([item[2] for item in items], dtype=np.float64),
                "tick": tick,
                "grid_seconds": grid_s,
                "empty_slots_before": np.array([item[5] for item in items], dtype=np.int32),
            }
        _Q0_HALF_SECOND_CACHE = (digest, parsed)
    return _Q0_HALF_SECOND_CACHE


def _row_clock(size: int, updates: np.ndarray, dt: np.ndarray) -> np.ndarray:
    rows = np.arange(size, dtype=np.float64)
    end = int(updates[-1])
    return np.interp(rows, updates, np.r_[0.0, np.cumsum(dt)]) + 0.5 * np.maximum(rows - end, 0.0)


def _segment_local_physical_clock(volume: np.ndarray, quantile: float = 0.25, window: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segment-local offline PLC clock matching Q2 physical_clock for post-stop seg 1."""
    volume = np.asarray(volume, dtype=np.float64)
    if volume.size == 0 or not np.isfinite(volume).all() or np.any(np.diff(volume) < 0):
        raise ValueError("Expected finite, non-decreasing cumulative oxygen")
    updates = np.r_[0, 1 + np.flatnonzero(np.diff(volume) > 0)]
    dv = np.diff(volume[updates])
    if not len(dv):
        t = _row_clock(volume.size, updates, np.empty(0, dtype=np.float64))
        return t, t.copy(), t.copy()
    reference = percentile_filter(dv, 100.0 * quantile, size=2 * window + 1, mode="nearest")
    for _ in range(4):
        single = (dv > 0.67 * reference) & (dv < 1.48 * reference)
        clean = np.flatnonzero(single)
        if not len(clean):
            raise ValueError("No resolvable PLC tick in segment")
        pos = np.searchsorted(clean, np.arange(len(dv)))
        neighbor = np.clip(pos[:, None] + np.arange(-window // 2, (window + 1) // 2), 0, len(clean) - 1)
        updated = np.median(dv[clean[neighbor]], axis=1)
        if np.array_equal(updated, reference):
            break
        reference = updated
    left = dv[clean[np.maximum(pos - 1, 0)]]
    right = dv[clean[np.minimum(pos, len(clean) - 1)]]
    dt = np.where(single, 1.0, dv / reference)
    if len(dv) <= 25 and np.min(dt) < 0.67:
        scales = {}
        for observed in np.unique(dv):
            flank = np.abs(dv / observed - 1.0) < 0.18
            if flank.sum() < 2:
                continue
            scale_v = float(np.median(dv[flank]))
            ratio = dv / scale_v
            ticks = np.rint(ratio).astype(int)
            if (ticks == 1).sum() >= 2 and ticks.min() >= 1 and float(np.max(np.abs(ratio - ticks))) <= 0.20:
                scales[tuple(ticks)] = scale_v
        if len(scales) == 1:
            ticks, scale_v = next(iter(scales.items()))
            single = np.asarray(ticks) == 1
            left = right = np.full_like(dv, scale_v)
            dt = np.where(single, 1.0, dv / scale_v)
    candidates = np.stack([dt, dv / left, dv / right])
    lo = np.where(single, 1.0, np.maximum(1.0, np.floor(candidates.min(axis=0))))
    hi = np.where(single, 1.0, np.maximum(lo, np.ceil(candidates.max(axis=0))))
    jump = dv > 15.0
    dt_lo = np.where(jump, lo, dt)
    dt_hi = np.where(jump, hi, dt)
    return (
        _row_clock(volume.size, updates, dt),
        _row_clock(volume.size, updates, dt_lo),
        _row_clock(volume.size, updates, dt_hi),
    )


def load_q0_timebase(
    att_idx: int,
    heat_no: str,
    source_sha256: str,
    segment_id: np.ndarray,
    cum_o2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Read and SHA-verify latest Q0 0.5 s grid (t_phys) plus continuous Q0 clock and jump brackets."""
    q0_sha256, payload = _load_q0_handoff()
    q0_grid_sha256, grid_map = _load_q0_half_second_mapping()
    entry = payload["heats"][str(att_idx)]
    if entry["heat_no"] != heat_no:
        raise ValueError(f"Q0 heat_no mismatch for Att {att_idx}: {entry['heat_no']} != {heat_no}")
    if entry["sha256"] != source_sha256:
        raise ValueError(f"Q0 source sha256 mismatch for Att {att_idx}")
    seg0_rows = np.flatnonzero(segment_id == 0)
    seg0_start, seg0_end = entry["seg0"]
    if not np.array_equal(seg0_rows, np.arange(seg0_start, seg0_end + 1)):
        raise ValueError(f"Q0 seg0 bounds {entry['seg0']} mismatch Q1 segment_id for Att {att_idx}")
    p0 = np.asarray(entry["paths"]["P0_IVS_Clock"], dtype=np.float64)
    p0_lo = np.asarray(entry["p0_lo"], dtype=np.float64)
    p0_hi = np.asarray(entry["p0_hi"], dtype=np.float64)
    if not (p0.shape == p0_lo.shape == p0_hi.shape == (seg0_rows.size,)):
        raise ValueError(f"Q0 P0_IVS_Clock length mismatch for Att {att_idx}")
    for arr_name, arr in (("P0_IVS_Clock", p0), ("p0_lo", p0_lo), ("p0_hi", p0_hi)):
        if not np.all(np.isfinite(arr)) or arr[0] != 0.0 or not np.all(np.diff(arr) > 0.0):
            raise ValueError(f"Invalid Q0 {arr_name} monotonicity/origin for Att {att_idx}")

    n_rows = segment_id.size
    t_cont = np.empty(n_rows, dtype=np.float64)
    t_phys_lo = np.empty(n_rows, dtype=np.float64)
    t_phys_hi = np.empty(n_rows, dtype=np.float64)
    t_cont[seg0_rows] = p0
    t_phys_lo[seg0_rows] = p0_lo
    t_phys_hi[seg0_rows] = p0_hi

    if att_idx not in grid_map:
        raise ValueError(f"Missing Att {att_idx} in Q0 half-second row mapping")
    g_entry = grid_map[att_idx]
    if g_entry["heat_no"] != heat_no:
        raise ValueError(f"Q0 half-second heat_no mismatch for Att {att_idx}: {g_entry['heat_no']} != {heat_no}")
    if not np.array_equal(g_entry["segment_id"], segment_id):
        raise ValueError(f"Q0 half-second segment_id mismatch for Att {att_idx}")
    t_phys = g_entry["grid_seconds"].copy()
    q0_tick = g_entry["tick"].copy()
    q0_empty = g_entry["empty_slots_before"].copy()

    excluded = entry.get("excluded", [])
    seg_ids = np.unique(segment_id)
    seg1_meta = []
    if len(seg_ids) - 1 != len(excluded):
        raise ValueError(f"Q0 excluded segments count mismatch for Att {att_idx}")
    for s in seg_ids:
        rows = np.flatnonzero(segment_id == s)
        t_s_grid = t_phys[rows]
        if not (np.all(np.isfinite(t_s_grid)) and t_s_grid[0] == 0.0 and np.all(np.diff(t_s_grid) > 0.0)):
            raise ValueError(f"Invalid Q0 0.5s grid monotonicity/origin in Att {att_idx} seg {s}")
        if int(s) == 0:
            if not np.allclose(g_entry["q0_seconds"][rows], p0, rtol=0.0, atol=1e-9):
                raise ValueError(f"Q0 half-second q0_seconds != P0_IVS_Clock in Att {att_idx} seg 0")
            continue
        exc = excluded[int(s) - 1]
        if (exc["segment"], exc["first"], exc["last"]) != (int(s), int(rows[0]), int(rows[-1])):
            raise ValueError(f"Q0 excluded seg {s} bounds mismatch for Att {att_idx}")
        t_s, lo_s, hi_s = _segment_local_physical_clock(cum_o2[rows])
        if not np.allclose(g_entry["q0_seconds"][rows], t_s, rtol=0.0, atol=1e-9):
            raise ValueError(f"Q0 half-second q0_seconds != segment-local clock in Att {att_idx} seg {s}")
        t_cont[rows] = t_s
        t_phys_lo[rows] = lo_s
        t_phys_hi[rows] = hi_s
        seg1_meta.append(
            {
                "segment": int(s),
                "rows": [int(rows[0]), int(rows[-1])],
                "duration_s": float(t_s_grid[-1]),
                "continuous_duration_s": float(t_s[-1]),
                "empty_slots": int(q0_empty[rows].sum()),
                "policy": "q0_half_second_grid_segment_local",
            }
        )

    meta = {
        "source": "src/Q0/results/q0_half_second_row_mapping.csv",
        "continuous_source": "src/Q0/results/q0_timebase_handoff.json",
        "q0_half_second_sha256": q0_grid_sha256,
        "q0_handoff_sha256": q0_sha256,
        "offline_only": bool(payload["offline_only"]),
        "timebase_mode": "q0_half_second_grid_0.5s",
        "config": str(entry["config"]),
        "operational": "Q0_HalfSecond_Grid_0.5s",
        "continuous_operational": str(entry["operational"]),
        "p0_status": str(entry["p0_status"]),
        "seg0_rows": [int(seg0_start), int(seg0_end)],
        "seg0_t_phys_end_s": float(t_phys[seg0_rows][-1]),
        "seg0_t_phys_continuous_end_s": float(p0[-1]),
        "seg0_t_phys_lo_end_s": float(p0_lo[-1]),
        "seg0_t_phys_hi_end_s": float(p0_hi[-1]),
        "seg0_empty_slots": int(q0_empty[seg0_rows].sum()),
        "post_stop_segments": seg1_meta,
    }
    return t_phys, t_cont, t_phys_lo, t_phys_hi, q0_tick, q0_empty, meta


def _heat_record(att_idx, heat_no, raw, provenance):
    header = json.loads(provenance["header_strs_json"])
    if not isinstance(header, list):
        raise ValueError("Invalid header provenance")
    _validate_text_headers(header, att_idx)

    n_rows = raw["sequence"].size
    shapes = {
        "sequence": (n_rows,),
        "wavelengths": (_N_WAVELENGTHS,),
        "intensity": (n_rows, _N_WAVELENGTHS),
        "cum_o2": (n_rows,),
        "co2": (n_rows,),
        "co": (n_rows,),
    }
    for name, values in raw.items():
        if values.shape != shapes[name] or values.dtype != _RAW_DTYPES[name]:
            raise ValueError(f"Invalid {name} shape or dtype in attachment {att_idx}")
    if not n_rows or not np.array_equal(raw["sequence"], np.arange(1, n_rows + 1)):
        raise ValueError(f"Expected Sequence equal to 1..N_t in attachment {att_idx}")
    if raw["intensity"].min() == 0:
        raise ValueError(f"Zero intensity in attachment {att_idx}")
    for name in ("wavelengths", "cum_o2", "co2", "co"):
        if not np.all(np.isfinite(raw[name])):
            raise ValueError(f"Non-finite {name} in attachment {att_idx}")
    if not np.all(np.diff(raw["wavelengths"]) > 0) or not np.array_equal(
        raw["wavelengths"], np.asarray(header[1:2048], dtype=np.float64)
    ):
        raise ValueError(f"Invalid wavelength grid in attachment {att_idx}")

    timing = compute_time_metadata(raw["sequence"], raw["cum_o2"], raw["co2"], raw["co"])
    t_phys, t_cont, t_phys_lo, t_phys_hi, q0_tick, q0_empty, q0_meta = load_q0_timebase(
        att_idx, heat_no, provenance["source_sha256"], timing["segment_id"], raw["cum_o2"]
    )
    return HeatRecord(
        att_idx=att_idx,
        heat_no=heat_no,
        **raw,
        **timing,
        t_phys=t_phys,
        t_phys_continuous=t_cont,
        t_phys_lo=t_phys_lo,
        t_phys_hi=t_phys_hi,
        q0_tick=q0_tick,
        q0_empty_slots_before=q0_empty,
        provenance=provenance,
        q0_timebase_meta=q0_meta,
    )


def _cache_path(att_idx, heat_no):
    return _ROOT / CACHE_RAW_DIR / f"att{att_idx:02d}_{heat_no}.npz"


def _load_cached_heat(att_idx, heat_no, source):
    source_size = source.stat().st_size
    try:
        with np.load(_cache_path(att_idx, heat_no), allow_pickle=False) as cache:
            provenance = {
                name: cache[name].item()
                for name in (
                    "source_filename", "source_size_bytes", "source_sha256",
                    "header_strs_json", "parser_version",
                )
            }
            digest = provenance["source_sha256"]
            if (
                provenance["source_filename"] != source.name
                or provenance["source_size_bytes"] != source_size
                or provenance["parser_version"] != _PARSER_VERSION
                or not isinstance(digest, str)
                or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)
            ):
                return None
            with source.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    return None
            raw = {name: cache[name] for name in _RAW_DTYPES}
        return _heat_record(att_idx, heat_no, raw, provenance)
    except (OSError, EOFError, KeyError, TypeError, ValueError, BadZipFile):
        # A missing, stale, or unreadable cache can be rebuilt from the source.
        return None


def _save_cached_heat(heat):
    path = _cache_path(heat.att_idx, heat.heat_no)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = {name: getattr(heat, name) for name in _RAW_DTYPES}
    temp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with temp_path.open("wb") as stream:
            np.savez(stream, **raw, **heat.provenance)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_heat(att_idx: int, use_cache: bool = True, force_reparse: bool = False) -> HeatRecord:
    """Load one heat, optionally bypassing cache reads or all cache I/O."""
    source = list_attachments()[att_idx]
    heat_no = _HEAT_NUMBERS[att_idx - 1]
    if use_cache and not force_reparse:
        cached = _load_cached_heat(att_idx, heat_no, source)
        if cached is not None:
            return cached
    heat = parse_xlsb_heat(source)
    if use_cache:
        _save_cached_heat(heat)
    return heat


def load_all_heats(use_cache: bool = True, force_reparse: bool = False) -> list[HeatRecord]:
    """Load all ten heats in attachment order."""
    return [
        load_heat(att_idx, use_cache=use_cache, force_reparse=force_reparse)
        for att_idx in list_attachments()
    ]


def _assert_same_bits(actual, expected, label):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, label
    assert actual.tobytes() == expected.tobytes(), label


def _verify():
    started = perf_counter()
    cold = load_all_heats(force_reparse=True)
    cold_seconds = perf_counter() - started
    started = perf_counter()
    paths = list_attachments()
    warm = [_load_cached_heat(h.att_idx, h.heat_no, paths[h.att_idx]) for h in cold]
    warm_seconds = perf_counter() - started
    for parsed, cached in zip(cold, warm, strict=True):
        assert cached is not None, f"Cache miss after cold parse for attachment {parsed.att_idx}"
        for field in fields(HeatRecord):
            actual, expected = getattr(cached, field.name), getattr(parsed, field.name)
            label = f"Attachment {parsed.att_idx} cached {field.name}"
            if isinstance(expected, np.ndarray):
                _assert_same_bits(actual, expected, label)
            else:
                assert actual == expected, label
    print(f"Cold parse and cache write (10 heats, including JIT): {cold_seconds:.6f} s")
    print(f"Cached reload (10 heats, including timing metadata): {warm_seconds:.6f} s")
    print("Cache round trip: bit-exact for every array, with identical metadata.")

    # Problem B, p. 3, Table 1 shows four spectral columns and cumulative O2.
    att1 = cold[0]
    table_rows = np.array([1, 2, 500, 501, 1300]) - 1
    table_cols = [0, 1, 2045, 2046]
    table_intensity = np.array(
        [[436, 436, 547, 569], [441, 441, 565, 615], [438, 438, 1869, 1907],
         [447, 447, 1643, 1799], [405, 405, 1797, 1928]],
        dtype=np.uint16,
    )
    table_o2 = np.array([2.17, 2.17, 998.97, 1003.76, 2930.27], dtype=np.float64)
    _assert_same_bits(att1.wavelengths[table_cols],
                      np.array([340.535, 340.912, 1027.678, 1027.963]), "Table 1 wavelengths")
    _assert_same_bits(att1.intensity[np.ix_(table_rows, table_cols)], table_intensity, "Table 1 spectra")
    _assert_same_bits(att1.cum_o2[table_rows], table_o2, "Table 1 cumulative O2")
    _assert_same_bits(att1.co2[table_rows], np.array([.07, .07, 18.71, 18.71, 12.64]), "Table 1 CO2")
    _assert_same_bits(att1.co[table_rows], np.array([0., 0., 31.96, 31.96, 42.14]), "Table 1 CO")
    assert att1.flue_gas_all_zero is False
    print("PDF Table 1: bit-exact Att 1 spectra, cumulative O2, CO2 and CO.")
    print("   Row  Intensities at 340.535, 340.912, 1027.678, 1027.963 nm   O2 (m^3)")
    for row, values, o2 in zip(table_rows + 1, table_intensity, table_o2, strict=True):
        print(f"  {row:4}  {', '.join(str(value) for value in values):>23}   {o2:8.2f}")
    print("  Att 1 flue_gas_all_zero = False")

    group_6b, group_6c = cold[0].wavelengths, cold[4].wavelengths
    for heat in cold:
        expected = group_6b if heat.heat_no.startswith("6B") else group_6c
        _assert_same_bits(heat.wavelengths, expected, f"Attachment {heat.att_idx} wavelengths")
    assert (group_6b[0], group_6b[-1]) == (340.535, 1027.963)
    assert (group_6c[0], group_6c[-1]) == (339.390, 1023.303)
    offsets = np.abs(group_6b - group_6c)
    assert offsets.argmax() == 1848 and round(float(offsets.max()), 3) == 4.712
    print("Wavelengths: 2047 bit-identical channels within each group.")
    print("  6B 340.535..1027.963 nm, 6C 339.390..1023.303 nm")
    print("  Max offset: 4.712 nm at zero-based spectral column 1848.")

    breaks = [(h.att_idx, e["row_before"], e["row_after"]) for h in cold for e in h.breakpoints]
    assert breaks == [(5, 751, 752), (7, 1434, 1435)], breaks
    jumps = {
        h.att_idx: [(e["row_before"], e["row_after"]) for e in h.timing_uncertain_jumps]
        for h in cold if h.timing_uncertain_jumps
    }
    att5_jump_rows = (47, 199, 203, 235, 261, 282, 296, 308, 380, 406, 471, 478, 489, 537, 692)
    assert jumps == {5: [(k, k + 1) for k in att5_jump_rows], 6: [(192, 193)]}, jumps
    assert round(cold[5].timing_uncertain_jumps[0]["d_o2"], 2) == 23.55
    for att_idx, k, _ in breaks:
        assert cold[att_idx - 1].interval_quality_flags[k] == 8
    for att_idx, pairs in jumps.items():
        for k, _ in pairs:
            assert cold[att_idx - 1].interval_quality_flags[k] == 6
    print("Post-blow breakpoints: Att 5 (6C02057) 751|752 and Att 7 (6C02059) 1434|1435 only.")
    for att_idx, _, _ in breaks:
        d_o2 = cold[att_idx - 1].breakpoints[0]["d_o2"]
        print(f"  Att {att_idx} dO2 = {d_o2:+.2f} m^3")
    print("Timing-uncertain jumps: Att 5 " + ", ".join(f"{k}|{k+1}" for k in att5_jump_rows))
    print("  Att 6 (6C02058) 192|193 (+23.55 m^3).")
    print(f"Integrity: 0 NaNs, 0 non-positive intensities, exact integer counts "
          f"[{min(h.intensity.min() for h in cold)}, {max(h.intensity.max() for h in cold)}], "
          "and Sequence == 1..N_t in all heats.")

    # Endpoints independently evaluated with the specified 51-row rule.
    # Each tuple holds inclusive row bounds and the segment-relative O2 endpoint.
    segments = (
        ((0, 1478, 763.3000555476297),),
        ((0, 1310, 739.328161460341),),
        ((0, 1412, 750.1674569041752),),
        ((0, 1419, 769.6103183468415),),
        ((0, 751, 748.5982466699855), (752, 774, 22.269277845777097)),
        ((0, 1342, 749.9687204800852),),
        ((0, 1434, 764.9396019139077), (1435, 1554, 59.429366549287195)),
        ((0, 1372, 745.1170437857166),),
        ((0, 1458, 766.0704124161431),),
        ((0, 1460, 783.6742618020835),),
    )
    print("Att  Heat      Seg  Rows          Nominal endpoints (s)    O2 clock endpoints (s)")
    for heat, expected_segments in zip(cold, segments, strict=True):
        np.testing.assert_array_equal(heat.t_nominal, 0.5 * np.arange(heat.sequence.size))
        assert heat.interval_quality_flags.dtype == np.uint8
        assert heat.segment_id.dtype == np.int32
        assert heat.segment_id[-1] == len(expected_segments) - 1
        for seg, (start, end, o2_end) in enumerate(expected_segments):
            np.testing.assert_array_equal(np.flatnonzero(heat.segment_id == seg), np.arange(start, end + 1))
            assert np.all(np.diff(heat.t_o2_clock[start:end + 1]) > 0.0)
            assert (heat.t_o2_clock[start], heat.t_o2_clock[end]) == (0.0, o2_end), heat.heat_no
            nom = f"{heat.t_nominal[start]} to {heat.t_nominal[end]}"
            clock = f"{heat.t_o2_clock[start]} to {heat.t_o2_clock[end]}"
            print(f"{heat.att_idx:3d}  {heat.heat_no}   {seg:3d}  {start:4d}..{end:<4d}    {nom:>22}    {clock}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify"]:
        _verify()
    elif sys.argv[1:] in ([], ["-h"], ["--help"]):
        print("Usage: python scripts/data_io.py --verify")
    else:
        raise SystemExit("Usage: python scripts/data_io.py --verify")
