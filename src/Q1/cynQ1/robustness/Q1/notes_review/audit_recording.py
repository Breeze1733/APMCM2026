"""Recheck sequence, duplicated recordings and non-ceiling flat runs from ten workbooks.

From the B题第一问 directory run: python robustness/Q1/notes_review/audit_recording.py
Optional --source accepts the official Data.7z or a folder of unpacked workbooks.
"""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare import corrected_first, ARCHIVE, duplicate_count, read_sheet


def unchanged_runs(data):
    """Count distinct runs reaching 3, 4, 5 or 6 frames; treat 65,535 as a break."""
    length = np.ones(data.shape[1], dtype=np.int32)
    thresholds = (3, 4, 5, 6)
    counts = {size: 0 for size in thresholds}
    best_length, best_end, best_col = 1, 0, 0
    for i in range(1, len(data)):
        equal = (data[i] == data[i - 1]) & (data[i] != 65535)
        length = np.where(equal, length + 1, 1)
        for size in thresholds:
            counts[size] += int(np.count_nonzero(length == size))
        col = int(np.argmax(length))
        if length[col] > best_length:
            best_length, best_end, best_col = int(length[col]), i, col
    return counts, best_length, best_end, best_col


def duplicated_profiles(data):
    channels = np.ascontiguousarray(data.T)
    dtype = np.dtype((np.void, channels.shape[1] * channels.itemsize))
    _, labels, counts = np.unique(channels.view(dtype).ravel(), return_inverse=True, return_counts=True)
    groups = [np.flatnonzero(labels == k) + 1 for k in np.flatnonzero(counts > 1)]
    return "|".join("+".join(map(str, g)) for g in sorted(groups, key=lambda g: g[0]))


def inspect(heat, source):
    matrix, text_headers = read_sheet(source)
    cols = sorted(text_headers)
    if len(cols) != 4 or cols != [0, 2048, 2049, 2050] or matrix.shape[1] != 2051:
        raise ValueError(f"Source column layout changed in {source}")
    body = matrix[1:]
    with_data = ~np.all(np.isnan(body), axis=1)
    if not np.array_equal(np.flatnonzero(with_data), np.arange(with_data.sum())):
        raise ValueError(f"Blank rows inside data block in {source}")
    body = body[with_data]
    with np.load(ROOT / "data" / f"heat{heat:02d}.npz") as cache:
        intensity, t, w, seq = [cache[k] for k in ("intensity", "t", "wavelength", "sequence")]
        heat_id = str(cache["heat_id"])
    if not (np.array_equal(body[:, 0], seq)
            and np.array_equal(matrix[0, 1:2048], w)
            and np.array_equal(body[:, 1:2048], intensity)):
        raise ValueError(f"Cache differs from source observations for attachment {heat}")
    if not np.array_equal(seq, np.arange(1, len(seq) + 1)):
        raise ValueError(f"Nonconsecutive or duplicate source sequence in attachment {heat}")
    if not np.isfinite(intensity).all():
        raise ValueError(f"Nonfinite spectral count in attachment {heat}")
    counts, length, end, col = unchanged_runs(intensity)
    start = end - length + 1
    interval = slice(start, end + 1)
    left_range = float(np.ptp(intensity[interval, col - 1])) if col else None
    right_range = float(np.ptp(intensity[interval, col + 1])) if col + 1 < len(w) else None
    return dict(heat=heat, heat_id=heat_id, source_header_sequence=text_headers[0],
                source_header_oxygen=text_headers[2048], source_header_co2=text_headers[2049],
                source_header_co=text_headers[2050], columns=matrix.shape[1], timestamp_column_present=False,
                seq_first=seq[0], seq_last=seq[-1], n_frames=len(seq), seq_breaks=int(np.sum(np.diff(seq) != 1)),
                max_abs_time_error_vs_statement_s=float(np.max(np.abs(t - (seq - seq[0]) * .5))),
                duplicate_full_frames=duplicate_count(intensity), repeated_channel_groups_1based=duplicated_profiles(intensity),
                wholly_constant_channels=int((np.ptp(intensity, axis=0) == 0).sum()),
                **{f"non_ceiling_runs_at_least_{k}_frames": v for k, v in counts.items()},
                longest_run_frames=length, first_longest_wave_nm=w[col], first_longest_t0_s=t[start],
                first_longest_t1_s=t[end], value=int(intensity[end, col]), left_range_during_run=left_range,
                right_range_during_run=right_range)


def run(folder):
    rows = []
    for number in range(1, 11):
        if number == 1:
            path = corrected_first()
        else:
            path, = folder.rglob(f"Attachment {number}. Heat No. *.xlsb")
        rows.append(inspect(number, path))
        print(f"Audited source workbook {number:02d}", flush=True)
    with (HERE / "recording_audit.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ARCHIVE)
    source = parser.parse_args().source.resolve()
    if source.is_dir():
        run(source)
    else:
        with tempfile.TemporaryDirectory() as folder:
            extract = (["7z", "x", str(source), "-o" + folder, "-y", "-bso0"] if shutil.which("7z")
                       else ["tar", "-xf", str(source), "-C", folder])
            subprocess.run(extract, check=True)
            run(Path(folder))
