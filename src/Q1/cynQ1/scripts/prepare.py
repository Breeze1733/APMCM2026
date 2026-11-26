"""Read the ten supplied single-sheet BIFF12 workbooks and audit their spectral blocks.

Run: python scripts/prepare.py
Optional: --source points to Data.7z or the already extracted .xlsb directory.
Requires Python 3.10+, NumPy; archive extraction uses 7z or system tar.
"""
import argparse
import csv
import hashlib
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
ARCHIVE = PROJECT / "data" / "Data.7z"
U32 = struct.Struct("<I").unpack_from
F64 = struct.Struct("<d").unpack_from


def records(buf):
    """Yield (BIFF12 record ID, payload start, payload length) without materializing slices."""
    pos = 0
    while pos < len(buf):
        record_id = buf[pos]
        pos += 1
        if record_id & 128:
            record_id = (record_id & 127) | (buf[pos] << 7)
            pos += 1
        size = 0
        shift = 0
        while True:
            byte = buf[pos]
            pos += 1
            size |= (byte & 127) << shift
            if byte < 128:
                break
            shift += 7
        yield record_id, pos, size
        pos += size


def read_sheet(path):
    """Read the record types present in the supplied workbooks; reject unknown cell types."""
    with ZipFile(path) as z:
        sheets = [s for s in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.bin", s)]
        if len(sheets) != 1:
            raise ValueError(f"{path}: expected one sheet, got {sheets}")
        sst = z.read("xl/sharedStrings.bin")
        strings = []
        for k, pos, n in records(sst):
            if k == 19:  # BrtSSTItem
                length, = U32(sst, pos + 1)
                strings.append(sst[pos + 5:pos + 5 + 2 * length].decode("utf-16le"))
        buf = z.read(sheets[0])
    header_text = {}
    in_data = False
    for k, p, n in records(buf):
        if k == 148:  # BrtWsDim
            r0, r1, c0, c1 = struct.unpack_from("<IIII", buf, p)
            if (r0, c0) != (0, 0):
                raise ValueError("Unexpected sheet origin")
            a = np.full((r1 + 1, c1 + 1), np.nan)
        elif k == 145:   # BrtBeginSheetData
            in_data = True
        elif k == 146:   # BrtEndSheetData
            break
        elif in_data:
            if k == 0:
                row, = U32(buf, p)
                continue
            col, = U32(buf, p)
            if k == 2:  # BrtCellRk, high 30 bits of a double or signed int
                rk, = U32(buf, p + 8)
                if rk & 2:
                    signed = rk if rk < 2**31 else rk - 2**32
                    val = signed >> 2
                else:
                    val = struct.unpack("<d", struct.pack("<II", 0, rk & 0xfffffffc))[0]
                a[row, col] = val / 100 if rk & 1 else val
            elif k == 5:  # BrtCellReal
                a[row, col], = F64(buf, p + 8)
            elif k == 7 and row == 0:  # BrtCellIsst
                idx, = U32(buf, p + 8)
                header_text[col] = strings[idx]
            elif k != 1:  # BrtCellBlank
                raise ValueError(f"{path.name} r{row} c{col}: unexpected BIFF12 record {k}")
    return a, header_text


def duplicate_count(a):
    # Byte-level comparison of full rows (spectral values in these files are finite).
    a = np.ascontiguousarray(a)
    encoded = a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).ravel()
    return len(encoded) - len(np.unique(encoded))


def convert(path, heat, heat_name):
    a, labels = read_sheet(path)
    expected = [{"Sequence", "序列Sequence", "序列"}, {"Cumulative oxygen consumption", "YQXH", "累积耗氧量"},
                {"CO₂ concentration", "CO2浓度"}, {"CO concentration", "CO浓度"}]
    idx = sorted(labels)
    if (len(idx) != 4 or any(labels[c].strip() not in names for c, names in zip(idx, expected))
            or idx[0] != 0 or idx[-3:] != list(range(a.shape[1]-3, a.shape[1]))):
        raise ValueError(f"{path.name}: unexpected sheet header {labels}")
    wavelength = a[0, 1:idx[1]].copy()
    body = a[1:]
    body = body[~np.all(np.isnan(body), axis=1)]
    sequence = body[:, 0]
    if not np.array_equal(sequence, np.arange(1, len(body)+1)):
        raise ValueError(f"{path.name}: nonconsecutive sequence; inspect before assigning time")
    if not np.all(np.isfinite(wavelength)) or not np.all(np.diff(wavelength) > 0):
        raise ValueError(f"{path.name}: invalid wavelength axis")
    t = (sequence - sequence[0]) * 0.5
    intensity = np.ascontiguousarray(body[:, 1:idx[1]].astype("float32"))
    if not np.array_equal(intensity, body[:, 1:idx[1]], equal_nan=True):
        raise ValueError(f"{path.name}: float32 storage loses a spectral observation")
    output = PROJECT / "data" / f"heat{heat:02d}.npz"
    tmp = output.with_suffix(".partial.npz")
    np.savez_compressed(tmp, t=t, wavelength=wavelength, intensity=intensity,
                        sequence=sequence.astype("int32"), heat_id=heat_name)
    tmp.replace(output)
    if heat == 1:
        np.savetxt(PROJECT/"results/heat01_process_corrected.csv", np.column_stack((sequence,t,body[:,-3:])), delimiter=",", fmt=["%d","%.1f","%.2f","%.2f","%.2f"], header="sequence,time_s,cumulative_oxygen_m3,co2,co", comments="")
    vals = intensity[np.isfinite(intensity)]
    max_rows, max_cols = np.where(intensity == vals.max())
    ceiling_counts = (intensity == 65535).sum(axis=1)
    diff = np.diff(wavelength)
    q = np.quantile(vals, [.01, .5, .99, .999])
    print(f"Heat {heat:02d} {heat_name} {intensity.shape} [{vals.min()}, {vals.max()}], {len(max_rows)} maxima", flush=True)
    return dict(attachment=heat, heat_id=heat_name, original_file=path.name,
                xlsb_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                frames=len(t), channels=len(wavelength), cells=intensity.size,
                sequence_first=int(sequence[0]), sequence_last=int(sequence[-1]),
                time_last_s=t[-1], wavelength_min_nm=wavelength[0], wavelength_max_nm=wavelength[-1],
                spacing_min_nm=round(float(diff.min()), 6), spacing_max_nm=round(float(diff.max()), 6),
                finite=vals.size, missing_nonfinite=intensity.size-vals.size,
                negative=int(np.sum(vals<0)), zero=int(np.sum(vals==0)), minus_one=int(np.sum(vals==-1)),
                min_value=vals.min(), p01=q[0], median=q[1], p99=q[2], p999=q[3], max_value=vals.max(),
                count_at_max=len(max_rows), rows_with_max=len(np.unique(max_rows)), cols_with_max=len(np.unique(max_cols)),
                count_at_65535=int(ceiling_counts.sum()), rows_at_65535=int(np.count_nonzero(ceiling_counts)),
                most_65535_in_a_frame=int(ceiling_counts.max()),
                duplicate_spectra=duplicate_count(intensity), duplicate_channel_profiles=duplicate_count(intensity.T),
                constant_rows=int(np.sum(np.ptp(intensity, axis=1)==0)), constant_columns=int(np.sum(np.ptp(intensity, axis=0)==0)),
                channels_1_2_equal=np.array_equal(intensity[:,0],intensity[:,1]),
                channels_2_3_equal=np.array_equal(intensity[:,1],intensity[:,2]),
                last_two_equal=np.array_equal(intensity[:,-2],intensity[:,-1]))


def corrected_first():
    path = PROJECT / "data" / "附件1.炉号-6B03205.xlsb"
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != "8c73aaefadb9c8d8c3f83b193d9b4583dcfdfb239446c69b7eacd4120820783c":
        raise ValueError("Place the supplied corrected heat 1 workbook in data/")
    return path


def run(source_dir):
    files = {}
    for path in source_dir.rglob("*.xlsb"):
        m = re.fullmatch(r"Attachment (\d+)\. Heat No\. (\w+)\.xlsb", path.name)
        if m:
            number = int(m[1])
            if number in files:
                raise ValueError(f"Duplicate source file for attachment {number}")
            files[number] = (path, m[2])
    files[1] = (corrected_first(), "6B03205")
    if set(files) != set(range(1, 11)):
        raise ValueError(f"Expected ten unique workbooks, found {sorted(files)}")
    for dirname in ["results", "data"]:
        (PROJECT / dirname).mkdir(parents=True, exist_ok=True)
    audit_rows = []
    for number in sorted(files):
        path, name = files[number]
        audit_rows.append(convert(path, number, name))
    with (PROJECT / "results/audit.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(audit_rows[0]))
        writer.writeheader()
        writer.writerows(audit_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ARCHIVE)
    source = parser.parse_args().source.resolve()
    if source.is_dir():
        run(source)
    elif source.is_file():
        with tempfile.TemporaryDirectory() as tmp:
            if shutil.which("7z"):
                cmd = ["7z", "x", str(source), "-o" + tmp, "-y", "-bso0"]
            else:
                cmd = ["tar", "-xf", str(source), "-C", tmp]
            subprocess.run(cmd, check=True)
            run(Path(tmp))
    else:
        parser.error(f"Data source does not exist: {source}")
