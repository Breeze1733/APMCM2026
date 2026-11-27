"""Verified, read-only Q1/Q2 bridge. All segment coordinates are zero based."""
import hashlib
import json
import os
import sys
from zipfile import BadZipFile
from pathlib import Path
from dataclasses import dataclass
import numpy as np

sys.dont_write_bytecode = True
PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[2]
CACHE = ROOT / ".cache/q0-hyx"
from timebase_q0 import list_attachments, prepare_segments, read_for_preprocessing
from features_q0 import BlindQueryInput, FullQueryInput


@dataclass
class Heat:
    id: int
    name: str
    group: str
    t_phys: np.ndarray
    t_nom: np.ndarray
    raw: FullQueryInput
    meta: dict


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_npz(path, arrays):
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    try:
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def verified_heats(force_rebuild=False):
    targets = json.loads((ROOT / "src/Q1/hyxQ1/results/q1_q3_handoff.json").read_bytes())["targets"]
    hashes = {}
    for rec in targets:
        a = rec["att_idx"]
        path = ROOT / "Data" / f"Attachment {a}. Heat No. {rec['heat_no']}.xlsb"
        hashes[str(a)] = digest(path)
        if hashes[str(a)] != rec["source_sha256"]:
            raise ValueError(f"Unapproved attachment {a}")
    if set(hashes) != set(map(str, range(1, 11))):
        raise ValueError("Incomplete source inventory")
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "q0_verified_heats.npz"
    key = dict(sources=hashes, bridge=digest(Path(__file__)),
               timebase=digest(PACKAGE / "scripts/timebase_q0.py"),
               q1=digest(ROOT / "src/Q1/hyxQ1/scripts/data_io.py"))
    payload = None
    if path.exists() and not force_rebuild:
        try:
            with np.load(path, allow_pickle=False) as z:
                if json.loads(str(z["key"])) == key:
                    payload = dict(z)
        except (BadZipFile, KeyError, ValueError, EOFError):
            # The raw hashes were checked above. Rebuild only the derived cache.
            payload = None
    cold = payload is None
    if cold:
        payload = {"key": json.dumps(key)}
        for source in list_attachments().values():
            h = read_for_preprocessing(source)
            segments = prepare_segments(h)
            s = segments[0]
            bands = []
            for lo, hi in [(400, 950), (585, 593), (763, 773)]:
                wl = (h.wavelengths >= lo) & (h.wavelengths <= hi)
                bands.append(h.intensity[:len(s.row_id), wl].mean(axis=1, dtype=float))
            total, na, potassium = bands
            meta = dict(heat_no=h.heat_no, seg0=[0, int(s.row_id[-1])],
                        excluded=[dict(segment=int(v.segment_id), first=int(v.row_id[0]),
                                       last=int(v.row_id[-1]), break_increment_m3=v.break_increment)
                                  for v in segments[1:]],
                        brightness_p05_p50_p95=np.percentile(total, [5, 50, 95]).tolist(),
                        sha256=hashes[str(h.att_idx)])
            p = str(h.att_idx) + "_"
            for k, arr in dict(tp=s.t_phys, tn=s.t_nominal, co=s.co, co2=s.co2, o2=s.cum_o2,
                               na=na / np.maximum(total, 1.), potassium=potassium / np.maximum(total, 1.),
                               brightness=total, meta=json.dumps(meta)).items():
                payload[p + k] = arr
        atomic_npz(path, payload)
    heats = {}
    for rec in targets:
        a = rec["att_idx"]
        def get(k):
            return payload[f"{a}_{k}"]
        blind = BlindQueryInput(get("co2"), get("co"), get("na"), get("potassium"))
        heats[a] = Heat(a, rec["heat_no"], rec["group"], get("tp"), get("tn"),
                        FullQueryInput(blind, get("o2")), json.loads(str(get("meta"))))
    return heats, cold, key
