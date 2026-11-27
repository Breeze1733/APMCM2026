"""Verified raw inputs and Q0 preprocessed segment loading for Q2."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
PACKAGE = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/q2-hyx"
Q1 = ROOT / "src/Q1/hyxQ1"
Q1_HANDOFF = Q1 / "results/q1_q3_handoff.json"


Q0_HANDOFF = ROOT / "src/Q0/hyxQ0/results/q0_timebase_handoff.json"
MODEL_DIR = ROOT / ".cache/q1-hyx/models"
sys.path.insert(0, str(ROOT / "src/Q0/hyxQ0/scripts"))
from timebase_q0 import SEGMENT_FILE, read_observations, read_segments
from clock_diagnostics_q0 import blind_deletion, gap_axes, holdout_clock, oxygen_events


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def offline_lineage(mains):
    raw0, raw1 = Q0_HANDOFF.read_bytes(), Q1_HANDOFF.read_bytes()
    q0, q1 = json.loads(raw0), json.loads(raw1)
    sha0 = hashlib.sha256(raw0).hexdigest()
    lineage = q1["timebase_lineage"]
    config = lineage["q0_config"]
    if not (q0["offline_only"] is lineage["offline_only"] is True
            and lineage["q3_causal_isolated"] is True and lineage["q0_handoff_sha256"] == sha0
            and lineage["operational"] == "P0_IVS_Clock"):
        raise ValueError("Unverified Q0/Q1 offline timebase")
    targets = {r["att_idx"]: r for r in q1["targets"]}
    if set(mains) != set(targets) or set(map(int, q0["heats"])) != set(range(1, 11)) or len(mains) != 10:
        raise ValueError("Upstream heat inventory")
    names = [q1["fold_file"]]
    for i, segment in mains.items():
        heat = q0["heats"][str(i)]
        axis = heat["paths"]["P0_IVS_Clock"]
        if (heat["config"] != config or heat["operational"] != lineage["operational"]
                or heat["heat_no"] != segment.heat_no or heat["sha256"] != targets[i]["source_sha256"]):
            raise ValueError(f"Q0 lineage mismatch for {i}")
        np.testing.assert_array_equal(segment.t_phys, axis)
        for route in ("A", "B"):
            name = f"att{i:02}_{segment.heat_no}_route{route}.npz"
            with np.load(MODEL_DIR / name, allow_pickle=False) as z:
                if (z["q0_handoff_sha256"].item() != sha0 or z["q0_config"].item() != config
                        or z["source_sha256"].item() != heat["sha256"] or z["att_idx"].item() != i):
                    raise ValueError(f"Stale Q1 model {name}")
                np.testing.assert_array_equal(z["t_phys"][z["segment_id"] == 0], axis)
            names.append(name)
    if set(names) != {p.name for p in MODEL_DIR.glob("*.npz")}:
        raise ValueError("Unexpected Q1 model inventory")
    hashes = {name: file_sha(MODEL_DIR / name) for name in sorted(names)}
    def aggregate(suffix):
        lines = "".join(f"{n} {v}\n" for n, v in hashes.items() if n.endswith(suffix))
        return hashlib.sha256(lines.encode()).hexdigest()
    return dict(**lineage, q0_segments_sha256=file_sha(SEGMENT_FILE),
                q1_handoff_sha256=hashlib.sha256(raw1).hexdigest(),
                model_sha256=hashes, model_inventory_sha256=aggregate(".npz"),
                route_a_sha256=aggregate("_routeA.npz"), route_b_sha256=aggregate("_routeB.npz"),
                causal_fold_sha256=hashes[q1["fold_file"]], exact_seg0_clocks=len(mains))


def load_heats(*, observations_only=False):
    # Import without leaving bytecode in the read-only Q1 source directory.
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Q1 / "scripts"))
    try:
        from data_io import list_attachments, load_all_heats
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = previous
    expected = {r["att_idx"]: r["source_sha256"]
                for r in json.loads(Q1_HANDOFF.read_bytes())["targets"]}
    sources = list_attachments()
    if set(sources) != set(range(1, 11)) or sources.keys() != expected.keys():
        raise ValueError("Q1 attachment inventory differs from the handoff")
    for i, path in sources.items():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected[i]:
                raise ValueError(f"Attachment {i} differs from approved Q1 source")
    # Disable Q1 cache writes, including on corrupt or obsolete raw caches.
    heats = ([read_observations(sources[i]) for i in sorted(sources)] if observations_only
             else load_all_heats(use_cache=False))
    for h in heats:
        if h.provenance["source_sha256"] != expected[h.att_idx]:
            raise ValueError(f"Source changed during read: {h.att_idx}")
    return heats


def extract_segments(heat):
    """Read the preprocessed Q0 observations, clock bounds and gap masks."""
    return read_segments(heat)
