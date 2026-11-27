"""Verified Q1 ingestion and segment-local, offline PLC timing for Q2."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.ndimage import percentile_filter

ROOT = Path(__file__).resolve().parents[4]
PACKAGE = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/q2-hyx"
Q1 = ROOT / "src/Q1/hyxQ1"
Q1_HANDOFF = Q1 / "results/q1_q3_handoff.json"


Q0_HANDOFF = ROOT / "src/Q0/hyxQ0/results/q0_timebase_handoff.json"
MODEL_DIR = ROOT / ".cache/q1-hyx/models"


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
    return dict(**lineage, q1_handoff_sha256=hashlib.sha256(raw1).hexdigest(),
                model_sha256=hashes, model_inventory_sha256=aggregate(".npz"),
                route_a_sha256=aggregate("_routeA.npz"), route_b_sha256=aggregate("_routeB.npz"),
                causal_fold_sha256=hashes[q1["fold_file"]], exact_seg0_clocks=len(mains))


def load_heats():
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
    heats = load_all_heats(use_cache=False)
    for h in heats:
        if h.provenance["source_sha256"] != expected[h.att_idx]:
            raise ValueError(f"Source changed during read: {h.att_idx}")
    return heats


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


def extract_segments(heat):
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


def blind_deletion(segments):
    """Delete *updates* before inference. Reference tick counts use the undeleted clock.
    
    The reference is a dense-heat timing estimate, not an independent instrument.
    Two schedule phases move the long ramp deletion into steady blow and vice versa.
    """
    main = {s.att: s for s in segments if s.segment_id == 0}
    schedule = np.maximum(1, np.rint(main[5].clock.dt).astype(int))
    results = []
    for att, s in main.items():
        if att == 5:
            continue
        rows = s.clock.updates
        volume, truth = s.cum_o2[rows], s.t_phys[rows]
        for phase in (0, len(schedule)//2):
            gaps = np.resize(np.roll(schedule, phase), len(rows))
            keep = np.unique(np.minimum(np.r_[0, gaps.cumsum()], len(rows)-1))
            ref = truth[keep]
            rates = np.diff(volume)/np.diff(truth)
            # Independent dense oxygen transition anchors, mapped through deletion.
            events = oxygen_events(truth[1:], rates)
            expected_ticks = np.r_[0, np.cumsum(np.maximum(1,np.rint(np.diff(truth))))][keep]
            for quantile, window, direction in ((.25, 12, "both"), (.15, 12, "both"),
                                                 (.35, 12, "both"), (.25, 8, "both"),
                                                 (.25, 18, "both"), (.25, 12, "left"),
                                                 (.25, 12, "right")):
                fit = physical_clock(volume[keep], quantile, window, direction)
                times = np.interp(list(events.values()), ref, fit.time)
                recovered = oxygen_events((fit.time[1:]+fit.time[:-1])/2,
                                          np.diff(volume[keep])/fit.dt)
                results.append(dict(att=att, phase=phase, quantile=quantile, window=window,
                                    direction=direction, n=len(keep)-1,
                                    reference="sum of inferred dense-update integer ticks",
                                    tick_accuracy=float(np.mean(np.rint(fit.dt)==np.diff(expected_ticks))),
                                    tick_mae=float(np.mean(abs(fit.dt-np.diff(ref)))),
                                    clock_error_at_reference_event_s=dict(zip(events, times-list(events.values()))),
                                    event_error_s={k:recovered[k]-v if k in recovered else None
                                                   for k,v in events.items()}))
    return results


def oxygen_events(t, flow):
    """Search ordered oxygen-only changes in broad fractional blow windows."""
    events = {}
    if len(t) < 8 or t[-1]-t[0] < 200:
        return events
    progress = (t-t[0])/(t[-1]-t[0])
    change = np.interp(t+6, t, flow) - np.interp(t-6, t, flow)
    for name, a, b, sign, minimum in (("up1", .04, .16, 1, .4),
                                      ("dn1", .13, .27, -1, .15),
                                      ("up2", .23, .48, 1, .15),
                                      ("dn2", .74, .96, -1, .15)):
        i = np.argmax(np.where((progress>=a)&(progress<b), sign*change, -np.inf))
        if sign*change[i] >= minimum:
            events[name] = float(t[i])
    return events

