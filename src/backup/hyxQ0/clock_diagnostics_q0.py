"""Clock perturbations for deletion, holdout and uncertainty diagnostics."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src/Q0/scripts"))

from timebase_q0 import physical_clock, row_clock


def holdout_clock(segment, hold):
    """Hide scored increments when estimating interval durations."""
    t, u = segment.t_phys, segment.clock.updates
    dv = np.diff(segment.cum_o2[u])
    surviving = physical_clock(np.r_[0., np.cumsum(dv[~hold])])
    row_spans = np.diff(u)
    midrow = (u[:-1] + u[1:]) / 2
    elapsed = np.empty(len(dv))
    elapsed[~hold] = surviving.dt
    elapsed[hold] = row_spans[hold] * np.interp(
        midrow[hold], midrow[~hold], surviving.dt / row_spans[~hold])
    axis = row_clock(len(t), u, elapsed)
    return axis, elapsed, surviving


def gap_axes(segment):
    """Enumerate the individual and joint timing bounds on large PLC updates."""
    clock = segment.clock
    size = len(segment.row_id)
    for index in np.flatnonzero(clock.jump):
        for ticks in range(clock.dt_lo[index], clock.dt_hi[index] + 1):
            durations = clock.dt.copy()
            durations[index] = ticks
            yield int(segment.row_id[clock.updates[index+1]]), int(ticks), row_clock(size, clock.updates, durations)
    for side in ("lo", "hi"):
        yield "all_" + side, None, clock.bracket_time(side)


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

