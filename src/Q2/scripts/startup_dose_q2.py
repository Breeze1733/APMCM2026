"""Conditional flow-dependent delay from the observed oxygen dose to a startup marker."""
import numpy as np
import pandas as pd


def recorded_doses(segments, events):
    """Measure only the dose between two recorded times on the same input clock."""
    lookup = {(s.att, s.segment_id): s for s in segments}
    rows = []
    for e in events.itertuples(index=False):
        if e.event != "startup" or e.status not in ("observed_startup", "left_censored_source"):
            continue
        segment = lookup[e.attachment, e.segment_id]
        src, det = segment.t.searchsorted([e.oxygen_event_s, e.gas_event_s])
        dose = segment.cum_o2[det] - segment.cum_o2[src]
        rows.append(dict(attachment=e.attachment, gas=e.gas, dose_m3=dose,
                         time_source=segment.time_source, source_status=e.status,
                         observed_marker_lag_s=e.observed_lag_s,
                         mean_marker_flow_m3_s=dose / e.observed_lag_s if e.observed_lag_s > 0 else np.nan))
    return pd.DataFrame(rows, columns=["attachment", "gas", "dose_m3", "time_source", "source_status",
                                       "observed_marker_lag_s", "mean_marker_flow_m3_s"])


def passage_bounds(segment, dose):
    """Bracket first passage of the required volume using only observed rows."""
    volume, t = segment.cum_o2, segment.t
    if not np.isfinite(dose) or dose < 0 or np.any(np.diff(volume) < 0):
        raise ValueError("First passage requires a nonnegative dose and an ordered oxygen counter")
    reached = np.maximum(np.searchsorted(volume, volume + dose), np.arange(len(t)))
    good = reached < len(t)
    upper, lower = np.full(len(t), np.nan), np.full(len(t), np.nan)
    upper[good] = t[reached[good]] - t[good]
    lower[good] = t[np.maximum(reached[good]-1, np.flatnonzero(good))] - t[good]
    return lower, upper


def add_conditional_delays(curves, segments, doses):
    """For each heat borrow the median measured dose from the other available heats."""
    for gas in ("CO2", "CO"):
        lo, hi = (f"{gas}_dose_delay_{side}_s" for side in ("lo", "hi"))
        curves[lo] = np.nan
        curves[hi] = np.nan
        for s in segments:
            train = doses.loc[(doses.attachment != s.att) & (doses.gas == gas), "dose_m3"]
            if train.empty:
                continue
            use = (curves.att == s.att) & (curves.segment_id == s.segment_id) & curves.observed
            bounds = passage_bounds(s, float(train.median()))
            curves.loc[use, [lo, hi]] = np.column_stack(bounds)


def constant_flow_lookup(doses, flows=(2.35, 3.5, 4., 4.35, 4.74, 5., 5.5)):
    """Grid waiting times under a sustained constant flow and a transferable marker dose."""
    rows = []
    for gas in ("CO2", "CO"):
        anchors = doses.loc[doses.gas == gas]
        dose = anchors.dose_m3.median()
        for q in flows:
            rows.append(dict(gas=gas, assumed_flow_m3_s=q, anchor_heats=len(anchors),
                             median_marker_dose_m3=dose,
                             min_anchor_mean_flow_m3_s=anchors.mean_marker_flow_m3_s.min(),
                             max_anchor_mean_flow_m3_s=anchors.mean_marker_flow_m3_s.max(),
                             conditional_delay_s=np.ceil(2 * dose / q) / 2))
    return pd.DataFrame(rows)
