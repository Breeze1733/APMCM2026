"""Observed startup and interior response delays on a half-second clock."""
import numpy as np
from scipy.signal import find_peaks


STEP = .5
FLANK_S = 8.
STARTUP_PERSISTENCE_S = 3.


def _mad(values):
    return 1.4826 * np.median(abs(values - np.median(values)))


def _record(segment, event, gas, status, **values):
    row = dict(attachment=segment.att, heat_no=segment.heat_no, segment_id=segment.segment_id,
               event=event, gas=gas, status=status, oxygen_event_s=None, gas_event_s=None,
               observed_lag_s=None, lag_lo_s=None, lag_hi_s=None, best_candidate_lag_s=None,
               candidate_lags_s="", flow_before_m3_s=None, flow_after_m3_s=None, score=None,
               search_lo_s=None, search_hi_s=None, gas_threshold_m3_s=None)
    return row | values


def _oxygen_start(time, volume):
    valid = np.isfinite(volume)
    samples = np.flatnonzero(valid)
    increases = np.flatnonzero(np.diff(volume[samples]) > 0)
    if not len(increases):
        return None
    first, left, right = samples[0], samples[increases[0]], samples[increases[0] + 1]
    update_times = time[samples[increases + 1]]
    cadence = np.median(np.diff(update_times)) if len(update_times) > 1 else STEP
    if volume[first] > 0 and (left == first or time[right] - time[first] <= 2 * cadence):
        return None, time[first]
    return time[left], time[right]


def _startup(segment, gas, signal, oxygen):
    t = segment.t
    finite = np.isfinite(signal)
    if not finite.any():
        return _record(segment, "startup", gas, "missing_signal")
    if segment.segment_id != 0:
        return _record(segment, "startup", gas, "source_outside_segment")
    if oxygen is None:
        return _record(segment, "startup", gas, "insufficient_oxygen_excitation")
    baseline_rows = np.flatnonzero(finite & (t <= t[0] + 5))[:3]
    if not finite[0] or len(baseline_rows) < 3:
        return _record(segment, "startup", gas, "insufficient_baseline")
    initial = signal[baseline_rows]
    baseline = np.median(initial)
    # A sustained 5%-range rise relative to the recorded background, above its noise.
    excursion = np.quantile(signal[finite], .95) - baseline
    if excursion <= max(4 * _mad(initial), np.finfo(float).eps * max(1., abs(baseline))):
        return _record(segment, "startup", gas, "no_sustained_rise")
    threshold = baseline + max(.05 * excursion, 4 * _mad(initial))
    # A rise beginning inside the initial baseline window is retained if its
    # pre-rise samples still establish the low level.
    high = finite & (signal >= threshold)
    below = np.flatnonzero(finite & ~high)
    breaks = np.r_[True, (np.diff(t) > STARTUP_PERSISTENCE_S) | ~high[:-1]]
    starts = np.flatnonzero(high & breaks)
    for i in starts:
        previous = below[below < i]
        j = np.searchsorted(t, t[i] + STARTUP_PERSISTENCE_S)
        if len(previous) == 0 or j >= len(t) or j - i < 2:
            continue
        if not high[i:j + 1].all() or np.any(np.diff(t[i:j + 1]) > STARTUP_PERSISTENCE_S):
            continue
        source_lo, source_hi = oxygen
        lag = t[i] - source_hi
        status = "left_censored_source" if source_lo is None else "observed_startup"
        if lag < 0 and (source_lo is None or t[i] < source_lo):
            status = "gas_precedes_oxygen"
        elif lag < 0:
            status = "overlapping_startup_brackets"
        return _record(segment, "startup", gas, status, oxygen_event_s=source_hi,
                       gas_event_s=t[i], observed_lag_s=lag, lag_lo_s=t[previous[-1]] - source_hi,
                       lag_hi_s=None if source_lo is None else t[i] - source_lo,
                       gas_threshold_m3_s=threshold)
    return _record(segment, "startup", gas, "no_sustained_rise", gas_threshold_m3_s=threshold)


def _grid_observations(time, signal, grid):
    """Interpolate locally for event detection, withholding long gaps and missing signals."""
    values = np.interp(grid, time, signal)
    right = np.searchsorted(time, grid)
    left = (right - 1).clip(0)
    right = right.clip(0, len(time) - 1)
    unsupported = (time[right] != grid) & (time[right] - time[left] > FLANK_S / 2)
    values[unsupported] = np.nan
    return values


def _changes(signal, width):
    windows = np.lib.stride_tricks.sliding_window_view(signal, width)
    supported = np.isfinite(windows).sum(axis=1) >= .8 * width
    level = np.full(len(windows), np.nan)
    level[supported] = np.nanmedian(windows[supported], axis=1)
    before = np.full(len(signal), np.nan)
    after = before.copy()
    before[width:] = level[:-1]
    after[:len(level)] = level
    return before, after


def _event_edges(before, after, signal, width):
    change = after - before
    finite = np.isfinite(change)
    if not finite.any():
        return np.array([], dtype=int)
    spread = np.ptp(np.quantile(signal[np.isfinite(signal)], [.1, .9]))
    threshold = max(3 * _mad(change[finite]), .05 * spread,
                    np.finfo(float).eps * max(1., np.nanmax(abs(signal))))
    peaks = []
    for direction in (1, -1):
        score = np.where(finite, direction * change, -np.inf)
        detected, _ = find_peaks(score, height=threshold, prominence=threshold, distance=width)
        peaks.extend(detected)
    return np.sort(np.asarray(peaks, dtype=int))


def _shape_score(source, target):
    valid = np.isfinite(source) & np.isfinite(target)
    if valid.sum() < .8 * len(valid):
        return np.nan
    x, y = source[valid], target[valid]
    x = x - x.mean()
    y = y - y.mean()
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return x @ y / scale if scale > 0 else np.nan


def _timing_bracket(time, point):
    """Previous and next observed ticks around a detected transition; not a CI."""
    hi = min(len(time) - 1, np.searchsorted(time, point, side="left"))
    lo = max(0, hi - 1)
    return time[lo], time[hi]


def _interior(segment, grid, flow, gas, raw_signal):
    width = round(FLANK_S / STEP)
    label = "interior"
    if len(grid) < 4 * width:
        return [_record(segment, label, gas, "insufficient_history")]
    signal = _grid_observations(segment.t, raw_signal, grid)
    oxygen_observations = segment.t[np.isfinite(segment.cum_o2)]
    gas_observations = segment.t[np.isfinite(raw_signal)]
    before, after = _changes(flow, width)
    gas_before, gas_after = _changes(signal, width)
    oxygen_edges = _event_edges(before, after, flow, width)
    detector_edges = _event_edges(gas_before, gas_after, signal, width)
    inside = (grid >= grid[0] + FLANK_S) & (grid <= grid[-1] - FLANK_S)
    detector_edges = detector_edges[inside[detector_edges]]
    flow_change = after - before
    gas_change = gas_after - gas_before
    sign = np.sign(flow_change)
    detector_sign = np.sign(gas_change)
    rows = []
    for src in oxygen_edges:
        if not inside[src]:
            continue
        oxygen_time = grid[src]
        alternatives = oxygen_edges[sign[oxygen_edges] == sign[src]]
        k = np.searchsorted(alternatives, src)
        prev_src = alternatives[k - 1] if k else 0
        next_src = alternatives[k + 1] if k + 1 < len(alternatives) else len(grid)
        # Adjacent oxygen changes of the same direction delimit support. Also
        # retain target changes before the source as a direction control.
        support = (
            (detector_edges > prev_src) & (detector_edges < next_src)
            & (detector_sign[detector_edges] == sign[src])
        )
        candidates = []
        for det in detector_edges[support]:
            score = _shape_score(flow[src-width:src+width], signal[det-width:det+width])
            if score >= .8:
                candidates.append((float(score), det))
        candidates.sort(reverse=True)
        fields = dict(oxygen_event_s=oxygen_time, flow_before_m3_s=before[src], flow_after_m3_s=after[src],
                      search_lo_s=grid[max(prev_src, width)] - oxygen_time,
                      search_hi_s=grid[min(next_src, len(grid) - 1 - width)] - oxygen_time)
        if not candidates:
            rows.append(_record(segment, label, gas, "no_matching_transition", **fields))
            continue
        score, det = candidates[0]
        gas_time = grid[det]
        best_lag = gas_time - oxygen_time
        fields.update(gas_event_s=gas_time, score=score, best_candidate_lag_s=best_lag,
                      candidate_lags_s="|".join(str(grid[d] - oxygen_time) for _, d in candidates))
        if len(candidates) > 1:
            rows.append(_record(segment, label, gas, "ambiguous_candidates", **fields))
        elif best_lag < 0:
            rows.append(_record(segment, label, gas, "reverse_candidate", **fields))
        else:
            source_lo, source_hi = _timing_bracket(oxygen_observations, oxygen_time)
            target_lo, target_hi = _timing_bracket(gas_observations, gas_time)
            fields.update(lag_lo_s=target_lo - source_hi, lag_hi_s=target_hi - source_lo)
            # When enough intervening history is observed, a candidate whose
            # source contrast has already disappeared is not a persistent step
            # response; retain its candidate lag for audit.
            bridge = flow[src+width:det-width]
            finite_bridge = bridge[np.isfinite(bridge)]
            intervening_response = np.any((detector_edges > src + width) & (detector_edges < det - width))
            if intervening_response:
                status = "intervening_gas_transition"
            elif len(bridge) >= width and len(finite_bridge) < .8 * len(bridge):
                status = "unsupported_history"
            elif len(finite_bridge) >= width and (
                    np.median(sign[src] * (finite_bridge - before[src])) < .25 * abs(flow_change[src])):
                status = "loss_of_source_contrast"
            elif best_lag == 0 and (
                    source_hi != oxygen_time or target_hi != gas_time
                    or source_hi - source_lo > STEP or target_hi - target_lo > STEP):
                status = "overlapping_zero"
            elif best_lag > 0 and fields["lag_lo_s"] <= 0:
                status = "overlapping_zero"
            else:
                status = "identified_zero" if best_lag == 0 else "identified"
                fields["observed_lag_s"] = best_lag
            rows.append(_record(segment, label, gas, status, **fields))
    return rows or [_record(segment, label, gas, "insufficient_excitation")]


def estimate_delays(segment):
    """Report observed gas startup markers and isolated interior transition matches."""
    t, volume, co2, co = segment.t, segment.cum_o2, segment.co2, segment.co
    oxygen = _oxygen_start(t, volume)
    gases = (("CO2", co2), ("CO", co))
    records = [_startup(segment, name, signal, oxygen) for name, signal in gases]
    channels = [(name, signal) for name, signal in gases if np.isfinite(signal).any()]
    if not channels:
        return records + [_record(segment, "interior", "CO2+0.5CO", "missing_signal")]
    grid = np.arange(round(t[0] / STEP), round(t[-1] / STEP) + 1) * STEP
    width = round(FLANK_S / STEP)
    flow = np.full(len(grid), np.nan)
    if len(grid) > 2 * width:
        cumulative = _grid_observations(t, volume, grid)
        windows = np.lib.stride_tricks.sliding_window_view(np.isfinite(cumulative), 2 * width + 1)
        enough = windows.mean(axis=1) >= .8
        secants = (cumulative[2*width:] - cumulative[:-2*width]) / (2 * FLANK_S)
        flow[width:-width] = np.where(enough, secants, np.nan)
    # Startup induction and same-direction transient matches are separate estimands.
    # The startup marker does not gate either side of the transient search.
    if np.any(np.isfinite(co2) & np.isfinite(co)):
        channels.append(("CO2+0.5CO", co2 + .5 * co))
    for name, signal in channels:
        records.extend(_interior(segment, grid, flow, name, signal))
    return records
