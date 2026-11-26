"""Conservative offline spectral despiking, node repair and continuous closed-domain evaluation.

Reproduce from the project directory: python scripts/reconstruct.py
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.interpolate import RegularGridInterpolator
from rank_repair import apply_block_repair, fit_block_bases

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_THRESHOLD = 6.0


def _frame_interpolation(t, wavelength, x, invalid):
    """Fill each supported row along wavelength, then fill wholly unsupported rows in time."""
    out = np.array(x, dtype=np.float32, copy=True)
    row_ok = (~invalid).any(axis=1)
    if not row_ok.any():
        raise ValueError("No valid spectral observations.")
    for i in np.flatnonzero(row_ok & invalid.any(axis=1)):
        good = ~invalid[i]
        out[i, ~good] = np.interp(wavelength[~good], wavelength[good], out[i, good])
    good_rows = np.flatnonzero(row_ok)
    for i in np.flatnonzero(~row_ok):
        pos = np.searchsorted(good_rows, i)
        lo = good_rows[max(0, pos - 1)]
        hi = good_rows[min(len(good_rows) - 1, pos)]
        weight = (t[i] - t[lo]) / (t[hi] - t[lo]) if hi != lo else 0.0
        out[i] = (1 - weight) * out[lo] + weight * out[hi]
    return out


def detect(intensity, threshold=DEFAULT_THRESHOLD, baseline=False):
    """Return 0=retained, 1=invalid measurement, 2=isolated statistical candidate.

    Detection uses neighborhoods in calibrated channel index; repair/evaluation use physical coordinates.
    """
    x = np.asarray(intensity, dtype=np.float32)
    invalid = ~np.isfinite(x) | (x < 0)
    if invalid.any():
        x = _frame_interpolation(np.arange(len(x)), np.arange(x.shape[1]), x, invalid)
    background = median_filter(x, size=(1, 5), mode="nearest")
    residual = x - background
    amplitude = np.abs(residual)
    # A short-window median often equals its center; use consecutive differences for a nondegenerate scale.
    dx = np.abs(np.diff(x, axis=1, prepend=x[:, :1]))
    scale = (1.4826 / np.sqrt(2.0)) * median_filter(dx, size=(1, 17), mode="nearest")
    floor = max(1.0, float(np.quantile(dx, 0.25)) * (1.4826 / np.sqrt(2.0)))
    scale = np.maximum(scale, floor)
    spike = amplitude > threshold * scale
    # Guard broad changes: a spike must also be a two-sided local extremum in wavelength.
    spike[:, 1:-1] &= ((x[:, 1:-1] > np.maximum(x[:, :-2], x[:, 2:])) |
                        (x[:, 1:-1] < np.minimum(x[:, :-2], x[:, 2:])))
    spike[:, [0, -1]] = False
    if not baseline:
        contrast = residual / np.maximum(background, 1.0)
        temporal = contrast[1:-1]
        direction = np.sign(residual[1:-1])
        up = direction * (temporal - contrast[:-2])
        down = direction * (temporal - contrast[2:])
        # Fluctuations in nearby frames calibrate the natural temporal variability of the line contrast.
        dt = np.abs(np.diff(contrast, axis=0, prepend=contrast[:1]))
        time_scale = (1.4826 / np.sqrt(2.0)) * median_filter(dt, size=(9, 1), mode="nearest")
        time_scale = np.maximum(time_scale, 0.5 * scale / np.maximum(background, 1.0))
        spike[1:-1] &= np.minimum(up, down) > threshold * time_scale[1:-1]
        spike[[0, -1]] = False
    # Exact ADC ceiling values are a separate censoring flag; their true heights are unidentifiable.
    spike[x == 65535] = False
    flags = np.zeros(x.shape, dtype=np.uint8)
    flags[spike] = 2
    flags[invalid] = 1
    return flags


def repair(t, wavelength, intensity, mask, baseline=False):
    """Restore masked cells. All unmasked nodes are retained exactly at source precision."""
    t = np.asarray(t, dtype=float)
    wavelength = np.asarray(wavelength, dtype=float)
    x = np.asarray(intensity, dtype=np.float32)
    if x.shape != (len(t), len(wavelength)) or np.any(np.diff(t) <= 0) or np.any(np.diff(wavelength) <= 0):
        raise ValueError("Intensity shape or increasing grid is invalid.")
    invalid = np.asarray(mask, dtype=bool) | ~np.isfinite(x) | (x < 0)
    if not invalid.any():
        return x.copy()
    out = _frame_interpolation(t, wavelength, x, invalid)
    if baseline:
        return out
    rows, cols = np.nonzero(invalid)
    left = np.full(len(rows), -1, dtype=int)
    right = left.copy()
    before = left.copy()
    after = left.copy()
    # Build only four small vectors of neighboring node indices, avoiding four full-grid index maps.
    def anchors(group, target, valid, lo, hi):
        order = np.argsort(group, kind="stable")
        groups, starts = np.unique(group[order], return_index=True)
        for g, a, b in zip(groups, starts, np.r_[starts[1:], len(order)]):
            selected = order[a:b]
            good = np.flatnonzero(valid[g])
            if not len(good):
                continue
            pos = np.searchsorted(good, target[selected])
            low = pos > 0
            high = pos < len(good)
            lo[selected[low]] = good[pos[low] - 1]
            hi[selected[high]] = good[pos[high]]

    anchors(rows, cols, ~invalid, left, right)
    anchors(cols, rows, ~invalid.T, before, after)
    usable = ((left >= 0) & (right >= 0) & (before >= 0) & (after >= 0) &
              (right - left <= 12) & (rows - before <= 4) & (after - rows <= 4))
    r, c, l, h, a, b = [v[usable] for v in (rows, cols, left, right, before, after)]
    clean = ~(invalid[a, l] | invalid[a, h] | invalid[b, l] | invalid[b, h])
    r, c, l, h, a, b = [v[clean] for v in (r, c, l, h, a, b)]
    u = (wavelength[c] - wavelength[l]) / (wavelength[h] - wavelength[l])
    v = (t[r] - t[a]) / (t[b] - t[a])
    low_cont = (1 - u) * x[a, l] + u * x[a, h]
    high_cont = (1 - u) * x[b, l] + u * x[b, h]
    profile = ((1 - v) * (x[a, c] / np.maximum(low_cont, 1) - 1) +
               v * (x[b, c] / np.maximum(high_cont, 1) - 1))
    # The short-lived part of line contrast is uncertain; damp its transfer between frames.
    proposal = out[r, c] * (1.0 + 0.75 * profile)
    low_bound = np.minimum.reduce([x[r, l], x[r, h], x[a, c], x[b, c]])
    high_bound = np.maximum.reduce([x[r, l], x[r, h], x[a, c], x[b, c]])
    out[r, c] = np.clip(proposal, low_bound, high_bound)
    return out


def evaluate_surface(t, wavelength, nodes, t_query, wavelength_query):
    """Bilinear intensity at paired, broadcastable physical coordinates. Outside domain raises ValueError."""
    tq, wq = np.broadcast_arrays(t_query, wavelength_query)
    interpolate = RegularGridInterpolator((t, wavelength), nodes, method="linear", bounds_error=True)
    return interpolate(np.stack((tq, wq), axis=-1)).reshape(tq.shape)


def solve(heat):
    name = f"{heat:02d}"
    with np.load(ROOT / "data" / f"heat{name}.npz") as data:
        t, w, x = (data[k] for k in ("t", "wavelength", "intensity"))
        heat_id = str(data["heat_id"])
    flags = detect(x)
    mask = flags != 0
    local = repair(t, w, x, mask)
    fitted = {}
    if np.any(mask):
        bases = fit_block_bases(x, mask)
        nodes, used = apply_block_repair(x, mask, local, bases, diagnostics=fitted)
    else:
        nodes, used = local, np.zeros_like(mask)
    if not (np.all(np.isfinite(nodes)) and np.all(nodes >= 0) and np.array_equal(x[~mask], nodes[~mask])):
        raise RuntimeError(f"Invalid final nodes for heat {name}")
    path = ROOT / "data" / f"surface{name}.npz"
    temp = path.with_suffix(".partial.npz")
    ceiling = (x == 65535)
    locations = list(zip(*np.nonzero(mask)))
    # Per-flag audit vectors use NumPy's row-major ordering of true mask elements.
    details = np.array([fitted.get(ij,(np.nan,)*4) for ij in locations], dtype=float).reshape(-1,4)
    np.savez_compressed(temp, t=t, wavelength=w, intensity=nodes, flags=flags, mask=mask,
                        ceiling=ceiling, heat_id=heat_id, local_at_flags=local[mask],
                        rank_used_at_flags=used[mask], rank_raw_at_flags=details[:,0],
                        rank_lower_at_flags=details[:,1], rank_upper_at_flags=details[:,2],
                        rank_bounded_at_flags=details[:,3])
    temp.replace(path)
    idx = np.unravel_index(np.argmax(nodes), nodes.shape)
    result = dict(attachment=heat, heat_id=heat_id, times=len(t), wavelengths=len(w), n_cells=x.size,
                  invalid=int(np.sum(flags == 1)), spikes=int(np.sum(flags == 2)),
                  modified=int(mask.sum()), modified_pct=100 * mask.mean(), at_65535=int(ceiling.sum()),
                  rank_blended=int(used.sum()), local_fallback=int(mask.sum()-used.sum()),
                  rows_with_flags=int(np.any(mask, axis=1).sum()),
                  raw_min=float(np.nanmin(x)), raw_max=float(np.nanmax(x)), clean_min=float(nodes.min()),
                  clean_max=float(nodes.max()), max_time_s=float(t[idx[0]]), max_wavelength_nm=float(w[idx[1]]))
    print(name, heat_id, result["modified"], "modified", flush=True)
    return result


def export_changes(heats):
    """One original-row/physical-coordinate link for every flagged cell."""
    fields = ["attachment", "heat_id", "source_sequence", "time_s", "wavelength_nm",
              "channel_one_based", "flag", "observed", "restored", "left_value", "right_value",
              "previous_value", "next_value", "local_only", "rank_used", "rank6_unbounded",
              "anchor_min", "anchor_max", "rank6_bounded"]
    output = "modified_points.csv" if set(heats) == set(range(1, 11)) else "modified_points_subset.csv"
    with (ROOT / "results" / output).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for h in heats:
            with (np.load(ROOT / "data" / f"heat{h:02d}.npz") as raw,
                  np.load(ROOT / "data" / f"surface{h:02d}.npz") as final):
                x, seq, t, w = [raw[k] for k in ("intensity", "sequence", "t", "wavelength")]
                y, flags = final["intensity"], final["flags"]
                heat_id = str(final["heat_id"])
                audit = [final[key] for key in ("local_at_flags", "rank_used_at_flags", "rank_raw_at_flags",
                         "rank_lower_at_flags", "rank_upper_at_flags", "rank_bounded_at_flags")]
                for k,(i, j) in enumerate(zip(*np.nonzero(flags))):
                    writer.writerow([h, heat_id, seq[i], t[i], w[j], j + 1, flags[i, j], x[i, j], y[i, j],
                                     x[i, j-1] if j > 0 else "", x[i, j+1] if j+1 < len(w) else "",
                                     x[i-1, j] if i > 0 else "", x[i+1, j] if i+1 < len(t) else "",
                                     *[col[k] if np.isfinite(col[k]) else "" for col in audit]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heats", nargs="+", type=int, default=list(range(1, 11)))
    args = parser.parse_args()
    results = [solve(heat) for heat in args.heats]
    (ROOT / "results").mkdir(exist_ok=True)
    output = "reconstruction.csv" if set(args.heats) == set(range(1, 11)) else "reconstruction_subset.csv"
    with (ROOT / "results" / output).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    export_changes(args.heats)
