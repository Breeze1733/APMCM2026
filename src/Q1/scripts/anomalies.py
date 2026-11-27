"""Sensor, transient and advisory diagnostics on zero-based native channels."""
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

FLAG_BITS = dict(SATURATION=1, DUPLICATE_EDGE=2, HOT_PRIMARY=4,
                 HOT_SECONDARY=8, PIXEL_OUTLIER=16, FRAME_ADVISORY=32)
HARD_COLUMNS = FLAG_BITS["DUPLICATE_EDGE"] | FLAG_BITS["HOT_PRIMARY"]


def fill_rows(x, ok, coords):
    """Linear native-coordinate initialization with constant end extension."""
    y = np.array(x, dtype=float, copy=True)
    for i in np.flatnonzero(~ok.all(axis=1)):
        good = ok[i]
        if good.any():
            y[i,~good] = np.interp(coords[~good], coords[good], y[i,good])
        else:
            y[i] = 0
    return y


def estimate_working_noise_scale(I, valid_mask=None):
    """Use the mixed 2x2 difference / 2 (unit variance gain for white noise).
    Bin by four-pixel mean. Fit squared 1.5*MAD in populated unsaturated bins.
    This is a working dispersion scale in counts, not a CCD gain measurement.
    """
    x = np.asarray(I, dtype=float)
    valid = np.isfinite(x) & (x < 65535)
    if valid_mask is not None:
        valid &= valid_mask
    a, b, c, d = x[:-1:4, :-1], x[:-1:4, 1:], x[1::4, :-1], x[1::4, 1:]
    keep = valid[:-1:4, :-1] & valid[:-1:4, 1:] & valid[1::4, :-1] & valid[1::4, 1:]
    level = ((a+b+c+d)*0.25)[keep]
    diff = ((a-b-c+d)*0.5)[keep]
    bins = []
    for lo, hi in zip((0,500,1000,2000,5000,10000,20000), (500,1000,2000,5000,10000,20000,40000)):
        mask = (level >= lo) & (level < hi)
        if mask.sum() >= 32:
            r = diff[mask]
            bins.append(dict(lo=lo, hi=hi, n=int(mask.sum()), intensity=float(np.median(level[mask])),
                             dispersion=float(1.5*np.median(abs(r-np.median(r))))))
    if len(bins) >= 2:
        # Limit leverage of broad bright-band bins in the variance regression.
        from scipy.optimize import nnls
        means = np.array([z["intensity"] for z in bins])
        var = np.square([z["dispersion"] for z in bins])
        design = np.column_stack((np.ones_like(means), means))
        (floor, gain), _ = nnls(design / np.maximum(var[:, None], 1), var / np.maximum(var, 1))
        sigma0, g = max(5., np.sqrt(floor)), max(.05, gain)
    else:
        sigma0, g = 20., 1.
    return float(sigma0), float(g), dict(operator="(a-b-c+d)/2 on 2x2 cells", mad_factor=1.5, bins=bins)


def detect_sensor_flags(I, wavelengths):
    x = np.asarray(I, dtype=float)
    flags = (x >= 65535).astype(np.uint8)
    dup = []
    for j, neighbor in ((0,1),(1,2),(-1,-2)):
        ok = np.isfinite(x[:, j]) & np.isfinite(x[:, neighbor])
        if ok.any() and np.array_equal(x[ok,j], x[ok,neighbor]):
            dup.append(j % len(wavelengths))
    sample = x[::3]
    level = np.nanmedian(sample, axis=0)
    neighbor = (level[:-2]+level[2:])*.5
    primary_rel = np.flatnonzero((level[1:-1]-neighbor > 160) &
                                 (level[1:-1]-neighbor > .30*neighbor)) + 1
    # Second path: persistent, predominantly additive single-channel defect
    # (catches bright-continuum defects whose excess is <30% of local background).
    primary_add = []
    for j in range(1, len(wavelengths) - 1):
        tri = x[:, j-1:j+2]
        ok = np.all(np.isfinite(tri) & (tri < 65535.0), axis=1)
        if int(ok.sum()) < 100:
            continue
        frac = (wavelengths[j] - wavelengths[j-1]) / (wavelengths[j+1] - wavelengths[j-1])
        bg = (1.0 - frac) * x[ok, j-1] + frac * x[ok, j+1]
        ex = x[ok, j] - bg
        if float(np.mean(ex > 0.0)) < 0.95:
            continue
        q10, q90 = np.percentile(bg, [10.0, 90.0])
        lo = bg <= q10
        hi = bg >= q90
        med_lo = float(np.median(ex[lo]))
        med_hi = float(np.median(ex[hi]))
        db = float(np.median(bg[hi]) - np.median(bg[lo]))
        if med_lo >= 250.0 and db > 0.0 and abs(med_hi - med_lo) <= 0.01 * db:
            primary_add.append(j)
    primary = np.union1d(primary_rel, np.asarray(primary_add, dtype=int))
    sec = np.flatnonzero(np.isclose(wavelengths, 746.308, atol=.001, rtol=0)).tolist()
    for indices, bit in ((dup,2),(primary,4),(sec,8)):
        flags[:,indices] |= bit
    spill = None
    if np.any(primary == 118):
        # Avoid the defective 118 itself when interpolating column 119.
        target = np.interp(wavelengths[119], wavelengths[[117,120]], [0.,1.])
        residual = x[:,119] - ((1-target)*x[:,117] + target*x[:,120])
        spill = float(np.nanmedian(residual))
    cold1405 = None
    c1405 = np.flatnonzero(np.isclose(wavelengths, 829.211, atol=.002, rtol=0))
    if len(c1405):
        j = int(c1405[0])
        tri = x[:, j-1:j+2]
        ok = np.all(np.isfinite(tri) & (tri < 65535.0), axis=1)
        if ok.any():
            frac = (wavelengths[j] - wavelengths[j-1]) / (wavelengths[j+1] - wavelengths[j-1])
            bg = (1.0 - frac) * x[ok, j-1] + frac * x[ok, j+1]
            ex = x[ok, j] - bg
            q10, q90 = np.percentile(bg, [10.0, 90.0])
            cold1405 = dict(
                col=j, wavelength_nm=float(wavelengths[j]),
                median_excess=float(np.median(ex)),
                median_rel_pct=float(100.0 * np.median(ex / np.maximum(bg, 1.0))),
                pct_negative=float(100.0 * np.mean(ex < 0.0)),
                dark10_median_excess=float(np.median(ex[bg <= q10])),
                bright10_median_excess=float(np.median(ex[bg >= q90])),
            )
    return flags, dict(duplicate_edge=dup, hot_primary=primary.tolist(),
                       hot_primary_relative=primary_rel.tolist(),
                       hot_primary_additive=primary_add,
                       hot_secondary=sec, spill119_median_counts=spill,
                       cold1405_diagnostic=cold1405)


def detect_tier3_frame_advisory(I, wavelengths):
    x = np.asarray(I)
    brightness = np.nanmean(x, axis=1)
    log_b = np.log(np.maximum(brightness, 1))
    center = median_filter(log_b, 9, mode="nearest")
    mad = median_filter(abs(log_b-center), 9, mode="nearest")
    selected = abs(log_b-center) > np.maximum(4.5*1.5*mad, np.log(3.))
    events = [dict(frame_idx=int(i), brightness=float(brightness[i]),
                   neighbor_brightness=brightness[max(0,i-1):i+2].tolist(),
                   n_sat=int(np.count_nonzero(x[i]>=65535))) for i in np.flatnonzero(selected)]
    return selected, events


def detect_routeA_protected_hampel(I, wavelengths, sensor_flags, win_t=7, k_mad=5.0, sync_frac=.6):
    x = np.asarray(I, dtype=float)
    ok = np.isfinite(x) & ((sensor_flags & (1 | HARD_COLUMNS)) == 0)
    # Interpolation only supplies a neighborhood statistic for missing cells.
    work = fill_rows(x, ok, wavelengths)
    med = median_filter(work, size=(win_t,1), mode="nearest")
    delta = work-med
    mad = median_filter(abs(delta), size=(win_t,1), mode="nearest")
    threshold = k_mad*np.maximum(1.5*mad, np.sqrt(400+np.maximum(work,0)))
    high, low = delta > threshold, delta < -threshold
    def isolated(side):
        density = uniform_filter1d(side.astype(float),9,axis=1,mode="nearest")
        return side & (density < sync_frac)
    return ok & (isolated(high) | isolated(low))

