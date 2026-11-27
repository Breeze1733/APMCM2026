"""Read-only C3 audit. Rebuild clocks, splines, interventions and scores from
workbooks. Q2 producer functions are never numerical oracles. The public Q3
receipt-time entry is exercised explicitly as the system under test.
"""
from __future__ import annotations

import ast
from collections import defaultdict
import hashlib
import importlib
import json
from functools import lru_cache
from itertools import combinations, product
import os
from pathlib import Path
import re
import sys
from time import perf_counter
from types import SimpleNamespace
from urllib.parse import unquote

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from PIL import Image
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import BSpline, PchipInterpolator, PPoly
from scipy.ndimage import gaussian_filter1d, median_filter, percentile_filter
from scipy.optimize import isotonic_regression, least_squares, linprog, lsq_linear, minimize, nnls
from scipy.signal import lfilter, savgol_filter
from scipy.special import expit
from scipy.stats import norm, linregress, spearmanr, wilcoxon, ttest_rel
from threadpoolctl import threadpool_limits

SCRIPTS = Path(__file__).resolve().parent
PACKAGE = SCRIPTS.parent
ROOT = PACKAGE.parents[2]
RESULTS = PACKAGE / "results"
OUTPUT = RESULTS / "q2_independent_verification.json"
Q1 = ROOT / "src/Q1/hyxQ1"
IDS = set(range(1, 11))
KEYS = {(i, 0) for i in IDS} | {(5, 1), (7, 1)}
CHANNELS = {"o2": ("q_O2", "V_O2"), "co2": ("q_CO2", "Q_CO2"), "co": ("q_CO", "Q_CO")}
METRICS = ("rmse", "mae", "shape_rmse", "excitation_rmse")
WASH = {"primary": (380, 95), "short_wash": (300, 75), "long_wash": (460, 115),
        "legacy_t115": (0, 0)}
MODELS = {"D1_plug", "D0_const", "D2_lin", "C2_exp", "Quantile-PWL",
          "stage_progress_only", "shared_delay_group_gain", "D3_fallback_group"}


def require(test, message):
    if not np.all(test):
        raise ValueError(message)


def close(actual, expected, name, atol=1e-8, rtol=2e-10):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol,
                               equal_nan=False, err_msg=name)


def same(actual, expected, name):
    np.testing.assert_array_equal(actual, expected, err_msg=name)


def indexed(records, *fields):
    result = {}
    for row in records:
        key = tuple(row[f] for f in fields)
        key = key[0] if len(fields) == 1 else key
        require(key not in result, f"duplicate {fields} = {key}")
        result[key] = row
    return result


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def table(name):
    return pd.read_csv(RESULTS / f"q2_{name}.csv")


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def check_fields(record, expected, label):
    for key, value in expected.items():
        field = f"{label}.{key}"
        actual = record[key]
        if isinstance(value, dict):
            check_fields(actual, value, field)
        elif value is None:
            require(pd.isna(actual), field)
        elif isinstance(value, (str, bool, np.bool_)):
            require(actual == value, field)
        else:
            close(actual, value, field)


def distribution(x):
    return dict(n=len(x), mean=np.mean(x), p99=np.quantile(x, .99), max=np.max(x))


def events(t, q):
    progress = (t - t[0]) / np.ptp(t)
    delta = np.interp(t + 6, t, q) - np.interp(t - 6, t, q)
    out = {}
    for name, lo, hi, sign, threshold in [
        ("up1", .04, .16, 1, .4), ("dn1", .13, .27, -1, .15),
        ("up2", .23, .48, 1, .15), ("dn2", .74, .96, -1, .15),
    ]:
        ids = np.flatnonzero((progress >= lo) & (progress < hi))
        i = ids[np.argmax(sign * delta[ids])]
        if sign * delta[i] >= threshold:
            out[name] = t[i]
    return out


def ticks(volume, quantile=.25, window=12, direction="both", diagnostic=None):
    updates = np.r_[0, np.flatnonzero(np.diff(volume) > 0) + 1]
    dv = np.diff(volume[updates])
    ref = percentile_filter(dv, 100 * quantile, size=2 * window + 1, mode="nearest")
    for _ in range(4):
        single = (dv > .67 * ref) & (dv < 1.48 * ref)
        good = np.flatnonzero(single)
        rank = good.searchsorted(np.arange(len(dv)))
        offsets = np.arange((-window) // 2, (window + 1) // 2)
        ref = np.median(dv[good[np.clip(rank[:, None] + offsets, 0, len(good) - 1)]], axis=1)
    left = dv[good[np.maximum(rank - 1, 0)]]
    right = dv[good[np.minimum(rank, len(good) - 1)]]
    dt = np.where(single, 1., dv / {"both": ref, "left": left, "right": right}[direction])
    status = "local_envelope"
    if len(dv) <= 25 and dt.min() < .67:
        patterns = {}
        for candidate in sorted(set(dv)):
            cluster = dv[abs(dv/candidate - 1) < .18]
            if len(cluster) < 2:
                continue
            scale = np.median(cluster)
            ratio = dv / scale
            counts = np.rint(ratio)
            if min(counts) >= 1 and sum(counts == 1) >= 2 and max(abs(counts-ratio)) <= .2:
                patterns[tuple(counts)] = scale
        status = "ambiguous" if len(patterns) > 1 else "unresolved"
        if len(patterns) == 1:
            counts, scale = patterns.popitem()
            single = np.array(counts) == 1
            dt = np.where(single, 1., dv/scale)
            left = right = scale
            status = "observed_integer_ticks"
    if diagnostic is not None:
        diagnostic.update(scale_status=status, scale_ambiguous=status == "ambiguous",
                          surviving_intervals=len(dv))
    ratios = np.stack([dt, dv / left, dv / right])
    lo = np.where(single, 1, np.maximum(1, np.floor(ratios.min(axis=0))))
    hi = np.where(single, 1, np.maximum(lo, np.ceil(ratios.max(axis=0))))
    return updates, dt, lo, hi, single


def axis(rows, updates, dt):
    return np.interp(rows, updates, np.r_[0., dt.cumsum()]) + .5 * np.maximum(rows - updates[-1], 0)


def observed(s, t):
    mask = (t >= 0) & (t <= s.t[-1])
    for a, b in s.gaps:
        mask &= (t <= a) | (t >= b)
    return mask


def inputs(summary, hand):
    sys.path.insert(0, str(Q1 / "scripts"))
    from data_io import load_all_heats
    q1path = Q1 / "results/q1_q3_handoff.json"
    q1 = read_json(q1path)
    hashes = {}
    for path in (ROOT / "Data").glob("Attachment *.xlsb"):
        i = re.fullmatch(r"Attachment (\d+)\. Heat No\. \w+\.xlsb", path.name)[1]
        require(i not in hashes, f"duplicate workbook {i}")
        hashes[i] = digest(path)
    provenance = hand["provenance"]
    q1hash = {str(i): r["source_sha256"] for i, r in indexed(q1["targets"], "att_idx").items()}
    require(set(map(int, hashes)) == IDS and hashes == q1hash == summary["source_sha256"]
            == provenance["source_sha256"], "workbook hashes or inventory")
    require(provenance["q1_sha256"] == digest(q1path), "Q1 handoff hash")
    sources = provenance["module_sha256"]
    producer_names = {p.name for p in SCRIPTS.glob("*.py")} - {Path(__file__).name}
    require(producer_names == sources.keys(), "module inventory")
    for name, sha in sources.items():
        require(digest(SCRIPTS / name) == sha, f"source digest {name}")
    heats = {h.att_idx: h for h in load_all_heats(use_cache=False)}
    segments = {}
    assets = indexed(hand["offline_training_assets"]["segments"], "att", "segment_id")
    require(set(assets) == KEYS and set(heats) == IDS, "heat/segment inventory")
    for (i, seg), entry in assets.items():
        h = heats[i]
        cut = {5: 752, 7: 1435}.get(i, len(h.sequence))
        same(h.segment_id, (np.arange(len(h.sequence)) >= cut).astype(int), "Q1 break rows")
        rows = np.flatnonzero(h.segment_id == seg)
        v = h.cum_o2[rows]
        u, dt, lo, hi, single = ticks(v)
        t = axis(np.arange(len(v)), u, dt)
        gap = np.isin(rows, [192, 193]) & (i == 6)
        break_dv = v[0] - h.cum_o2[rows[0] - 1] if seg else 0.
        close(break_dv, {(5, 1): 54.91, (7, 1): 30.22}.get((i, seg), 0.), "raw break")
        path = (ROOT / entry["path"].replace("\\", "/")).resolve()
        require(path.parent == ROOT / ".cache/q2-hyx/handoff" and digest(path) == entry["sha256"],
                f"offline asset {i}/{seg}")
        with np.load(path, allow_pickle=False) as archive:
            z = dict(archive)
        require(set(z) == set(entry["fields"]) and entry["rows"] == len(rows), "offline schema")
        for k, val in dict(row_id=rows, segment_id=h.segment_id[rows], cum_o2=v, co_raw=h.co[rows],
                           co2_raw=h.co2[rows], t_nominal=h.t_nominal[rows], t_phys=t,
                           t_o2_clock=h.t_o2_clock[rows], gap_after=gap).items():
            same(z[k], val, f"{i}/{seg} offline {k}")
        for k, val in dict(update_dt=dt, dt_lo=lo, dt_hi=hi, large_jump=np.diff(v[u]) > 15,
                           multi_quantum=~single).items():
            same(z[k][u[1:]], val, k)
            holds = np.ones(len(t), bool)
            holds[u[1:]] = False
            require(np.all(~z[k][holds]) if z[k].dtype == bool else np.isnan(z[k][holds]).all(), k)
        close(entry["break_increment_m3"], break_dv, "handoff break")
        segments[i, seg] = SimpleNamespace(i=i, seg=seg, h=h, rows=rows, t=t, v=v, u=u, dt=dt,
            gaps=list(zip(t[:-1][gap[:-1]], t[1:][gap[:-1]])), z=z, break_dv=break_dv, fits={})
    return heats, segments, q1, hashes


def plateaus(t, y):
    starts = np.r_[0, np.flatnonzero(np.diff(y)) + 1]
    ends = np.r_[starts[1:] - 1, len(y) - 1]
    return (t[starts] + t[ends]) / 2, y[starts], t[starts], t[ends]


def excursions(y):
    """Independent flank-by-flank evaluation on merged observation runs."""
    bad = np.zeros(len(y), bool)
    for width in (1, 2, 3):
        blocks = np.lib.stride_tricks.sliding_window_view(y, width + 6)
        l, mid, r = blocks[:, :3], blocks[:, 3:-3], blocks[:, -3:]
        ml, mr = np.median(l, axis=1), np.median(r, axis=1)
        mad = np.maximum(np.median(abs(l - ml[:, None]), axis=1),
                         np.median(abs(r - mr[:, None]), axis=1))
        lim = np.maximum(1, 4 * mad)
        high = mid.min(axis=1) > np.maximum(np.maximum(ml, mr) + lim,
                                              np.maximum(l[:, -1], r[:, 0]) + lim / 2)
        low = mid.max(axis=1) < np.minimum(np.minimum(ml, mr) - lim,
                                            np.minimum(l[:, -1], r[:, 0]) - lim / 2)
        zero = (mid.max(axis=1) == 0) & (np.minimum(l.min(axis=1), r.min(axis=1)) > 1)
        bad[3 + np.flatnonzero(high | low | zero)[:, None] + np.arange(width)] = True
    return bad


def basis(end, count, extra=()):
    knots = np.r_[np.zeros(4), np.unique(np.r_[np.linspace(0, end, count - 2)[1:-1],
                                               [k for k in extra if 0 < k < end]]), [end] * 4]
    return BSpline(knots, np.eye(len(knots) - 4), 3, extrapolate=False)


def fit_gas(t, sample, refined=True, held=None, lam=.3):
    x, y, a, b = sample if held is None else (col[~held] for col in sample)
    good = ~excursions(y)
    xx, yy = list(x[good]), list(y[good])
    extra, relax = [], []
    if refined:
        for j in range(3, len(y) - 2):
            jump = y[j] - y[j - 1]
            if abs(jump) < 1.5 or not good[j-3:j+3].all() or a[j] - b[j-1] > 1.5:
                continue
            left, right = y[j-3:j], y[j:j+3]
            if (np.sign(jump) * (np.median(right) - np.median(left)) < .8 * abs(jump)
                    or max(np.ptp(left), np.ptp(right)) > .65 * abs(jump)):
                continue
            l, r = b[j-1], a[j]
            extra.extend([l, (l + r) / 2, r])
            relax.append((l - 6, r + 6))
            xx.extend([l, r])
            yy.extend(y[j-1:j+1])
    xx.extend(t[[0, -1]])
    yy.extend(y[good][[0, -1]])
    onset = np.flatnonzero(good & (y > .1))
    floor = len(onset) and onset[0] > 0
    if floor:
        j = onset[0]
        extra.extend([b[j-1], a[j]])
    B = basis(t[-1], np.clip(len(x) // 2 + 4, 4, 240), extra)
    D = np.diff(np.eye(len(B.c)), n=2, axis=0)
    centers = np.mean([B.t[k:k+len(D)] for k in (2, 3, 4)], axis=0)
    penalty = np.full(len(D), np.sqrt(lam))
    for l, r in relax:
        penalty[(l <= centers) & (centers <= r)] *= .015
    A = np.vstack([B(xx), D * penalty[:, None]])
    target = np.r_[yy, np.zeros(len(D))]
    if t[-1] < 120 and held is None:
        levels = np.interp(x, x[good], y[good])[a.searchsorted(t, side="right") - 1]
        scale = 30 * np.sqrt(len(xx)) / t[-1]
        A = np.vstack([A, B.integrate(0, t[-1]) * scale])
        target = np.r_[target, np.trapezoid(levels, t) * scale]
    coef = nnls(A, target)[0]
    if floor:
        upper = np.where(B.t[:-4] < b[j-1], np.clip(y[:j].max(), .001, .099), np.inf)
        if (coef > upper).any():
            fit = lsq_linear(A, target, bounds=(0., upper), method="bvls")
            require(fit.success, "bounded gas fit")
            coef = np.clip(fit.x, 0, upper)
    return BSpline(B.t, coef, 3, extrapolate=False)


def fit_o2(t, u, dv, keep, refine=False):
    a, b = t[u[:-1]][keep], t[u[1:]][keep]
    anchors = events((a+b)/2,dv[keep]/(b-a)).values() if refine else []
    B = basis(t[-1], np.clip(len(b) // 3 + 3, 4, 140), [v+k for v in anchors for k in (-3,0,3)])
    P = B.antiderivative()
    weights = 1 / np.sqrt(b - a)
    D = np.diff(np.eye(len(B.c)), n=2, axis=0)
    centers = np.mean([B.t[k:k+len(D)] for k in (2,3,4)],axis=0)
    penalty = np.full(len(D),np.sqrt(.2))
    for v in anchors:
        penalty[abs(centers-v)<=6] *= .015
    A = np.vstack([(P(b) - P(a)) * weights[:, None], penalty[:,None] * D])
    c = nnls(A, np.r_[dv[keep] * weights, np.zeros(len(D))])[0]
    return BSpline(B.t, c, 3, extrapolate=False)


def baseline_gas(t, y, grid):
    x, levels, _, _ = plateaus(t, y)
    med = median_filter(levels, 7, mode="nearest")
    mad = median_filter(abs(levels - med), 7, mode="nearest")
    clean = np.where(abs(levels - med) > np.maximum(1, 4.45 * mad), med, levels)
    return PchipInterpolator(x, clean)(np.clip(grid, x[0], x[-1]))


def baseline_grid(end):
    return np.linspace(0, end, max(5, int(np.ceil(end * 2)) + 1))


def holdouts(s, row, center=.5, diagnostic=None):
    t, u = s.t, s.u
    dv, dt = np.diff(s.v[u]), np.diff(t[u])
    a = t[u[:-1]]
    hold = ((a // 60) % 2 == 1) & (a % 60 < 12)
    if s.seg:
        hold = abs(a + dt / 2 - t[-1] * center) <= 6
    _, dt_train, *_ = ticks(np.r_[0, np.cumsum(dv[~hold])], diagnostic=diagnostic)
    mid = (u[1:] + u[:-1]) / 2
    elapsed = dt.copy()
    elapsed[~hold] = dt_train
    elapsed[hold] = np.diff(u)[hold] * np.interp(mid[hold], mid[~hold], dt_train / np.diff(u)[~hold])
    blind = axis(np.arange(len(t)), u, elapsed)
    pred = fit_o2(blind, u, dv, ~hold).antiderivative()
    left, right = blind[u[:-1]][hold], blind[u[1:]][hold]
    truth = dv[hold] / dt[hold]
    s.validation = {}
    if not s.seg:
        refined = fit_o2(blind,u,dv,~hold,refine=True).antiderivative()
        s.validation["oxygen_holdout"] = [rms((fn(right)-fn(left))/(right-left)-truth) for fn in (pred,refined)]
    mids = (blind[u[:-1]] + blind[u[1:]]) / 2
    bridged = dv.copy()
    bridged[hold] = elapsed[hold] * np.interp(mids[hold], mids[~hold], dv[~hold] / elapsed[~hold])
    knots = np.r_[True, ~hold] | np.r_[~hold, True]
    tt = blind[u[knots]]
    grid = baseline_grid(tt[-1])
    vol = PchipInterpolator(tt, (s.v[0] + np.r_[0, bridged.cumsum()])[knots])(grid)
    sg = savgol_filter(vol, min(13, len(grid) - (len(grid) % 2 == 0)), 2, deriv=1, delta=grid[1])
    integ = cumulative_trapezoid(np.maximum(0, sg), grid, initial=0)
    values = dict(o2_holdout_n=hold.sum(), o2_holdout_rmse_R1=rms((pred(right)-pred(left))/(right-left)-truth),
                  o2_holdout_rmse_R2=rms((np.interp(right, grid, integ)-np.interp(left, grid, integ))/(right-left)-truth))
    if diagnostic is not None:
        diagnostic.update(values, reconstructed_duration_s=blind[-1])
        return
    for gas in ("co2", "co"):
        sample = plateaus(t, s.z[gas + "_raw"])
        x, y, a, b = sample
        hidden = np.arange(len(x)) % 7 == 4
        f = fit_gas(t, sample, held=hidden)
        if not s.seg:
            uniform = fit_gas(t,sample,refined=False,held=hidden)
            s.validation[gas] = dict(holdout=[rms(fn(x[hidden])-y[hidden]) for fn in (uniform,f)])
        tt, take = np.unique(np.column_stack([a[~hidden], b[~hidden]]).ravel(), return_index=True)
        grid = np.linspace(tt[0], tt[-1], len(baseline_grid(tt[-1])))
        r2 = baseline_gas(tt, np.repeat(y[~hidden], 2)[take], grid)
        values.update({gas + "_holdout_n": hidden.sum(), gas + "_holdout_rmse_R1": rms(f(x[hidden])-y[hidden]),
                       gas + "_holdout_rmse_R2": rms(np.interp(x[hidden], grid, r2)-y[hidden])})
    check_fields(row, values, "paired holdouts")


def curves(s, frame, row):
    t, u, z = s.t, s.u, s.z
    grid = frame.t_phys.to_numpy()
    same(grid, np.arange(int(np.floor(t[-1] * 2)) + 1) / 2, "complete lattice")
    require(frame.observed_mask.dtype == bool and frame.pcr_valid.dtype == bool, "boolean flags")
    same(frame.observed_mask, observed(s, grid), "open gap interiors")
    check_fields(row, dict(n_raw=len(t), duration_s=t[-1], break_increment_m3=s.break_dv,
                           oxygen_refined=False, gas_refined=True), "segment")
    require((frame.heat_no == row.heat_no).all() and row.heat_no == s.h.heat_no
            and (frame.group == row.group).all() and row.group == s.h.heat_no[:2], "heat identity")
    totals, raw_errors = {}, {}
    base_grid = baseline_grid(t[-1])
    for gas, (flow, primitive) in CHANNELS.items():
        rate, volume = frame[flow].to_numpy(), frame[primitive].to_numpy()
        require(np.isfinite(rate).all() and np.isfinite(volume).all() and (rate >= 0).all()
                and (np.diff(volume) >= -1e-9).all(), flow + " physics")
        if gas == "o2":
            dv = np.diff(s.v[u])
            f = fit_o2(t, u, dv, np.ones(len(dv), bool))
            raw_total = np.sum(dv)
            offset = s.v[0]
            raw = s.v
        else:
            raw = z[gas + "_raw"]
            f = fit_gas(t, plateaus(t, raw))
            raw_total = np.trapezoid(raw, t)
            offset = 0.
        s.fits[gas] = f
        P = f.antiderivative()
        close(volume[0], offset, primitive + " origin")
        close(rate, f(grid), flow + " from workbook")
        close(volume, offset + P(grid) - P(0), primitive + " from workbook")
        close(z["q_o2" if gas == "o2" else gas + "_reconstructed"], f(t), "offline rate")
        close(z["V_reconstructed" if gas == "o2" else "Q_" + gas], offset + P(t) - P(0), "offline volume")
        area = cumulative_trapezoid(rate, grid, initial=0)
        full = P(t[-1]) - P(0)
        totals[gas] = float(np.max(abs(area - (volume - offset))) / (volume[-1] - offset))
        raw_errors[gas] = float(abs(full - raw_total) / raw_total)
        require(max(totals[gas], raw_errors[gas]) <= .001, flow + " quadrature/raw closure")
        dense = np.linspace(0, t[-1], 2 * len(t))
        err = abs(np.trapezoid(f(dense), dense) - full)
        values = {"quadrature_abs_m3": err, "quadrature_relative": err / full}
        if gas == "o2":
            resid = offset + P(t) - P(0) - raw
            isotonic = isotonic_regression(raw).x
            knots = np.r_[0, np.flatnonzero(np.diff(isotonic)>0)+1]
            baseline = PchipInterpolator(t[knots], isotonic[knots])(np.minimum(base_grid, t[knots[-1]]))
            rate2 = np.maximum(0, savgol_filter(baseline, 13, 2, deriv=1, delta=base_grid[1]))
            values.update(reintegration_rmse_m3=rms(resid), reintegration_max_abs_m3=max(abs(resid)),
                          reintegration_end_bias_m3=resid[-1], update_interval_rmse_m3=rms(np.diff(resid[u])),
                          reintegration_R2_rmse_m3=rms(np.interp(t, base_grid, baseline)-raw),
                          R2_flow_to_volume_relative=abs(np.trapezoid(rate2, base_grid)/np.ptp(baseline)-1))
        else:
            base = np.trapezoid(baseline_gas(t, raw, base_grid), base_grid)
            count = np.sum(np.logical_and.accumulate(raw <= .01))
            values.update(discrete_integral_m3=raw_total, R1_integral_m3=full, R2_integral_m3=base,
                          R1_discrete_integral_relative_diff=raw_errors[gas],
                          R2_discrete_integral_relative_diff=abs(base / raw_total - 1),
                          initial_floor_rows=count, initial_floor_raw_max=raw[:count].max() if count else None,
                          initial_floor_fit_max=f(t[:count]).max() if count else None,
                          initial_floor_fit_le_0p1_fraction=np.mean(f(t[:count]) <= .1) if count else None)
        check_fields(row, {gas + "_" + k: v for k, v in values.items()}, gas)
    carbon = frame.q_CO2 + frame.q_CO
    close(frame.q_C_gas, carbon, "carbon", 1e-9, 0)
    close(frame.q_O_gas, frame.q_CO2 + .5 * frame.q_CO, "oxygen equivalent", 1e-9, 0)
    good = carbon > .5
    same(frame.pcr_valid, good, "PCR support")
    same(frame.PCR.isna(), ~good, "PCR missing")
    close(frame.PCR[good], frame.q_CO2[good]/carbon[good], "PCR")
    nom = z["t_nominal"]
    left = nom.searchsorted(nom-6,side="right")-1
    last = np.maximum.accumulate(np.where(np.r_[True,np.diff(s.v)!=0],np.arange(len(t)),0))
    ready = (left>=0) & (nom-nom[last]<=3)
    proxy = np.full(len(t),np.nan)
    proxy[ready] = np.maximum(0,(s.v[ready]-s.v[left[ready]])/(nom[ready]-nom[left[ready]]))
    err = proxy - s.fits["o2"](t)
    used = ready & observed(s,t)
    proxy_values = dict(proxy_6s_N=used.sum(), proxy_6s_coverage=used.mean(), proxy_6s_rmse=rms(err[used]),
                        proxy_6s_bias=err[used].mean())
    if not s.seg:
        anchors = list(events(t,s.fits["o2"](t)).values())
        proxy_values["proxy_6s_transition_bias"] = err[ready & (abs(t[:,None]-anchors)<8).any(axis=1)].mean()
    check_fields(row,proxy_values,"backward proxy")
    holdouts(s, row)
    if not s.seg:
        s.validation["proxy"] = dict(coverage=ready.mean(),transition_bias=proxy_values["proxy_6s_transition_bias"])
    return dict(rows=len(grid), masked=int((~frame.observed_mask).sum()),
                max_prefix_quadrature_relative=totals, full_raw_relative=raw_errors)


def step_scores(f, t, raw):
    left, right = t[1401:1403]
    lo, hi = raw[1401:1403]
    dense = np.linspace(left - 8, right + 8, 1601)
    rel = (f(dense) - lo) / (hi - lo)
    crossings = []
    for level in (.1, .5, .9):
        ids = np.flatnonzero((rel[1:] >= level) & (rel[:-1] < level))
        crossings.append(dense[1 + ids[np.argmin(abs(dense[ids] - (left + right) / 2))]])
    return dict(delta=f(right)-f(left), precursor=f(left)-lo, midpoint_s=crossings[1],
                rise_10_90_s=crossings[2]-crossings[0])


def interventions(segments, metrics, summary):
    reconstruction = summary["reconstruction"]
    all_cases = defaultdict(list)
    peak_floor = 0.
    for i in sorted(IDS):
        s, row = segments[i, 0], metrics.loc[i, 0]
        t = s.t
        diag = reconstruction["holdout_diagnostics"][str(i)]
        check_fields(diag,s.validation,"C1 holdout diagnostics")
        training = [segments[j,0].validation for j in sorted(IDS-{i})]
        train_o2 = np.mean([h["oxygen_holdout"] for h in training],axis=0)
        train_gas = np.mean([h[g]["holdout"] for h in training for g in ("co2","co")],axis=0)
        fixture_t = np.arange(160)*.5
        fixture_y = np.where(fixture_t<40,5.,8.)+.01*np.floor(fixture_t/2)
        deltas = [np.diff(fit_gas(fixture_t,plateaus(fixture_t,fixture_y),ref)(fixture_t[79:81]))[0]
                  for ref in (False,True)]
        check_fields(diag["training_rmse"],dict(oxygen=train_o2,gas=train_gas,clean_step_delta=deltas),"outer training")
        require([train_o2[1]<=train_o2[0],train_gas[1]<=train_gas[0] and deltas[1]>deltas[0]]==diag["refinement"],
                "out-of-fold refinement selection")
        require(diag["refinement"] == reconstruction["refinement"][str(i)] == [False, True], "selected fits")
        raw = s.z["co_raw"]
        start = np.flatnonzero(raw > .1)[0]
        before = s.fits["co"](t[:start])
        peak = np.max(before[raw[:start] <= .01], initial=0.)
        crossing = np.count_nonzero(np.diff(np.r_[False, before > .1].astype(int)) > 0)
        check_fields(row, dict(co_early_crossings=crossing, co_pre_onset_near_floor_max=peak,
                               co_pre_onset_peak=before.max(), co_onset_s=t[start],
                               co_pre_onset_dense_peak_through_last_pre_row=s.fits["co"](
                                   np.linspace(0, t[start-1], max(2, int(t[start]*20)))).max()), "CO onset")
        check_fields(diag["co"], dict(early_crossings=crossing, near_floor_max=peak,
                                      onset_s=t[start], pre_onset_peak=before.max()), "C1 CO")
        require(crossing == 0 and peak <= .1, "premature CO")
        peak_floor = max(peak_floor, peak)
        grid = baseline_grid(t[-1])
        for gas in ("co2", "co"):
            raw = s.z[gas + "_raw"]
            sample = plateaus(t, raw)
            x, y, starts, ends = sample
            if i == 8:
                require(row[gas + "_initial_floor_rows"] > 0 and row[gas + "_initial_floor_fit_le_0p1_fraction"] == 1,
                        "Att 8 floor retention")
            floor_n = int(row[gas+"_initial_floor_rows"])
            check_fields(diag[gas],dict(initial_floor_rows=floor_n,
                initial_floor_peak=s.fits[gas](t[:floor_n]).max(initial=0.),
                relative_raw_integral_difference=row[gas+"_R1_discrete_integral_relative_diff"],
                relative_quadrature_difference=row[gas+"_quadrature_relative"]), "C1 gas evidence")
            if i == 1 and gas == "co2":
                raw_delta = raw[1402] - raw[1401]
                close(raw_delta, 2.94, "raw step")
                close(row.co2_step_1401_1402_raw_delta, raw_delta, "raw step metric")
                step = {}
                for label in ("uniform", "refined"):
                    step[label] = step_scores(fit_gas(t, sample, label == "refined"), t, raw)
                    check_fields(diag[gas]["step_1402"][label], step[label], label)
                    check_fields(row, {"co2_step_1401_1402_" + label + "_" + k: v
                                       for k, v in step[label].items()}, label)
                refined = step["refined"]
                require(refined["delta"] > max(.95 * raw_delta, step["uniform"]["delta"])
                        and abs(refined["precursor"]) < .05 and refined["rise_10_90_s"] < 1, "step fidelity")
            eligible = np.flatnonzero((y > 3) & (np.arange(len(y)) > 5) & (np.arange(len(y)) < len(y)-7))
            sites = eligible[np.linspace(0, len(eligible)-1, 5).astype(int)]
            cases = indexed(diag[gas]["bursts"], "kind", "length")
            require(set(cases) == set(product(("spike", "dropout"), (1, 2, 3))), "burst design")
            base = baseline_gas(t, raw, grid)
            for (kind, width), case in cases.items():
                ids = (sites[:, None] + np.arange(width)).ravel()
                injected = y.copy()
                injected[ids] = y[ids] + 12 if kind == "spike" else 0.
                damaged = injected[starts.searchsorted(t, side="right") - 1]
                merged = plateaus(t, damaged)
                hits = excursions(merged[1])[merged[2].searchsorted(x[ids], side="right") - 1]
                r1 = rms(fit_gas(t, merged)(x[ids]) - s.fits[gas](x[ids]))
                r2 = rms(np.interp(x[ids], grid, baseline_gas(t, damaged, grid) - base))
                require(hits.all(), "missed injected burst")
                check_fields(case, dict(sites=sites, count=len(ids), detected=hits.sum(), replay_rmse=r1), "C1 burst")
                key = f"{gas}_{kind}_{width}"
                value = dict(n=len(ids), detected=len(ids), detection_rate=hits.mean(),
                             replay_rmse_R1=r1, replay_rmse_R2=r2)
                check_fields(row, {"burst_" + key + "_" + k: v for k, v in value.items()}, "burst CSV")
                if i == 10:
                    check_fields(reconstruction["att10_bursts"][key], value, "Att 10")
                all_cases[key].append(value)
    ratios = []
    for key, cases in all_cases.items():
        r1, r2 = (rms([v["replay_rmse_" + method] for v in cases]) for method in ("R1", "R2"))
        n = sum(v["n"] for v in cases)
        check_fields(reconstruction["all_heat_bursts"][key], dict(n=n, detected=n, detection_rate=1.,
                     replay_rmse_R1=r1, replay_rmse_R2=r2), key)
        require(r1 < .1 and r1 < .2 * r2, "pooled R1 burst RMSE bound")
        ratios.append(r1/r2)
    return dict(step=step, burst_cases=sum(map(len, all_cases.values())),
                injected_updates=sum(v["n"] for rows in all_cases.values() for v in rows),
                max_pooled_R1_R2_ratio=max(ratios), max_near_floor=peak_floor,
                early_crossings=0, att8_floor_retention=1.)


def tail_blocks(segments, diagnostic):
    rows = indexed(diagnostic["tail_blocks"],"att","segment_id","center_fraction")
    require(set(rows)==set(product((5,7),(1,),(.35,.5,.65))),"short block coverage")
    for (i,seg,center),row in rows.items():
        expected = {}
        holdouts(segments[i,seg],None,center,expected)
        check_fields(row,expected,"tail calibration")
        require(expected["scale_status"]==("observed_integer_ticks" if i==5 else "local_envelope"),
                "tail scale selection")
    return diagnostic["tail_blocks"]


def gas_penalties(segments, report):
    rows = indexed(report["by_heat"],"att","channel","lam_gas")
    pooled = indexed(report["equal_heat_clean_and_pooled_burst"],"channel","lam_gas")
    require(set(rows)==set(product(IDS,("co2","co"),(.15,.3))) and
            set(pooled)==set(product(("co2","co"),(.15,.3))),"penalty coverage")
    groups = defaultdict(list)
    for (i,g,lam),row in rows.items():
        s = segments[i,0]
        sample = plateaus(s.t,s.z[g+"_raw"])
        x,y,starts,_ = sample
        hold = np.arange(len(x))%7==4
        clean = fit_gas(s.t,sample,lam=lam)
        estimates = dict(clean_holdout_rmse=rms(fit_gas(s.t,sample,held=hold,lam=lam)(x[hold])-y[hold]))
        eligible = np.flatnonzero((y>3)&(np.arange(len(y))>5)&(np.arange(len(y))<len(y)-7))
        sites = (eligible[np.linspace(0,len(eligible)-1,5).astype(int),None]+np.arange(3)).ravel()
        for kind in ("spike","dropout"):
            injured = y.copy()
            injured[sites] = y[sites]+12 if kind=="spike" else 0.
            runs = plateaus(s.t,injured[starts.searchsorted(s.t,side="right")-1])
            estimates[kind+"_3_rmse"] = rms(fit_gas(s.t,runs,lam=lam)(x[sites])-clean(x[sites]))
        if (i,g)==(1,"co2"):
            estimates["step_delta"] = np.diff(clean(s.t[1401:1403])).item()
        check_fields(row,estimates,f"penalty {i}/{g}/{lam}")
        groups[g,lam].append(estimates)
    for key,values in groups.items():
        check_fields(pooled[key],{k:fn([r[k] for r in values]) for k,fn in
                    [("clean_holdout_rmse",np.mean),("dropout_3_rmse",rms),("spike_3_rmse",rms)]},"pooled penalty")
    return dict(by_heat=len(rows),pooled=list(pooled.values()))


def deletion(segments, summary):
    report = summary["clock_deletion"]
    runs = indexed(report["by_run"], "att", "phase", "quantile", "window", "direction")
    schedule = np.maximum(1, np.rint(segments[5, 0].dt)).astype(int)
    configs = [(.25, 12, "both"), (.15, 12, "both"), (.35, 12, "both"), (.25, 8, "both"),
               (.25, 18, "both"), (.25, 12, "left"), (.25, 12, "right")]
    accuracy, deviations = [], []
    shifts = defaultdict(list)
    for i, phase, config in product(sorted(IDS - {5}), [0, len(schedule)//2], configs):
        s = segments[i, 0]
        vol, time = s.v[s.u], s.t[s.u]
        ref_events = events(time[1:], np.diff(vol)/np.diff(time))
        keep = np.unique(np.minimum(len(vol)-1, np.r_[0, np.resize(np.roll(schedule, phase), len(vol)).cumsum()]))
        ref = time[keep]
        truth = np.r_[0, np.maximum(1, np.rint(np.diff(time))).cumsum()][keep]
        _, dt, *_ = ticks(vol[keep], *config)
        axis_new = np.r_[0, dt.cumsum()]
        fitted = events((axis_new[1:] + axis_new[:-1])/2, np.diff(vol[keep])/dt)
        acc = np.mean(np.rint(dt) == np.diff(truth))
        mae = np.mean(abs(dt - np.diff(ref)))
        accuracy.append(acc)
        deviations.append(mae)
        require(acc >= .98, "blind deletion accuracy")
        errors = {k: fitted[k]-v if k in fitted else None for k, v in ref_events.items()}
        for k, error in errors.items():
            if error is not None:
                shifts[k].append(abs(error))
        check_fields(runs[i, phase, *config], dict(n=len(dt), tick_accuracy=acc, tick_mae=mae,
            event_error_s=errors, clock_error_at_reference_event_s={
                k: np.interp(v, ref, axis_new)-v for k, v in ref_events.items()}), "deletion")
    require(len(runs) == report["runs"] == len(accuracy) == 126, "deletion inventory")
    check_fields(report, dict(tick_accuracy=distribution(accuracy), tick_mae_s=distribution(deviations),
                              event_abs_error_s={k: distribution(v) for k, v in shifts.items()}), "clock summary")
    return dict(configurations=len(runs), minimum_tick_accuracy=min(accuracy))


def innovations(values):
    x = gaussian_filter1d(values, 2.)
    x -= gaussian_filter1d(x, 18.)
    rho = np.clip((x[1:] @ x[:-1]) / max(1e-12, x[:-1] @ x[:-1]), -.98, .98)
    return np.r_[0., x[1:] - rho*x[:-1]]


def correlations(x, columns):
    centered = columns - columns.mean(axis=0)
    return ((x-x.mean()) / max(x.std(), 1e-10)) @ centered / (len(x)*np.maximum(columns.std(axis=0), 1e-12))


def dtw_lag(x, y, rows):
    def standard(a):
        return (a-a.mean())/max(a.std(),1e-10)
    x = standard(x[rows])
    coarse = min(range(5,66,4),key=lambda lag:rms(x-standard(y[rows+lag])))
    y = standard(y[rows+coarse])
    n = len(rows)
    cost = np.full((n+1,n+1),np.inf)
    cost[0,0] = 0.
    parent = {}
    for i in range(1,n+1):
        for j in range(max(1,i-8),min(n,i+8)+1):
            paths = [(cost[i-1,j-1],(i-1,j-1)),(cost[i-1,j]+.1,(i-1,j)),(cost[i,j-1]+.1,(i,j-1))]
            value,parent[i,j] = min(paths,key=lambda entry:entry[0])
            cost[i,j] = value+(x[i-1]-y[j-1])**2
    residual = []
    i = j = n
    while i and j:
        if abs(x[i-1])>.5:
            residual.append(j-i)
        i,j = parent[i,j]
    return coarse+(np.median(residual) if residual else 0.)


def clock_windows(segments, summary):
    bundle = summary["dual_clock_window_ncc"]
    anchored = indexed(bundle["anchored_windows"], "att", "clock", "window", "event")
    sliding = indexed(read_json(ROOT / ".cache/q2-hyx/c2_clock_sliding.json"), "att", "clock", "window")
    pairs = defaultdict(dict)
    checked = total = 0
    for i in IDS:
        s = segments[i, 0]
        times = {"t_nominal": s.z["t_nominal"]-s.z["t_nominal"][0], "t_phys": s.t}
        base = np.arange(int(s.t[-1])+1.)
        anchors = events(base, s.fits["o2"](base))
        if i == 5:
            jumps = np.diff(s.v[s.u]) > 15
            for side in ("lo", "hi"):
                dt = np.where(jumps, s.z["dt_" + side][s.u[1:]], s.dt)
                times["gap_" + side] = axis(np.arange(len(s.t)), s.u, dt)
        for clock, t in times.items():
            tt = np.arange(int(t[-1])+1.)
            if clock == "t_phys":
                fits = s.fits
            else:
                fits = {g: fit_gas(t, plateaus(t, s.z[g+"_raw"])) for g in ("co2", "co")}
                fits["o2"] = fit_o2(t, s.u, np.diff(s.v[s.u]), np.ones(len(s.dt), bool))
            q = fits["o2"](tt)
            oxygen_gas = fits["co2"](tt) + .5 * fits["co"](tt)
            x, y = innovations(q), innovations(oxygen_gas)
            valid = np.ones(len(tt), bool)
            if i == 6:
                for j in (192, 193):
                    valid &= ~((tt > t[j]) & (tt < t[j+1]))
            for w in (60, 90, 120, 150):
                centers = {e: np.interp(v, s.t, t) for e, v in anchors.items() if (i, e) != (2, "dn2")}
                scan = list(range(w//2, int(t[-1])-w//2-65, 15))
                entry = sliding[i, clock, w]
                resolved = indexed(entry["resolved"], "event")
                found = []
                for name, center in [*centers.items(), *((str(c), c) for c in scan)]:
                    idx = np.arange(round(center)-w//2, round(center)+(w+1)//2)
                    idx = idx[(idx >= 0) & (idx + 65 < len(tt))]
                    lags = np.arange(5, 66)
                    idx = idx[valid[idx] & valid[idx[:, None]+lags].all(axis=1)]
                    values = dict(center_s=center, q=np.interp(center, tt, q), status="unresolved")
                    if len(idx) >= max(18, w//2) and x[idx].std() > .0001:
                        r = correlations(x[idx], y[idx[:, None]+lags])
                        k = np.argmax(r)
                        values.update(peak_ncc=r[k], samples=len(idx), lag_s=lags[k])
                        if 0 < k < len(lags)-1 and r[k] >= .2 and np.ptp(r) > .15:
                            values["status"] = "resolved"
                    if name in centers:
                        if w==90 and values["status"]=="resolved" and (np.diff(idx)==1).all():
                            values["dtw_lag_s"] = dtw_lag(np.gradient(q),np.gradient(oxygen_gas),idx)
                        require(("dtw_lag_s" in values)==("dtw_lag_s" in anchored[i,clock,w,name]),
                                "DTW diagnostic coverage")
                        check_fields(anchored[i, clock, w, name], values, "anchored window")
                        checked += 1
                        if name != "up1" and values["status"] == "resolved":
                            pairs[clock, w][i, name] = values
                    elif values["status"] == "resolved":
                        check_fields(resolved[name], values, "sliding window")
                        found.append(values["lag_s"])
                require(len(resolved) == len(found) and entry["total_windows"] == len(scan), "sliding support")
                check_fields(entry, {"median_lag_s": np.median(found) if found else None}, "sliding median")
                total += len(scan)
    require(len(anchored) == checked and len(sliding) == 88, "clock inventory")
    summaries = indexed(bundle["matched_and_unmatched_excluding_up1"], "clock", "window")
    require(len(summaries) == 8, "dual clock comparison inventory")
    for (clock, w), report in summaries.items():
        common = sorted(pairs["t_phys", w].keys() & pairs["t_nominal", w].keys())
        values = pairs[clock, w]
        by_heat = {str(i): np.mean([values[p]["lag_s"] for p in common if p[0] == i]) for i, _ in common}
        distinct = sorted(values.keys() - set(common))
        same(report["matched_pairs"], common, "paired clock support")
        same(sorted(map(tuple, report["unmatched_pairs"])), distinct, "unmatched support")
        weight = [1 / sum(j == i for j, _ in common) for i, _ in common]
        slope = np.polyfit([values[p]["q"] for p in common], [values[p]["lag_s"] for p in common],
                           1, w=np.sqrt(weight))[0]
        check_fields(report, dict(matched_n=len(common), resolved_n=len(values), unmatched_n=len(distinct),
                     slope_s_per_flow=slope, heat_mean_lag_s=by_heat, equal_heat_mean_s=np.mean(list(by_heat.values())),
                     unmatched_equal_heat_mean_s=np.mean([np.mean([values[p]["lag_s"] for p in distinct if p[0]==i])
                         for i in {p[0] for p in distinct}]) if distinct else None), "dual clock")
    return dict(anchored=checked, sliding=total, matched_clock_summaries=len(summaries))


def transport(s, t, p, forward):
    """Invert V(t)+q0*t by vectorized bisection, independently of production Newton steps."""
    lag, displaced, carrier = (p[k] for k in ("tau0", "V_eff", "q0"))
    start = np.asarray(t) if forward else np.asarray(t) - lag
    end = s.t[-1]
    if displaced:
        primitive = s.fits["o2"].antiderivative()
        def F(x):
            return primitive(x) + carrier*x
        target = F(start) + (displaced if forward else -displaced)
        good = (target >= F(0)) & (target <= F(end))
        left, right = np.zeros_like(start), np.full_like(start, end)
        for _ in range(48):
            mid = (left + right) / 2
            below = F(mid) < target
            left = np.where(below, mid, left)
            right = np.where(below, right, mid)
        arrival = np.where(good, (left + right)/2, np.nan)
    else:
        arrival = start
    arrival = arrival + lag if forward else arrival
    return np.where((start >= 0) & (start <= end) & (arrival <= end), arrival, np.nan)


def nullable_close(actual, expected, label):
    actual, expected = np.asarray(actual), np.asarray(expected)
    same(np.isnan(actual), np.isnan(expected), label + " missing")
    ok = ~np.isnan(expected)
    close(actual[ok], expected[ok], label)


def hac(x, y, progress, mask, basis="cubic"):
    n = mask.sum()
    if n < 36:
        return dict(n=n, status="insufficient_support")
    u = progress[mask]
    X = np.vander(u, 3 if basis == "quadratic" else 4, increasing=True)
    if basis == "spline":
        X = np.column_stack([X, np.maximum(u[:, None]-[.25,.40,.55,.70], 0.)**3])
    residual = np.zeros((len(x), 2))
    target = np.column_stack([x[mask], y[mask]])
    residual[mask] = target - X @ np.linalg.lstsq(X, target, rcond=None)[0]
    a, b = residual.T
    denom = a @ a
    if denom < 1e-12:
        return dict(n=n, status="weak_excitation")
    slope = a @ b / denom
    score = a*(b - slope*a)
    meat = score @ score + sum(2*(1-k/13)*(score[k:] @ score[:-k]) for k in range(1, 13))
    se = np.sqrt(max(0, meat))/denom
    ids = np.flatnonzero(mask)
    a, b, mask = [v[ids[0]:ids[-1]+1] for v in (a, b, mask)]
    null = []
    for k in range(13, len(b)-12, 13):
        ok = mask & np.roll(mask, k)
        if ok.sum() > 12 and a[ok] @ a[ok] > 1e-12:
            null.append(a[ok] @ np.roll(b,k)[ok] / (a[ok] @ a[ok]))
    return dict(status="estimated", n=n, bandwidth_s=12, overlap_s=5, slope=slope, se=se,
                p_hac=2*norm.sf(abs(slope)/max(se, 1e-15)), null_slopes=null,
                block_shift_p=(1+np.sum(abs(np.array(null)) >= abs(slope)))/(1+len(null)))


def mechanisms(s, p, report, csv, sensitivity):
    t, z, fits = s.t, s.z, s.fits
    src, det = transport(s, t, p, False), transport(s, t, p, True)
    qsrc = fits["o2"](src)
    for col, values in dict(t_src=src, t_det_forward=det, q_o2_src=qsrc, realized_lag=t-src,
            effective_half_response_lag=t-src+np.log(2)*p["T_lag"],
            tau_ss=np.where(np.isfinite(src),p["tau0"]+p["V_eff"]/(qsrc+p["q0"]),np.nan)).items():
        nullable_close(z[col], values, "offline " + col)
    same(z["valid"], np.isfinite(src), "inverse mask")
    same(z["forward_valid"], np.isfinite(det), "forward mask")
    same(z["flow_support"], np.where(np.isnan(src), "insufficient_history",
         np.where(qsrc < 4, "model_dependent_extrapolation", "main_blow")), "offline support")
    valid = observed(s, det)
    src, det = t[valid], det[valid]
    require(report["n"] == len(src) and (csv.status == report["status"]).all(), "aligned support")
    require(report["heat_no"] == s.h.heat_no and report["group"] == s.h.heat_no[:2]
            and (csv.heat_no == s.h.heat_no).all() and (csv.group == s.h.heat_no[:2]).all(), "mechanism identity")
    if s.seg:
        require(len(src) < 5 and report["status"] == "insufficient_history" and report["stages"] == {}
                and list(csv.stage) == ["all"] and csv.iloc[0].n == len(src), "tail forward history")
        return dict(forward_rows=len(src), status=report["status"])
    require(report["status"] == "estimated" and set(csv.stage) == {"1","2","3","all"}
            and len(csv) == 4, "mechanism stages")
    volume = fits["o2"].antiderivative()
    def V(t):
        return volume(t) - volume(0) + s.v[0]
    span = V(t[-1]) - V(0)
    def stage(t):
        dv = V(t)-V(0)
        return np.where(dv < 450, 1, np.where(dv < .85*span, 2, 3))
    def complete(a, b):
        keep = observed(s, a) & observed(s, b)
        for l, r in s.gaps:
            keep &= (a >= r) | (b <= l)
        return keep
    progress = (V(src)-V(0))/span
    f = {prefix + g: (fits[g] if prefix=="q_" else fits[g].antiderivative())
         for prefix, g in product(("q_", "Q_"), ("co2","co"))}
    def carbon(t):
        return f["Q_co2"](t) + f["Q_co"](t)
    def corr(mask):
        return {k: {name: np.corrcoef(V(src[mask]), func(axis[mask]))[0,1] for name, axis in
                    [("unaligned", src), ("aligned", det)]} for k, func in f.items()}
    rows = {}
    all_corr = corr(np.ones(len(src), bool))
    l, r = src-.025, src+.025
    dl, dr = transport(s,l,p,True), transport(s,r,p,True)
    good = (fits["o2"](src) > .5) & observed(s,l) & observed(s,r) & observed(s,dl) & observed(s,dr)
    jac = (fits["o2"](src)+p["q0"])/(fits["o2"](det-p["tau0"])+p["q0"])
    if p["V_eff"] == 0:
        jac = np.ones(len(src))
    analytic = (f["q_co2"](det)+f["q_co"](det))*jac/fits["o2"](src)
    err = abs((carbon(dr[good])-carbon(dl[good]))/(V(r[good])-V(l[good]))-analytic[good])
    calc = distribution(err)
    require(calc["p99"] < 1e-4 and report["calculus"]["p99"] < 1e-4, "pointwise dQ_C/dV")
    jac_stats = distribution(abs((dr[good]-dl[good])/.05-jac[good]))
    rows["all"] = dict(n=len(src), correlations=all_corr, calculus=calc, time_warp_jacobian=jac_stats)
    check_fields(report, dict(**rows["all"], source_oxygen_origin_m3=V(0), segment_oxygen_span_m3=span,
                              delay_parameters=p), "mechanisms")
    u = np.arange(5., t[-1]+1e-10)
    d0, d1 = transport(s,u-5,p,True), transport(s,u,p,True)
    support = complete(u-5,u) & complete(d0,d1)
    incv, incg = V(u)-V(u-5), carbon(d1)-carbon(d0)
    qco2, qco = f["q_co2"](det), f["q_co"](det)
    curves = {}
    for key, target, use in [
        ("eta_O_model",(qco2+.5*qco)*jac/fits["o2"](src),fits["o2"](src)>.5),
        ("carbon_source_model",(qco2+qco)*jac,np.ones(len(src),bool)),
        ("PCR_model",qco2/np.maximum(qco2+qco,1e-100),qco2+qco>.5),
    ]:
        coeff = report[key]
        knots = np.linspace(.1,.9,9)
        same(coeff["truncated_cubic_knots"],knots,key)
        def sigmoid(p):
            return p[0]+p[1]*expit((progress-p[2])/p[3])
        # Sigmoid coefficients can be poorly identified in a flat tail.
        # Compare fitted responses and the ridge normal equations.
        opt = least_squares(lambda p:(sigmoid(p)-target)[use],[0,1,.16,.05],
            bounds=([-np.inf,-np.inf,0,.008],[np.inf,np.inf,1,.4]))
        trend = sigmoid(coeff["sigmoid"])
        close(trend,sigmoid(opt.x),key+" response",atol=5e-5,rtol=1e-5)
        X = np.column_stack([np.ones(len(src)),progress,progress**2,*[np.maximum(progress-k,0)**3 for k in knots]])
        normal = X[use].T@X[use]+np.diag([1e-8]*3+[.002]*len(knots))
        beta = coeff["smooth_coefficients"]
        close(normal@beta,X[use].T@(target-trend)[use],key+" ridge normal equations",atol=1e-7)
        curves[key] = trend+X@beta
    eta = curves["eta_O_model"]
    for k in (1,2,3):
        mask = stage(src) == k
        keep = mask[:-1] & mask[1:] & (np.diff(np.flatnonzero(valid)) == 1)
        keep &= complete(src[:-1],src[1:]) & complete(det[:-1],det[1:])
        dv = np.diff(V(src))[keep].sum()
        ratios = {key: np.diff(f[key](det))[keep].sum()/dv for key in ("Q_co2","Q_co")}
        ratios.update(carbon=sum(ratios.values()), oxygen_equivalent=ratios["Q_co2"]+.5*ratios["Q_co"])
        vals = eta[mask]
        entry = dict(n=mask.sum(), source_oxygen_volume=dv, cumulative_volume_ratios=ratios,
                     correlations=corr(mask), hac=hac(incv,incg,(V(u)-V(0))/span,support & (stage(u-5)==k) & (stage(u)==k)),
                     eta_O_fitted=dict(n=len(vals), mean=vals.mean(), median=np.median(vals), min=vals.min(), max=vals.max()))
        check_fields(report["stages"][str(k)], entry, f"stage {k}")
        if k == 2:
            s.stage_slopes = {}
            for model in ("quadratic", "cubic", "spline"):
                fit = hac(incv, incg, (V(u)-V(0))/span, support & (stage(u-5)==2) & (stage(u)==2), model)
                fit.pop("null_slopes", None)
                check_fields(sensitivity["by_heat"][str(s.i)][model], fit, "Stage II "+model)
                s.stage_slopes[model] = fit["slope"]
        rows[str(k)] = entry
    def flatten(data, prefix=""):
        for k, v in data.items():
            if isinstance(v, dict):
                yield from flatten(v, prefix+k+"_")
            else:
                yield prefix+k, v
    for row in csv.to_dict("records"):
        expected = dict(flatten(rows[row["stage"]]))
        if row["stage"] == "all":
            expected["calculus_mask"] = report["calculus"]["mask"]
            if not s.seg:
                expected.update(flatten(report["classic"], "classic_"))
        for k in set(csv.columns) - {"att","heat_no","group","segment_id","status","stage"}:
            if k == "hac_null_slopes" and k in expected:
                close(json.loads(row[k]), expected[k], k)
            else:
                check_fields(row, {k:expected.get(k)}, "mechanism CSV")
    return dict(forward_rows=len(src), identity_samples=len(err), p99=calc["p99"], max_error=calc["max"])


def lookup(summary):
    df = table("delay_table")
    q = df.q_O2.to_numpy()
    same(q, [1.85,2.35,2.8,3.5,4,4.35,4.55,4.74,4.85], "lookup flow grid")
    same(df.flow_support, np.where(q<4, "model_dependent_extrapolation","main_blow"), "lookup support")
    fit = summary["lookup_fit"]
    p = fit["D1_plug"]
    tau = p["tau0"] + p["V_eff"]/(q+p["q0"])
    a,b,_ = fit["D2_lin"]
    c,d,k,_ = fit["C2_exp"]
    expected = dict(D1_plug_tau_ss_s=tau, D1_plug_FOPDT_half_step_s=tau+np.log(2)*p["T_lag"],
                    D2_lin_s=np.clip(a-b*(q-4.74),2,65), C2_exp_s=c+d*np.exp(-k*q))
    for j, level in enumerate((10,50,90)):
        expected[f"quantile_PWL_p{level}_s"] = np.interp(q, fit["quantile_knots"], fit["quantile_curves"][j])
    boot = summary["bootstrap"]
    require(boot["seed"] == 2026 and boot["draws"] == 500, "bootstrap design")
    path = ROOT / ".cache/q2-hyx/delay_bootstrap.npz"
    require((ROOT / boot["path"].replace("\\","/")).resolve() == path, "bootstrap path")
    with np.load(path, allow_pickle=False) as z:
        same(z["sampled_heat_ids"], np.random.default_rng(2026).integers(1,11,(500,10)), "bootstrap heat draws")
        same(z["parameter_names"], ["tau0","V_eff","q0","T_lag"], "draw parameters")
        par = z["parameters"]
        require(par.shape == (500,4) and np.isfinite(par).all(), "bootstrap parameter shape")
        draws = par[:,0,None]+par[:,1,None]/(q+par[:,2,None])
        quantities = np.column_stack([draws[:,7], draws[:,5]-draws[:,7], draws[:,1]])
        close(z["quantities"], quantities, "bootstrap quantities")
        ci = np.percentile(quantities,[2.5,97.5],axis=0).T
        check_fields(boot["ci95"], dict(zip(("tau_4.74","delta_4.35_minus_4.74",
                          "tau_2.35_model_dependent_extrapolation"),ci)), "contrast CIs")
    low, high = np.percentile(draws, [2.5,97.5], axis=0)
    expected.update(D1_plug_bootstrap_95_low_s=low, D1_plug_bootstrap_95_high_s=high)
    for name, value in expected.items():
        close(df[name], value, name)
    require(np.isfinite(df.select_dtypes("number")).all().all() and (df.bootstrap_draws==500).all()
            and (df.D1_plug_tau_ss_s>0).all() and (np.diff(df.D1_plug_tau_ss_s)<0).all()
            and (np.diff(df.C2_exp_s)<0 if d>0 else np.diff(df.C2_exp_s)==0).all()
            and d>=0 and (np.diff(df.quantile_PWL_p50_s)<=0).all()
            and (df.quantile_PWL_p10_s<=df.quantile_PWL_p50_s).all()
            and (df.quantile_PWL_p50_s<=df.quantile_PWL_p90_s).all()
            and (low<=tau).all() and (tau<=high).all(), "delay shape, ordering or coverage")
    return dict(flows=len(q), extrapolations=int((q<4).sum()), draws=len(draws), contrast_CI=ci[1].tolist())


def plug_grid():
    grid = list(product((2,8,16,24),(44,88,132,176,220),(0,1.5,3),(4,12,20)))
    grid.extend(product((5,12,20),(22,66,110,154,198),(.5,2),(8,16)))
    return [dict(tau0=a,V_eff=v,q0=b,T_lag=T) for a,v,b,T in grid if a+v/(4.35+b)<=65]


def empirical_source(t, tau):
    arrive, first = np.unique(np.maximum.accumulate(t+tau), return_index=True)
    return np.interp(t, arrive, t[first], left=np.nan, right=np.nan)


def frozen_support(s):
    t = np.arange(0., s.t[-1]+1e-10, 2.)
    q = s.fits["o2"](t)
    V = s.fits["o2"].antiderivative()
    v = s.v[0]+V(t)-V(0)
    earliest = t-65
    for p in plug_grid():
        if p["T_lag"] in (4,8):
            earliest = np.minimum(earliest, transport(s,t,p,False))
    for a,b,k in product((2,12,24),(24,72,140),(.2,.45,.8)):
        if a+b*np.exp(-4.35*k)<=65:
            earliest = np.minimum(earliest, empirical_source(t, a+b*np.exp(-k*q)))
    valid = observed(s,t) & (earliest >= 0)
    for gap in t[~observed(s,t)]:
        valid &= ~((earliest<gap+2) & (t>gap-2))
    masks = {}
    for name, (vol, seconds) in WASH.items():
        wash = (t>=115) if name=="legacy_t115" else (earliest>=seconds) & (np.interp(earliest,t,v)>=vol)
        masks[name] = valid & wash
    return SimpleNamespace(s=s, t=t, q=q, v=v, y=s.fits["co2"](t)+.5*s.fits["co"](t),
                           masks=masks, events=events(t,q))


def features(d, model, fit):
    t, q, p = d.t, d.q, fit.get("parameters")
    if isinstance(p, dict):
        src, lag = transport(d.s,t,p,False), p["T_lag"]
    elif model == "stage_progress_only":
        src, lag = t, 0
    elif model == "D0_const":
        src, lag = t-p[0], p[1]
    else:
        if model == "Quantile-PWL":
            tau, lag = np.interp(q, fit["knots"],fit["curves"][1]), fit["T_lag"]
        elif model == "C2_exp":
            tau, lag = p[0]+p[1]*np.exp(-p[2]*q), p[-1]
        else:
            tau, lag = np.clip(p[0]-p[1]*(q-4.74),2,65), p[-1]
        src = empirical_source(t,tau)
    return filtered_features(d,src,lag)


def filtered_features(d,src,lag):
    t, q = d.t, d.q
    v = np.interp(np.nan_to_num(src),t,d.v)
    X = np.exp(-.5*((v[:,None]-np.linspace(350,3350,10))/420)**2)
    if lag:
        X *= np.interp(np.nan_to_num(src),t,q)[:,None]
        a = np.exp(-2/lag)
        X = lfilter([1-a],[1,-a],X,axis=0,zi=a*X[:1])[0]
    return X




FAMILIES = ("D0_const", "D1_plug", "D2_lin", "C2_exp")
PARAMETERS = ("tau0", "V_eff", "q0", "T_lag")
NULL = {"D1_plug": (0., 0.), "D2_lin": (0.,), "C2_exp": (0., .2)}
RAMP = np.linspace(0, 4.74, 129)
ENVELOPE = np.maximum(65., np.max([a+b*np.exp(-k*RAMP[1:]) for a,b,k in
    product((2,12,24),(24,72,140),(.2,.45,.8)) if a+b*np.exp(-4.35*k)<=65], axis=0))


@lru_cache(8192)
def physical(family, x):
    anchor, T, *shape = x
    if family == "D0_const":
        return anchor, T
    frac = shape[0]
    if family == "D2_lin":
        return anchor, 16*frac, T
    if family == "D1_plug":
        carrier = shape[1] if frac else 0.
        volume = frac*min(220., (anchor-2)*(4.74+carrier))
        return anchor-volume/(4.74+carrier), volume, carrier, T
    k = shape[1]
    ref = np.exp(-4.74*k)
    cap = min((ENVELOPE-anchor)/(np.exp(-k*RAMP[:-1])-ref))
    amp = frac*min(140., (anchor-2)/ref, cap)
    return anchor-amp*ref, amp, k, T


def admissible(family, x):
    p = physical(family, x)
    if family == "D1_plug":
        return p[0]+p[1]/(4.35+p[2]) <= 65
    if family == "C2_exp":
        return p[0]+p[1]*np.exp(-4.35*p[2]) <= 65
    return True


@lru_cache(None)
def fair_grid(family, ceiling):
    shape = {"D0_const":[()], "D2_lin":[(.5,), (1.,)],
             "D1_plug":product((.5,1.), (0.,1.5,3.)),
             "C2_exp":product((.5,1.), (.2,.5,.8))}[family]
    variants = list(shape) + ([NULL[family]] if family in NULL else [])
    times = (4,12,20) if ceiling == 20 else (4,12,20,26,32)
    return [x for a,T,s in product([*range(6,65,4),65], times, variants)
            if admissible(family, x := (a,T,*s))]


def refine(family, start, objective, ceiling, radius):
    bounds = [(6,65,2), (4,ceiling,4), (0,1,.25),
              (.2,.8,.15) if family == "C2_exp" else (0,3,.75)]
    def evaluate(coords):
        x = tuple(np.round(coords,9))
        return objective(x) if admissible(family, x) else np.inf
    best = tuple(start)
    initial = loss = evaluate(start)
    joint = list(start)
    for axis, (value,(lo,hi,spacing)) in enumerate(zip(start,bounds)):
        step = spacing*radius
        left = np.clip(value-step, lo, hi-2*step)
        points = list(left + step*np.arange(3))
        def at(v):
            return evaluate((*start[:axis],v,*start[axis+1:]))
        errors = [at(v) for v in points]
        if np.all(np.isfinite(errors)):
            second = errors[0]-2*errors[1]+errors[2]
            if second > 1e-12:
                vertex = np.clip(points[1]+step*(errors[0]-errors[2])/(2*second),points[0],points[2])
                points.append(vertex)
                errors.append(at(vertex))
        j = np.argmin(errors)
        if errors[j] < initial:
            joint[axis] = points[j]
        if errors[j] < loss:
            best, loss = (*start[:axis], points[j], *start[axis+1:]), errors[j]
    return tuple(joint) if evaluate(joint) < loss else best


def source_map(d, family, p):
    if family == "D0_const":
        return d.t-p[0]
    if family == "C2_exp":
        return empirical_source(d.t,p[0]+p[1]*np.exp(-p[2]*d.q))
    if family == "D2_lin":
        return empirical_source(d.t,np.clip(p[0]-p[1]*(d.q-4.74),2,65))
    lag, volume, carrier, _ = p
    start = d.t-lag
    if not volume:
        return np.where(start>=0, start, np.nan)
    # Invert the independently fitted piecewise polynomial. A fine monotone
    # lookup provides a starting point for the quartic volume equation.
    if not hasattr(d, "primitive"):
        d.rate = PPoly.from_spline(d.s.fits["o2"])
        d.primitive = d.rate.antiderivative()
        d.mesh = np.linspace(0,d.s.t[-1],int(np.ceil(d.s.t[-1]*2))+1)
        d.levels = d.primitive(d.mesh)
    target = d.primitive(start)+carrier*start-volume
    root = np.interp(target,d.levels+carrier*d.mesh,d.mesh,left=np.nan,right=np.nan)
    for _ in range(2):
        root -= (d.primitive(root)+carrier*root-target)/(d.rate(root)+carrier)
    return np.where(start>=0, root, np.nan)


def search_problem(data, scenario, ridge):
    ds = [data[i] for i in sorted(data)]
    masks = [d.masks[scenario] for d in ds]
    @lru_cache(2048)
    def moments(family, p):
        output = []
        for d,mask in zip(ds,masks):
            src = source_map(d,family,p)
            s = src[mask]
            vol,seconds = WASH[scenario]
            if (not np.isfinite(s).all() or (s<seconds).any() or
                    (np.interp(s,d.t,d.v)<vol).any()):
                raise ValueError(f"{family} outside {scenario} frozen rows, heat {d.s.i}")
            for gap in d.t[~observed(d.s,d.t)]:
                require(~((s<gap+2)&(d.t[mask]>gap-2)), "source crossed detector gap")
            X = filtered_features(d,src,p[-1])
            z = np.column_stack((X[mask],d.y[mask]))
            m = z.T@z/len(z)
            output.append([m, m-np.outer(z.mean(axis=0),z.mean(axis=0))])
        return np.array(output)

    def at(family,x):
        if family in NULL and x[2] == 0:
            family,x = "D0_const",x[:2]
        return moments(family,physical(family,x))

    @lru_cache(None)
    def bank(family,ceiling):
        return np.stack([at(family,x) for x in fair_grid(family,ceiling)],axis=2)

    def select(family,objective,ceiling=20,center=False,null=None,coarse=None):
        mode = int(center)
        grid = fair_grid(family,ceiling)
        errors = objective(bank(family,ceiling)[:,mode]) if coarse is None else coarse
        positive = [family not in NULL or x[2]>0 for x in grid]
        start = grid[np.argmin(np.where(positive, errors, np.inf))]
        @lru_cache(None)
        def loss(x):
            return objective(at(family,x)[:,mode,None]).item()
        x = refine(family,start,loss,ceiling,1.)
        if null is not None:
            const = (*null,*NULL[family])
            if loss(const) <= loss(tuple(np.round(x,9))):
                x = const
        return refine(family,x,loss,ceiling,.35)
    return SimpleNamespace(at=at, bank=bank, select=select)


def gains(m, ridge):
    return np.linalg.solve(m[..., :-1,:-1]+ridge,m[..., :-1,-1,None])[...,0]


def quadratic(m,beta):
    b = np.concatenate([beta,-np.ones_like(beta[..., :1])],axis=-1)
    return np.einsum("...i,...ij,...j->...",b,m,b).clip(min=0)


def profile_bootstrap(search, summary, ridge):
    fit, boot = summary["lookup_fit"],summary["bootstrap"]
    def objective(weights):
        def loss(bank):
            m = np.tensordot(weights,bank,axes=(0,0))
            return quadratic(m,gains(m,ridge))
        return loss
    loss = objective(np.full(10,.1))
    null = search.select("D0_const",loss)
    best = {}
    for family in FAMILIES[1:]:
        best[family] = search.select(family,loss,null=null)
        p = physical(family,best[family])
        actual = [fit[family][k] for k in PARAMETERS] if family=="D1_plug" else fit[family]
        close(actual,p,"all-heat refined "+family,atol=2e-6)
    grid = fair_grid("D1_plug",20)
    coords = [*grid, (*null,0.,0.), best["D1_plug"]]
    bank = search.bank("D1_plug",20)
    losses = np.sqrt(np.r_[loss(bank[:,0]),[loss(search.at("D1_plug",x)[:,0,None]).item() for x in coords[-2:]]])
    a,v,b,T = np.array([physical("D1_plug",x) for x in coords]).T
    def tau(q):
        return a+v/(q+b)
    for axis,record in [(v,fit["D1_profile_V_eff"]),(tau(4.74),boot["profiles"]["tau_4.74"]),
            (tau(4.35)-tau(4.74),boot["profiles"]["delta_4.35_minus_4.74"]),
            (tau(2.35),boot["profiles"]["tau_2.35_model_dependent_extrapolation"])]:
        levels,index = np.unique(np.round(axis,8),return_inverse=True)
        minima = np.full(len(levels),np.inf)
        np.minimum.at(minima,index,losses)
        close(np.asarray(record)[:,0],levels,"profile coordinates",atol=2e-6)
        close(np.asarray(record)[:,1],minima,"profile RMSE")
    with np.load(ROOT/".cache/q2-hyx/delay_bootstrap.npz",allow_pickle=False) as z:
        draws = np.random.default_rng(2026).integers(0,10,(500,10))
        same(draws+1,z["sampled_heat_ids"],"resampled heats")
        archived = z["parameters"]
    centering = summary["optimization_sensitivities"]["centering"]
    for mode,label in enumerate(("raw","centered")):
        samples = []
        for chunk in np.array_split(draws,32):
            weights = np.array([np.bincount(ids,minlength=10)/10 for ids in chunk])
            m = np.tensordot(weights,bank[:,mode],axes=(1,0))
            for w,errors in zip(weights,quadratic(m,gains(m,ridge))):
                obj = objective(w)
                null_errors = errors[[x[2]==0 for x in grid]]
                c = search.select("D0_const",obj,center=mode,coarse=null_errors)
                x = search.select("D1_plug",obj,center=mode,null=c,coarse=errors)
                samples.append(physical("D1_plug",x))
        par = np.array(samples)
        close(centering[label+"_zero_volume_rate"], np.mean(par[:,1]==0),label+" bootstrap zero rate")
        if mode==0:
            close(archived,par,"500 refined raw bootstrap winners",atol=2e-5)
            check_fields(boot["boundary_rates"],{k:np.mean(par[:,j]==v) for k,j,v in
                [("V_eff_zero",1,0),("V_eff_max",1,220),("q0_zero",2,0),("q0_max",2,3)]},"boundaries")
    return dict(grid_sizes={k:len(fair_grid(k,20)) for k in FAMILIES},raw_draws=500,centered_draws=500)


def quantile_events(d):
    t = np.arange(int(d.t[-1])+1.)
    x,y = [innovations(np.interp(t,d.t,col)) for col in (d.q,d.y)]
    valid = np.interp(t,d.t,observed(d.s,d.t).astype(float))==1
    lags = np.arange(5,66)
    found = []
    for event,center in d.events.items():
        if event=="up1" or (event=="dn2" and d.s.i==2):
            continue
        idx = np.arange(round(center)-45,round(center)+45)
        idx = idx[(idx>=0)&(idx+65<len(t))]
        idx = idx[valid[idx]&valid[idx[:,None]+lags].all(axis=1)]
        if len(idx)>=45 and x[idx].std()>.0001:
            r = correlations(x[idx],y[idx[:,None]+lags])
            k = np.argmax(r)
            if 0<k<len(lags)-1 and r[k]>=.2 and np.ptp(r)>.15:
                found.append((np.interp(center,d.t,d.q),lags[k]))
    return found


def quantiles(fit, train, events_by_heat, solve=False):
    """Check feasibility and optimal pinball objective using an epigraph LP."""
    knots = np.array([2.35,4.,4.35,4.74,5.])
    same(fit["knots"],knots,"quantile knots")
    obs = [(q,y,1/len(events_by_heat[j])) for j in train for q,y in events_by_heat[j]]
    q,y,w = np.array(obs).T
    w /= sum(w)
    basis = np.column_stack([np.interp(q,knots,col) for col in np.eye(5)])
    A = np.kron(np.eye(3),basis)
    D = np.kron(np.eye(3),np.diff(np.eye(5),n=2,axis=0))
    yy = np.tile(y,3)
    levels = np.repeat([.1,.5,.9],len(y))
    n = len(yy)
    linear, rhs = [], []
    for slope in (levels,levels-1):
        linear.append(np.column_stack([-slope[:,None]*A,-np.eye(n),np.zeros((n,9))]))
        rhs.extend(-slope*yy)
    for signed in (D,-D):
        linear.append(np.column_stack([signed,np.zeros((9,n)),-np.eye(9)]))
        rhs.extend(np.zeros(9))
    order = np.vstack([np.kron(np.eye(3),np.diff(np.eye(5),axis=0)),
                       np.kron(-np.diff(np.eye(3),axis=0),np.eye(5))])
    linear.append(np.column_stack([order,np.zeros((len(order),n+9))]))
    rhs.extend(np.zeros(len(order)))
    penalty = fit["penalty"]
    require(penalty in (.015,.09),"quantile penalty")
    if solve:
        # The pinball LP can have an optimal face. Use the archived solver's
        # variable ordering for reproducible inner-fold tie breaking. The
        # independent epigraph formulation below certifies published curves.
        eq = np.column_stack([A,np.eye(n),-np.eye(n),np.zeros((n,9))])
        constraints = np.vstack([
            np.column_stack([order,np.zeros((len(order),2*n+9))]),
            *[np.column_stack([sign*D,np.zeros((9,2*n)),-np.eye(9)]) for sign in (1,-1)]])
        cost = np.r_[np.zeros(15),levels*np.tile(w,3),(1-levels)*np.tile(w,3),np.full(9,penalty)]
        solution = linprog(cost,A_eq=eq,b_eq=yy,A_ub=constraints,b_ub=np.zeros(len(constraints)),
                           bounds=[(2,65)]*15+[(0,None)]*(2*n+9),method="highs")
        require(solution.success,"inner-fold quantile fit")
        return solution.x[:15].reshape(3,5)
    cost = np.r_[np.zeros(15),np.tile(w,3),np.full(9,penalty)]
    opt = linprog(cost,A_ub=np.vstack(linear),b_ub=rhs,bounds=[(2,65)]*15+[(0,None)]*(n+9),method="highs")
    require(opt.success,"independent quantile LP")
    c = np.array(fit["curves"])
    require(c.shape==(3,5) and np.isfinite(c).all() and (np.diff(c,axis=1)<=1e-9).all()
            and (np.diff(c,axis=0)>=-1e-9).all() and c.min()>=2-1e-9 and c.max()<=65+1e-9,
            "quantile feasibility")
    residual = yy-A@c.ravel()
    loss = np.tile(w,3)@np.maximum(levels*residual,(levels-1)*residual)+penalty*np.sum(abs(D@c.ravel()))
    close(loss,opt.fun,"quantile training objective")


def loho(segments, summary, hand):
    data = {i:frozen_support(segments[i,0]) for i in IDS}
    event_data = {i:quantile_events(d) for i,d in data.items()}
    records = indexed(table("delay_models_loho").to_dict("records"), "scenario","att","model")
    require(set(records) == set(product(WASH,IDS,MODELS)), "complete LOHO factorial")
    means = indexed(summary["loho_equal_heat_means"],"scenario","model")
    require(set(means) == set(product(WASH,MODELS)), "equal heat means inventory")
    require(summary["delay_configuration"]["washes"] == {k:list(v) for k,v in WASH.items()}, "wash design")
    D = np.diff(np.eye(10), n=2, axis=0)
    ridge = .0003*D.T@D + np.eye(10)*1e-7
    scores, designs = {}, {}
    for (scenario,i,model), row in records.items():
        train = sorted(IDS-{i})
        group = [j for j in train if (j<=4)==(i<=4)]
        gains = group if model in ("shared_delay_group_gain","D3_fallback_group") else train
        timing = group if model=="D3_fallback_group" else train
        require(json.loads(row["training_heat_ids"]) == train and json.loads(row["gain_training_heat_ids"]) == gains
                and json.loads(row["timing_training_heat_ids"]) == timing, "LOHO training heat IDs")
        check_fields(row, dict(heat_no=data[i].s.h.heat_no, group=data[i].s.h.heat_no[:2],
                     segment_id=0,status="dormant" if model=="D3_fallback_group" else "evaluated"), "LOHO labels")
        d = data[i]
        mask = d.masks[scenario]
        support = summary["loho_support"][scenario][str(i)]
        same(support["detector_grid_indices"], np.flatnonzero(mask), "frozen detector support")
        check_fields(support, dict(train_ids=train, event_samples={k:np.count_nonzero(mask & (d.t>=v+10)&(d.t<=v+65))
                     for k,v in d.events.items() if k in ("dn1","up2")}), "support")
        fit = json.loads(row["fit_json"])
        if model=="Quantile-PWL":
            quantiles(fit,train,event_data)
        if model=="D1_plug" and scenario=="primary":
            require(fit["parameters"] == hand["folds"][str(i)]["tau_parameters"], "held-out timing")
        gram, rhs = ridge.copy(), np.zeros(10)
        for j in [*gains, i]:
            key = (j,model,row["fit_json"])
            if key not in designs:
                designs[key] = features(data[j],model,fit)
            X = designs[key][data[j].masks[scenario]]
            if j != i:
                weight = 1/(len(X)*len(gains))
                gram += weight*(X.T@X)
                rhs += weight*(X.T@data[j].y[data[j].masks[scenario]])
        error = X@np.linalg.solve(gram,rhs)-d.y[mask]
        exc = np.zeros(len(d.t),bool)
        for k,v in d.events.items():
            if k!="up1":
                exc |= (d.t>=v+10)&(d.t<=v+75)
        score = dict(n=len(error),rmse=rms(error),mae=np.mean(abs(error)),shape_rmse=np.std(error),
                     excitation_rmse=rms(error[exc[mask]]))
        check_fields(row, score, f"LOHO {scenario}/{i}/{model}")
        scores[scenario,i,model] = score
    for (scenario,i,model), row in records.items():
        score = scores[scenario,i,model]
        delta = {"delta_"+k+"_vs_D0":score[k]-scores[scenario,i,"D0_const"][k] for k in METRICS}
        check_fields(row,delta,"paired delta")
        score.update(delta)
    for (scenario,model), row in means.items():
        check_fields(row, {k:np.mean([scores[scenario,i,model][k] for i in IDS])
                           for k in scores[scenario,1,model] if k!="n"}, "LOHO mean")
    improvements = [1-scores["primary",i,"D3_fallback_group"]["shape_rmse"]/
                    scores["primary",i,"shared_delay_group_gain"]["shape_rmse"] for i in sorted(IDS)]
    require(min(improvements)<.03, "D3 activation")
    check_fields(summary["group_check"], dict(paired_shape_improvements=improvements,
                 consistent_three_percent=False, status="dormant"), "D3 status")
    primary = {m:means["primary",m]["rmse"] for m in MODELS}
    require(primary["stage_progress_only"] > primary["D1_plug"] and
            means["primary","stage_progress_only"]["shape_rmse"] > means["primary","D1_plug"]["shape_rmse"],
            "stage-only comparison")
    primary_penalties = [json.loads(records["primary",i,"Quantile-PWL"]["fit_json"])["penalty"] for i in IDS]
    lookup_fit = summary["lookup_fit"]
    modal = min(set(primary_penalties),key=lambda v:(-primary_penalties.count(v),v))
    require(modal==lookup_fit["quantile_penalty"],"all-heat penalty")
    quantiles(dict(knots=lookup_fit["quantile_knots"],curves=lookup_fit["quantile_curves"],penalty=modal),IDS,event_data)
    return dict(scores=len(scores), equal_heat_means=len(means), frozen_supports=40, primary_rmse=primary,
                D3_heats_reaching_3_percent=int(np.sum(np.array(improvements)>=.03)))


def nested_timing(data, scenario, search, summary, ceiling):
    records = indexed(table("delay_models_loho").to_dict("records"),"scenario","att","model")
    diagnostics = summary["optimization_sensitivities"]
    ridge = .0003*(np.diff(np.eye(10),n=2,axis=0).T@np.diff(np.eye(10),n=2,axis=0))+1e-7*np.eye(10)
    ds = list(data.values())
    observations = {j:quantile_events(d) for j,d in enumerate(ds)}
    knots = [2.35,4.,4.35,4.74,5.]
    @lru_cache(None)
    def curves_for(ids,pen):
        return quantiles(dict(knots=knots,penalty=pen),ids,observations,solve=True)
    @lru_cache(None)
    def pwl_moment(j,curve,T):
        d = ds[j]
        src = empirical_source(d.t,np.interp(d.q,knots,curve))
        mask = d.masks[scenario]
        z = np.column_stack([filtered_features(d,src,T)[mask],d.y[mask]])
        return z.T@z/len(z)
    scores = defaultdict(list)
    times = []
    def score(label,i,src,T,beta):
        d = ds[i]
        mask = d.masks[scenario]
        err = filtered_features(d,src,T)@beta-d.y
        exc = np.logical_or.reduce([(d.t>=t+10)&(d.t<=t+75) for k,t in d.events.items() if k!="up1"])
        scores[label].append([rms(err[mask]),np.std(err[mask]),rms(err[mask&exc])])
    for i,d in enumerate(ds):
        train = [j for j in range(len(ds)) if j!=i]
        group = [j for j in train if (j<4)==(i<4)]
        def select_models(ids, gain_ids, families, labels, centered=False, grouped=False):
            def objective(bank):
                if grouped:
                    return np.mean([quadratic(bank[j],gains(bank[[k for k in ids if k!=j and
                        (j<4)==(k<4)]].mean(axis=0),ridge)) for j in ids],axis=0)
                a = bank[ids]
                return quadratic(a,gains((a.sum(axis=0)-a)/(len(ids)-1),ridge)).mean(axis=0)
            null = None
            for family,label in zip(families,labels,strict=True):
                x = search.select(family,objective,ceiling,centered,null)
                p = physical(family,x)
                if family=="D0_const":
                    null = x
                if ceiling==20 and label in MODELS:
                    archived = json.loads(records[scenario,i+1,label]["fit_json"])["parameters"]
                    target = [archived[k] for k in PARAMETERS] if isinstance(archived,dict) else archived
                    close(target,p,f"{scenario}/{i+1}/{label} training optimum",atol=2e-5)
                beta = gains(search.at(family,x)[gain_ids,0].mean(axis=0),ridge)
                score(label,i,source_map(d,family,p),p[-1],beta)
                if label=="D1_plug":
                    times.append(p[-1])
        select_models(train,train,FAMILIES,FAMILIES)
        if ceiling==20:
            select_models(train,group,FAMILIES[:2],("group_null","shared_delay_group_gain"),grouped=True)
            select_models(group,group,FAMILIES[:2],("D3_null","D3_fallback_group"))
            if scenario=="primary":
                select_models(train,train,FAMILIES[:2],("center0","center1"),centered=True)
        best = None
        for pen,T in product((.015,.09),(4,12,20) if ceiling==20 else (4,12,20,26,32)):
            losses = []
            for val in train:
                inner = tuple(j for j in train if j!=val)
                curve = tuple(curves_for(inner,pen)[1])
                beta = gains(np.mean([pwl_moment(j,curve,T) for j in inner],axis=0),ridge)
                losses.append(quadratic(pwl_moment(val,curve,T),beta))
            candidate = (np.mean(losses),pen,T)
            if best is None or candidate[0]<best[0]:
                best = candidate
        _,pen,T = best
        if ceiling==20:
            fit = json.loads(records[scenario,i+1,"Quantile-PWL"]["fit_json"])
            same([pen,T],[fit["penalty"],fit["T_lag"]],"nested PWL selection")
        curve = tuple(curves_for(tuple(train),pen)[1])
        beta = gains(np.mean([pwl_moment(j,curve,T) for j in train],axis=0),ridge)
        score("Quantile-PWL",i,empirical_source(d.t,np.interp(d.q,knots,curve)),T,beta)
    names = ("rmse","shape_rmse","excitation_rmse")
    means = {label:np.mean(values,axis=0) for label,values in scores.items()}
    def compare(record,values):
        for k,v in zip(names,values):
            close(record[k],v,"equal-heat "+k,atol=2e-7)
    if scenario=="primary":
        mix = diagnostics["mixing_ceiling"]
        for family in (*FAMILIES,"Quantile-PWL"):
            compare(mix["means_"+str(ceiling)][family],means[family])
        close(mix["D1_mixing_s_by_heat"][str(ceiling)],times,"selected filter times",atol=2e-6)
        if ceiling==20:
            for label,model in [("group_null","D0_const"),("shared_delay_group_gain","D1_plug")]:
                compare(diagnostics["shared_timing_group_gains"][model],means[label])
            for mode,a,b in [("raw","D0_const","D1_plug"),("centered","center0","center1")]:
                compare(diagnostics["centering"][mode+"_D1_minus_D0"],means[b]-means[a])
        check_fields(mix,dict(primary_s=20,sensitivity_s=32,memory_fixed_transport=summary["lookup_fit"]["D1_plug"]),
                     "mixing design")
        memory = indexed(mix["first_row_filter_memory"][str(ceiling)],"att")
        require(set(memory)==IDS,"memory coverage")
        for d in ds:
            src = transport(d.s,d.t,summary["lookup_fit"]["D1_plug"],False)
            early = np.interp(np.nan_to_num(src),d.t,d.v)-d.v[0]<450
            idx = np.flatnonzero(d.masks[scenario])[0]
            alpha = np.exp(-2/ceiling)
            weight = alpha**idx*early[0]+(1-alpha)*(alpha**np.arange(idx-1,-1,-1))@early[1:idx+1]
            check_fields(memory[d.s.i],dict(first_detector_s=d.t[idx],pre_stage_II_weight=weight),"memory")
    return dict(scenario=scenario, mixing_ceiling_s=ceiling, outer_folds=len(ds), families=list(scores))


def synthetic(summary):
    from scipy.interpolate import make_interp_spline
    trials = summary["synthetic_recovery"]
    levels = np.array([2.35,4.35,4.74])
    false = 0
    for seed in (17,31,53,79):
        rng = np.random.default_rng(seed)
        t = np.arange(0.,1000.,2.)
        q = np.interp(t,np.arange(0,1050,35),rng.uniform(2.3,5.,30))
        s = SimpleNamespace(t=t,fits={"o2":make_interp_spline(t,q,k=3)})
        def response(src,T):
            x = np.interp(np.nan_to_num(src),t,q)
            a = np.exp(-2/T)
            return lfilter([1-a],[1,-a],x,zi=[a*x[0]])[0][t>=180]
        d = SimpleNamespace(s=s,t=t,q=q)
        grid = fair_grid("D1_plug",20)
        def predict(x):
            p = physical("D1_plug",x)
            return response(source_map(d,"D1_plug",p),p[-1])
        design = np.asarray([predict(x) for x in grid])
        subset = [r for r in trials if r["seed"]==seed]
        require([r["truth_family"] for r in subset]==["D1_plug","D1_plug","C2_exp","D0_const"], "truth design")
        for row, spec in zip(subset, [(7.3,117.4,0.,10.7),(11.1,149.3,1.2,15.1),
                                      (12.4,97.,.37,9.5),(18.7,11.3)],strict=True):
            fam = row["truth_family"]
            if fam=="D1_plug":
                p = dict(zip(("tau0","V_eff","q0","T_lag"),spec))
                require(p==row["truth"], "synthetic plug truth")
                src, truth = transport(s,t,p,False), spec[0]+spec[1]/(levels+spec[2])
            elif fam=="C2_exp":
                same(row["truth"],spec,"synthetic C2 truth")
                src = empirical_source(t,spec[0]+spec[1]*np.exp(-spec[2]*q))
                truth = spec[0]+spec[1]*np.exp(-spec[2]*levels)
            else:
                same(row["truth"],spec,"synthetic constant truth")
                src, truth = t-spec[0], spec[0]
            y = response(src,spec[-1])+lfilter([1],[1,-.55],rng.normal(0,.04,len(t)))[t>=180]
            errors = np.mean((design-y)**2,axis=1)
            const = np.array([x[2]==0 for x in grid])
            start = grid[np.argmin(np.where(const,errors,np.inf))][:2]
            def constant_mse(x):
                return np.mean((response(t-x[0],x[1])-y)**2)
            opt = minimize(constant_mse,start,method="L-BFGS-B",bounds=[(6,65),(4,20)],
                           options=dict(ftol=1e-14,gtol=1e-10))
            require(opt.success,"synthetic constant fit")
            cp = dict(zip(PARAMETERS,(opt.x[0],0.,0.,opt.x[1])))
            for k in PARAMETERS:
                close(row["constant_estimate"][k],cp[k],"synthetic constant "+k,atol=3e-5)
            start = grid[np.argmin(np.where(const,np.inf,errors))]
            mse = lambda x: np.mean((predict(x)-y)**2)
            x = refine("D1_plug",start,mse,20,1.)
            x = refine("D1_plug",x,mse,20,.35)
            plug = dict(zip(PARAMETERS,physical("D1_plug",x)))
            loss = np.sqrt(mse(tuple(np.round(x,9))))
            null = np.sqrt(opt.fun)
            delta = null-loss
            bic = 2*len(y)*np.log(null/loss)-2*np.log(len(y))
            detected = delta>=.002 and bic>0
            est = plug if detected else cp
            for key,par in [("estimate",est),("raw_argmin",plug if delta>0 else cp)]:
                for k in PARAMETERS:
                    close(row[key][k],par[k],key+" "+k,atol=3e-5)
            close(row["tau_errors"],est["tau0"]+est["V_eff"]/(levels+est["q0"])-truth,
                  "synthetic lag errors",atol=3e-5)
            check_fields(row, dict(delta_rmse=delta,bic_gain=bic,flow_effect_detected=detected,
                         rmse=loss if detected else null), "synthetic replay")
            if fam=="D0_const":
                check_fields(row,dict(false_positive_slope=detected,raw_false_positive_slope=delta>0),"false positives")
                false += int(detected)
    require(len(trials)==16 and false==0,"constant-truth false positives")
    return dict(trials=len(trials), constant_truth=4, false_positives=false)


def spectral(s, row):
    t = np.arange(int(s.t[-1])+1.)
    with np.load(ROOT / f".cache/q1-hyx/models/att{s.i:02}_{s.h.heat_no}_routeA.npz", allow_pickle=False) as z:
        wl = z["wavelengths"]
        band = z["reconstructed"][s.rows][:,(wl>=600)&(wl<=800)].mean(axis=1)
    x = innovations(np.interp(t,s.t,band))
    y = innovations(s.fits["co2"](t)+.5*s.fits["co"](t))
    idx = np.arange(100,len(t)-66)
    lags = np.arange(66)
    idx = idx[observed(s,idx) & observed(s,idx[:,None]+lags).all(axis=1)]
    def peak(y):
        r = correlations(x[idx], y[idx[:,None]+lags])
        k = np.argmax(abs(r))
        return k, r[k]
    k,r = peak(y)
    null = np.array([abs(peak(np.roll(y,shift))[1]) for shift in range(75,len(t)-75,17)])
    check_fields(row, dict(n=len(idx),band_nm=[600,800],lag_s=k,r=r,null_peaks=null,
                 block_shift_p=(1+np.sum(null>=abs(r)))/(1+len(null))), "Q1 spectral corroboration")
    return len(null)


def gap_sensitivity(s, p, report):
    jumps = np.flatnonzero(np.diff(s.v[s.u])>15)
    require(len(jumps)==report["large_jumps"]==15 and report["att"]==5,"gap design")
    cases = indexed(report["cases"],"update_ending_row","ticks")
    original = transport(s,s.t,p,False)
    settings = {}
    for j in jumps:
        row = s.u[j+1]
        for n in range(int(s.z["dt_lo"][row]),int(s.z["dt_hi"][row])+1):
            dt = s.dt.copy()
            dt[j] = n
            settings[row,n] = dt
    for side in ("lo","hi"):
        dt = s.dt.copy()
        dt[jumps] = s.z["dt_"+side][s.u[1:][jumps]]
        settings["all_"+side,None] = dt
    require(set(settings)==set(cases),"gap enumeration")
    for key,dt in settings.items():
        t = axis(np.arange(len(s.t)),s.u,dt)
        f = fit_o2(t,s.u,np.diff(s.v[s.u]),np.ones(len(dt),bool))
        src = transport(SimpleNamespace(t=t,fits={"o2":f}),t,p,False)
        good = np.isfinite(src)&np.isfinite(original)
        shift = (t-src-s.t+original)[good]
        displacement = np.interp(src[good],t,s.rows)-np.interp(original[good],s.t,s.rows)
        check_fields(cases[key],dict(n=good.sum(),lag_delta_min_s=shift.min(),lag_delta_max_s=shift.max(),
            source_row_max_displacement=max(abs(displacement)),
            changed_availability=np.sum(np.isfinite(original)!=np.isfinite(src))),"Att 5 sensitivity")
    return dict(jumps=len(jumps),timing_alternatives=len(settings))


def channel_delay(s, records):
    t = np.arange(int(s.t[-1])+1.)
    q = s.fits["o2"](t)
    anchors = {k:v for k,v in events(t,q).items() if k!="up1" and (s.i,k)!=(2,"dn2")}
    by_event = indexed(records,"event")
    require(anchors.keys()==by_event.keys(),"relative channel event coverage")
    lags = np.arange(10,66)
    for name,c in anchors.items():
        idx = t[(t>=c+5)&(t<=c+85)&observed(s,t)]
        if len(idx)<40:
            check_fields(by_event[name],dict(status="unresolved",reason="insufficient support"),"channel support")
            continue
        trend = np.vander((idx-idx.mean())/40,3,increasing=True)
        def remove_trend(x):
            return x-trend@np.linalg.lstsq(trend,x,rcond=None)[0]
        gas = remove_trend(np.column_stack([s.fits[g](idx) for g in ("co2","co")]))
        u = remove_trend(np.interp(idx[:,None]-lags,t,q))
        beta = (u.T@gas)/np.maximum(np.sum(u*u,axis=0)[:,None],1e-10)
        score = np.mean((gas[:,None,:]-u[:,:,None]*beta)**2,axis=0)/np.maximum((gas**2).mean(axis=0),1e-12)
        common = np.argmin(score.sum(axis=1))
        best = score.argmin(axis=0)
        loss = score[best,[0,1]]
        weak = (min(1-loss)<.15 or any(j in (0,len(lags)-1) for j in [*best,common]) or
                any(np.ptp(lags[score[:,j]<=loss[j]+.03])>12 for j in (0,1)))
        check_fields(by_event[name],dict(center_s=c,status="unresolved" if weak else "resolved",
            shared_s=lags[common],signed_gains=beta[best,[0,1]],improvement_vs_slow_trend=1-loss,
            joint_relative_improvement=score[common].sum()-loss.sum(),
            relative_co2_minus_co_s=None if weak else lags[best[0]]-lags[best[1]]),"channel delay")
    return len(records)


def receipt_state(h):
    nominal = (h.sequence-1)*.5
    clocks = np.zeros(len(nominal))
    uncertain = np.zeros(len(nominal),bool)
    rates = np.full(len(nominal),np.nan)
    ages = np.zeros(len(nominal))
    for seg in np.unique(h.segment_id):
        ids = np.flatnonzero(h.segment_id==seg)
        ref, tick, last_gap = 2.35,0.,-np.inf
        last = ids[0]
        for i in ids[1:]:
            step = nominal[i]-nominal[i-1]
            dv = h.cum_o2[i]-h.cum_o2[i-1]
            clock = clocks[i-1]+step
            if dv>0:
                single = .65*ref<=dv<=1.52*ref
                tick = max(clocks[i-1]+min(.25,step),tick+(1. if single else max(1.,dv/ref)))
                clock,last = tick,i
                if single:
                    ref = .65*ref+.35*dv
            if dv>15 or step>3:
                last_gap = clock
            clocks[i] = clock
            uncertain[i] = clock-last_gap<=6
            ages[i] = nominal[i]-nominal[last]
        t = clocks[ids]
        left = t.searchsorted(t-6,side="right")-1
        valid = left>=0
        rates[ids[valid]] = np.maximum(0,(h.cum_o2[ids[valid]]-h.cum_o2[ids[left[valid]]])/
                                      (t[valid]-t[left[valid]]))
    return clocks,uncertain,rates,(rates>0)&(ages<=3)&~uncertain


def causal_spectrum(segments,summary):
    report = summary["optimization_sensitivities"]["spectral"]
    bands = [(600,800),(500,600),(600,700),(700,800),(585,593),(762,770)]
    pairs = list(combinations(range(1,6),2))
    require(report["bands_nm"]==[[list(b)] for b in bands]+[[list(bands[i]),list(bands[j])] for i,j in pairs],
            "spectral candidates")
    lags = np.arange(66)
    def innovations_causal(x):
        short = lfilter(np.ones(5)/5,[1],x)
        return np.diff(short-lfilter(np.ones(35)/35,[1],short),axis=-1,prepend=0.)
    samples,counts = {},{}
    for att in sorted(IDS):
        s = segments[att,0]
        h = s.h
        clock,uncertain,_,_ = receipt_state(h)
        clock = clock[s.rows]
        t = np.arange(int(clock[-1])+1.)
        idx = clock.searchsorted(t,side="right")-1
        bands_raw = np.array([h.intensity[:len(clock),(lo<=h.wavelengths)&(h.wavelengths<=hi)].mean(axis=1)
                              for lo,hi in bands])
        b = innovations_causal(bands_raw[:,idx])
        X = np.vstack([b,*[(b[i]+b[j])/2 for i,j in pairs]])
        y = innovations_causal((h.co2+.5*h.co)[idx])
        bad = (t-clock[idx]>2)|uncertain[idx]
        recent = np.convolve(bad.astype(int),np.ones(41),mode="full")[:len(t)]>0
        issue = np.arange(100,len(t)-66)
        issue = issue[~recent[issue[:,None]+lags].any(axis=1)]
        counts[str(att)] = len(issue)
        if len(issue)>=66:
            x = X[:,issue]
            x = (x-x.mean(axis=1,keepdims=True))/np.maximum(x.std(axis=1,keepdims=True),1e-8)
            Y = y[issue[:,None]+lags]
            corr = x@(Y-Y.mean(axis=0))/(len(issue)*np.maximum(Y.std(axis=0),1e-8))
            samples[att] = corr,x,y,issue
    check_fields(report,dict(common_issue_counts=counts,min_issue_count=66,offline_heats=10,
                 offline_nominal_detections=sum(r["block_shift_p"]<=.05 for r in summary["spectral_corroboration"].values())),
                 "spectral support")
    for label in ("broadband","training_selected"):
        records = indexed(report[label]["folds"],"att")
        require(records.keys()==samples.keys(),"spectral folds")
        signed, detections = [],0
        for att,(corr,x,y,issue) in samples.items():
            train = sorted(samples.keys()-{att})
            avg = np.mean([samples[j][0] for j in train],axis=0)
            avg = avg[:1] if label=="broadband" else avg
            b,k = np.unravel_index(np.argmax(abs(avg)),avg.shape)
            sign = np.sign(avg[b,k])
            signed.append(sign*corr[b,k])
            runs = [r for r in np.split(np.arange(len(issue)),np.flatnonzero(np.diff(issue)>1)+1) if len(r)>=160]
            p = None
            if runs:
                xs = np.concatenate([x[b,r] for r in runs])
                xs = sign*(xs-xs.mean())/max(xs.std(),1e-8)
                ys = [y[issue[r]+k] for r in runs]
                target = xs@np.concatenate(ys)
                rng = np.random.default_rng(2046)
                null = [xs@np.concatenate([np.roll(z,rng.integers(60,len(z)-59)) for z in ys]) for _ in range(999)]
                p = (1+np.sum(null>=target))/1000
                detections += int(p<=.05)
            check_fields(records[att],dict(train_ids=train,band=b,lag_s=k,signed_r=signed[-1],block_shift_p=p),label)
        check_fields(report[label],dict(mean_signed_r=np.mean(signed),nominal_detections=detections),label)
    return dict(eligible_heats=len(samples),bands=16,shifts=999,common_issue_counts=counts)


def causal(heats, q1, hand, summary):
    from causal_q3_contract import causal_rows
    online = hand["online_causal_assets"]
    fields = ("row_id segment_id t_nominal clock last_update_clock single_tick_reference window_left_row "
              "seconds_since_update cum_o2 q_backward spectrum_589 spectrum_766 reset uncertain_window "
              "valid conditional_dead_time prediction_horizon target_clock co2_prediction co_prediction "
              "low_flow_extrapolation").split()
    require(online["fields"]==fields and online["entry"]=="causal_q3_contract.causal_rows" and
            hand["alignment"]["direction"]=="offline only" and "future-flow forward horizon selection" in online["forbidden"]
            and set(online["allowlist"])=={"sequence through issue","native spectra through issue","cum_o2 through issue",
            "observed co2/co through issue for reset only","fixed wavelength calibration","frozen fold coefficients"}
            and "segments" not in online, "online/offline boundary")
    require(online["features"] == ["intercept","cum_o2/3400","q_backward","log1p(spectrum_589)/10",
            "log1p(spectrum_766)/10","(cum_o2/3400)^2"], "online predictor feature order")
    stored = indexed(hand["causality_checks"],"held_out")
    contract = summary["causal_q3_contract"]
    require(set(stored)==IDS and set(map(int,hand["folds"]))==IDS and stored==indexed(contract["folds"],"held_out"),
            "causality record inventory")
    checks = indexed(q1["fold_checks"],"att_idx")
    live = {}
    def stream(h,p,beta):
        return causal_rows(h.sequence,h.intensity,h.wavelengths,h.cum_o2,h.co2,h.co,p,beta)
    with np.load(ROOT / ".cache/q1-hyx/models" / q1["fold_file"],allow_pickle=False) as archive:
        for i in sorted(IDS):
            fold, h = hand["folds"][str(i)], heats[i]
            train = sorted(IDS-{i})
            group = [j for j in train if heats[j].heat_no[:2]==h.heat_no[:2]]
            require(fold["held_out"]==i and fold["zero_overlap"] is True and fold["train_ids"]==train
                    and fold["q1_group_train_ids"]==group, "held-out overlap")
            for mode, expected in [("shared",train),("group",group)]:
                same(archive[f"att{i:02}_{mode}_train_ids"],expected,"Q1 fold archive")
                same(checks[i][mode]["train_ids"],expected,"Q1 fold metadata")
            p, beta = SimpleNamespace(**fold["tau_parameters"]), np.asarray(fold["witness_beta"])
            gram,rhs = 1e-4*np.eye(6),np.zeros((6,2))
            labels = 0
            for j in train:
                hj = heats[j]
                rows = stream(hj,p,np.zeros((6,2)))
                blocks,targets = [],[]
                for seg in np.unique(rows[:,1]):
                    idx = np.flatnonzero(rows[:,1]==seg)
                    z = rows[idx]
                    right = z[:,3].searchsorted(z[:,17])
                    available = (z[:,14]==1)&(right<len(z))
                    available &= z[right.clip(max=len(z)-1),3]-z[:,17] <= 1
                    v = z[available,8]/3400
                    blocks.append(np.column_stack([np.ones(len(v)),v,z[available,9],
                                  np.log1p(z[available,10:12])/10,v*v]))
                    label_rows = idx[right[available]]
                    targets.append(np.column_stack([hj.co2[label_rows],hj.co[label_rows]]))
                X,Y = np.vstack(blocks),np.vstack(targets)
                gram += X.T@X/len(X)
                rhs += X.T@Y/len(X)
                labels += len(X)
            close(beta,np.linalg.solve(gram,rhs),"training-only witness coefficients")
            require(labels==fold["training_labels"], "training labels")
            z = stream(h,p,beta)
            good = z[:,14]==1
            clock,uncertain,rate,valid = receipt_state(h)
            same(z[:,3],clock,"receipt clock")
            same(z[:,13],uncertain,"receipt uncertainty")
            nullable_close(z[:,9],rate,"backward rate")
            same(good,valid,"valid issues")
            same(z[:,1],h.segment_id,"online break resets")
            H = p.tau0+p.V_eff/(z[good,9]+p.q0)+np.log(2)*p.T_lag
            close(z[good,16],H,"online horizon")
            close(z[good,17],z[good,3]+H,"issue-time target")
            require(np.isnan(z[~good,15:20]).all(), "unavailable online values")
            record = stored[i]
            require(record["cutoffs"]==len(h.sequence) and record["passed"] is True and record["bit_mismatches"]==0
                    and record["current_row_positive_control"] is True and record["compared_columns"]==fields
                    and record["valid_issues"]==good.sum(), "stored prefix result")
            raw = [h.intensity,h.cum_o2,h.co2,h.co]
            poisoned = [np.bitwise_not(h.intensity),h.cum_o2+321.,h.co2+17.,h.co+29.]
            def replay(seq,arrays):
                return causal_rows(seq,arrays[0],h.wavelengths,*arrays[1:],p,beta).view(np.uint64)
            expected = z.view(np.uint64)
            require(not np.array_equal(replay(h.sequence,poisoned)[:,[8,10,11]],expected[:,[8,10,11]]),
                    "current row positive control")
            for end in range(1,len(z)+1):
                for src,dst in zip(raw,poisoned):
                    dst[end-1] = src[end-1]
                require(np.array_equal(replay(h.sequence[:end],[a[:end] for a in raw]),expected[:end]) and
                        np.array_equal(replay(h.sequence,poisoned)[:end],expected[:end]), f"causal replay {i}/{end}")
            live[str(i)] = len(z)
    cutoffs = sum(r["cutoffs"] for r in stored.values())
    require(cutoffs==contract["cutoffs"]==13589 and contract["passed"] is True and contract["bit_mismatches"]==0,
            "causal aggregate")
    return dict(folds=10,stored_cutoffs=cutoffs,live_cutoffs=live,bit_mismatches=0,fields=len(fields))


def upstream(segments, summary, hand, q1):
    q0path = ROOT/"src/Q0/hyxQ0/results/q0_timebase_handoff.json"
    q0 = read_json(q0path)
    lineage = summary["upstream_lineage"]
    require(lineage == hand["provenance"]["upstream_lineage"] and all(lineage[k]==v for k,v in
            q1["timebase_lineage"].items()), "upstream provenance copies")
    require(q0["offline_only"] is lineage["offline_only"] is True and lineage["q3_causal_isolated"] is True
            and lineage["q0_segments_sha256"]==digest(q0path.with_name("q0_preprocessed_segments.npz"))
            and lineage["q0_handoff_sha256"]==digest(q0path) and lineage["q1_handoff_sha256"]==
            digest(Q1/"results/q1_q3_handoff.json"),"Q0/Q1 digests and permissions")
    root = ROOT/".cache/q1-hyx/models"
    expected = {q1["fold_file"]}
    for i in IDS:
        s = segments[i,0]
        row = q0["heats"][str(i)]
        require(row["config"]==lineage["q0_config"] and row["operational"]=="P0_IVS_Clock"
                and row["sha256"]==summary["source_sha256"][str(i)],"Q0 per-heat provenance")
        axis = row["paths"]["P0_IVS_Clock"]
        same(axis,s.t,"Q0 workbook clock")
        for route in "AB":
            name = f"att{i:02}_{s.h.heat_no}_route{route}.npz"
            expected.add(name)
            with np.load(root/name,allow_pickle=False) as z:
                mask = z["segment_id"]==0
                same(mask,s.h.segment_id==0,"Q1 model segment membership")
                same(z["sequence"],s.h.sequence,"Q1 model row order")
                same(z["t_phys"][mask],axis,"Q1 Q0 model axis")
                if (~mask).any():
                    same(z["t_phys"][~mask],segments[i,1].t,"local post-break clock")
                require(z["source_sha256"].item()==row["sha256"] and z["q0_config"].item()==row["config"]
                        and z["q0_handoff_sha256"].item()==digest(q0path),"Q1 archive lineage")
    names = sorted(p.name for p in root.glob("*.npz"))
    hashes = {n:digest(root/n) for n in names}
    require(set(names)==expected and hashes==lineage["model_sha256"],"Q1 models inventory")
    for suffix,key in [(".npz","model_inventory_sha256"),("_routeA.npz","route_a_sha256"),("_routeB.npz","route_b_sha256")]:
        payload = "".join(n+" "+hashes[n]+"\n" for n in names if n.endswith(suffix)).encode()
        require(hashlib.sha256(payload).hexdigest()==lineage[key],key)
    require(lineage["causal_fold_sha256"]==hashes[q1["fold_file"]],"Q1 causal archive")
    require(all(hand["offline_training_assets"]["validation"][k]==summary[k] for k in
                ("relations","onset","unconstrained_lag","optical_delay","frozen_alignment")),"offline report copies")
    require(set(hand["online_causal_assets"]).isdisjoint({"upstream_lineage","validation","model_sha256"}),
            "offline asset exposure")
    return dict(verified_npz=len(expected),q0_sha256=digest(q0path),exact_physical_axes=10)


def transfer_checks(grid, summary):
    fields = ["q_CO2","q_CO","Q_CO2","Q_CO"]
    arrays = {}
    for i in sorted(IDS):
        g = grid[(grid.att==i)&(grid.segment_id==0)]
        arrays[i] = (g.V_O2.to_numpy()-g.V_O2.iloc[0],g.t_phys.to_numpy(),g[fields].to_numpy(),g.observed_mask.to_numpy())
    scores = indexed(table("relations_loho_summary").to_dict("records"),"dx","model","target")
    folds = indexed(summary["relations"]["folds"],"dx","att","model","target")
    require(len(scores)==48 and len(folds)==480,"relation row inventory")
    for dx,dt in ((50,10),(100,20),(200,40)):
        for i,(x,t,y,obs) in arrays.items():
            train = sorted(IDS-{i})
            curves = []
            for axis,step in enumerate((dx,dt)):
                buckets = defaultdict(list)
                for j in train:
                    u,values,seen = arrays[j][axis],arrays[j][2],arrays[j][3]
                    for center in np.arange(0,u[-1]+1e-9,step):
                        valid = seen & (np.abs(u-center)<=step/2)
                        if valid.any():
                            buckets[center].append(np.median(values[valid],axis=0) if center else values[0])
                knots = sorted(k for k,v in buckets.items() if len(v)>=3)
                med = np.stack([np.median(buckets[k],axis=0) for k in knots])
                med[:,2:] = np.maximum.accumulate(med[:,2:],axis=0)
                curves.append(np.stack([np.interp((x,t)[axis],knots,col,left=np.nan,right=np.nan)
                                        for col in med.T],axis=1))
            px,pt = curves
            gram = np.zeros((2,2))
            rhs = np.zeros((2,4))
            for j in train:
                xx,_,yy,seen = arrays[j]
                sel = seen & (xx<=3300)
                basis = np.stack([np.ones(sel.sum()),xx[sel]],axis=1)
                gram += basis.T@basis/sel.sum()
                rhs += basis.T@yy[sel]/sel.sum()
            beta = np.linalg.solve(gram,rhs)
            beta[0,2:] = 0.
            beta[1,2:] = rhs[1,2:]/gram[1,1]
            models = dict(time_curve=pt,oxygen_curve=px,oxygen_affine=np.maximum(0,beta[0]+x[:,None]*beta[1]),
                integrated_oxygen_curve=np.c_[px[:,:2],cumulative_trapezoid(px[:,:2],t,initial=0,axis=0)])
            mask = obs & (x<=3300)
            for name,pred in models.items():
                require(np.isfinite(pred[mask]).all(),"relation interpolation support")
                for k,target in enumerate(fields):
                    r = folds[dx,i,name,target]
                    require(r["train_ids"]==train and r["dt"]==dt,"relation training complement")
                    truth = y[mask,k]
                    err = pred[mask,k]-truth
                    check_fields(r, dict(n_scored=len(err),n_x_range=(x<=3300).sum(),mae=np.abs(err).mean(),
                        rmse=rms(err),r2=1-(err@err)/np.sum((truth-truth.mean())**2)), "relation held-out")
    for (dx,name,k),r in scores.items():
        rr = [folds[dx,i,name,k] for i in sorted(IDS)]
        mae = np.array([h["mae"] for h in rr])
        all_y = np.concatenate([y[seen&(x<=3300),fields.index(k)] for x,_,y,seen in arrays.values()])
        sse = sum(h["rmse"]**2*h["n_scored"] for h in rr)
        expected = dict(macro_mae=mae.mean(),worst_heat_mae=mae.max(),median_heat_mae=np.median(mae),
            macro_rmse=np.mean([h["rmse"] for h in rr]),macro_r2=np.mean([h["r2"] for h in rr]),
            pooled_r2=1-sse/np.sum((all_y-all_y.mean())**2),n_scored=14835,n_x_range=sum(h["n_x_range"] for h in rr))
        check_fields(r,expected,"relation CSV summary")
        copies = indexed(summary["relations"]["summary"],"dx","model","target")
        check_fields(copies[dx,name,k],expected,"relation JSON summary")
    return dict(rows=48,folds=480,common_observed_rows=14835)


def classic_checks(segments, summary):
    records = read_json(RESULTS/"q2_mechanisms_summary.json")
    per = indexed(records["segments"],"att","segment_id")
    csv = table("mechanisms_summary").query("segment_id==0 and stage=='all'").set_index("att")
    values = defaultdict(list)
    for i in sorted(IDS):
        s = segments[i,0]
        t = np.arange(0,s.t[-1]+1e-10,.5)
        vo = s.fits["o2"].antiderivative()(t)
        x = vo-vo[0]
        seen = observed(s,t)
        select = seen & (x<=3300)
        end = np.array([j for j in range(40,len(x),40) if select[j] and all(seen[j-40:j+1])])
        for gas in ("co2","co"):
            f = s.fits[gas]
            for letter,y in (("q",f(t)),("Q",f.antiderivative()(t)-f.antiderivative()(0.))):
                k = letter+"_"+gas.upper()
                checks = dict(level_rho=spearmanr(x[select],y[select]).statistic,
                    increment_20s_rho=spearmanr(x[end]-x[end-40],y[end]-y[end-40]).statistic)
                if letter=="Q":
                    line = linregress(x[select],y[select])
                    checks.update(slope=line.slope,r2=line.rvalue**2)
                else:
                    j = np.flatnonzero(seen)[np.argmax(y[seen])]
                    checks.update(V_peak_over_V_tot=(x[j]+s.v[0])/(x[-1]+s.v[0]),x_peak_over_x_end=x[j]/x[-1])
                for key,v in checks.items():
                    # Machine-level differences in the independently fitted spline can split ties.
                    tol = 1e-4 if "rho" in key else 1e-8
                    close(per[i,0]["classic"][k][key],v,"classic "+key,atol=tol)
                    close(csv.loc[i,"classic_"+k+"_"+key],per[i,0]["classic"][k][key],"classic CSV")
                    values[k,key].append(per[i,0]["classic"][k][key])
    for (k,key),v in values.items():
        for output in (records["classic_summary"], summary["relations"]["classic"]):
            check_fields(output[k][key],dict(mean=np.mean(v),median=np.median(v)),"classic heat summary")
    return dict(heats=10,co2_peak_before_co=sum(a<b for a,b in zip(values["q_CO2","V_peak_over_V_tot"],
                                                                    values["q_CO","V_peak_over_V_tot"])))


def window_lag_checks(segments, summary):
    fields = ("width_s","channel","subset")
    bins = indexed(table("delay_unconstrained_bins").to_dict("records"),*fields,"flow_bin")
    evidence = summary["unconstrained_lag"]
    copies = indexed(evidence["bins"],*fields,"flow_bin")
    trends = indexed(evidence["trends"],*fields)
    require(len(bins)==len(copies)==90 and len(trends)==18,"window inventories")
    labels = ("<4.0","4.0-4.5","4.5-5.0","5.0-5.5",">=5.5")
    edges = [-np.inf,4,4.5,5,5.5,np.inf]
    skipped = {}
    for width,expected in ((150,174),(120,184),(90,194)):
        length = 2*width+1
        centered = np.arange(length)-(length-1)/2
        unit = centered/np.linalg.norm(centered)
        records = defaultdict(list)
        skipped[width] = 0
        for i in sorted(IDS):
            s = segments[i,0]
            t = np.arange(0,s.t[-1]+1e-10,.5)
            oxygen = s.fits["o2"](t)
            co2,co = s.fits["co2"](t),s.fits["co"](t)
            for j in range(0,len(t)-length-180+1,60):
                if any(t[j] < b and t[j+length+179] > a for a,b in s.gaps):
                    skipped[width] += 1
                    continue
                q = oxygen[j:j+length]
                x = q-q.mean()
                x -= (x@unit)*unit
                for gas,y in (("co2",co2),("co",co),("combined",co2+.5*co)):
                    windows = np.lib.stride_tricks.sliding_window_view(y[j:j+length+180],length)
                    z = windows-windows.mean(axis=1,keepdims=True)
                    z -= (z@unit)[:,None]*unit
                    denom = np.linalg.norm(z,axis=1)*np.linalg.norm(x)
                    r = np.divide(z@x,denom,out=np.full(181,np.nan),where=denom>1e-9)
                    if np.isfinite(r).any():
                        peak = np.nanargmax(r)
                        records[gas].append((i,q.mean(),peak/2,r[peak]))
        require(skipped[width]>0,"missing gap rejection")
        for gas, rows in records.items():
            require(len(rows)==expected,"all-window count")
            all_rows = pd.DataFrame(rows,columns=["att","flow","lag","r"])
            for subset,g in (("all",all_rows),("interior_peak",all_rows.query("0 < lag < 90"))):
                fits,rank,shorter = [],[],[]
                for _,v in g.groupby("att"):
                    fits.append(linregress(v.flow,v.lag).slope)
                    rank.append(spearmanr(v.flow,v.lag).statistic)
                    lo,hi = v.loc[v.flow<4,"lag"],v.loc[v.flow>=4.5,"lag"]
                    if len(hi) and len(lo):
                        shorter.append(hi.median()<lo.median())
                signs = np.array(list(product([1,-1],repeat=len(fits))))
                def flip(values):
                    return np.mean(abs(signs@values/len(values))>=abs(np.mean(values))-1e-11)
                rho,p = spearmanr(g.flow,g.lag)
                fit = linregress(g.flow,g.lag)
                stats = dict(rho=rho,rho_p=p,ols_slope=fit.slope,ols_p=fit.pvalue,
                    mean_within_heat_slope=np.mean(fits),slope_signflip_p=flip(fits),
                    rho_signflip_p=flip(rank),high_shorter_n=sum(shorter),paired_heats=len(shorter),
                    high_shorter_fraction=np.mean(shorter))
                key = width,gas,subset
                check_fields(trends[key],dict(**stats,n_windows=len(g),n_heats=g.att.nunique(),
                    boundary_rate=g.lag.isin([0,90]).mean()),"free lag trend")
                for k,label in enumerate(labels):
                    w = g[(g.flow>=edges[k])&(g.flow<edges[k+1])]
                    med = w.groupby("att")[["flow","lag","r"]].median()
                    vals = dict(typical_q=None,lag_median=None,lag_p25=None,lag_p75=None,
                                typical_r=None,boundary_rate=None)
                    if len(med):
                        low,mid,high = np.percentile(med.lag,[25,50,75])
                        vals.update(typical_q=med.flow.median(),lag_median=mid,lag_p25=low,lag_p75=high,
                                    typical_r=med.r.median(),boundary_rate=w.lag.isin([0,90]).mean())
                    if k>=3:
                        require(w.empty,"unsupported upper flow bin")
                    for source in (bins,copies):
                        check_fields(source[(*key,label)],dict(**stats,**vals,n_windows=len(w),
                                    n_heats=len(med)),"unconstrained lag bin")
    return dict(bin_rows=len(bins),windows_per_channel={"150":174,"120":184,"90":194},
                rejected_gap_spans=skipped,free_fits=len(trends))


def onset_checks(segments, summary):
    csv = table("onset_response")
    key = ("clock","gas","threshold","persistence")
    def select(kind, fields):
        return indexed(csv[csv.record_type==kind].to_dict("records"),*fields)
    markers = select("marker",(*key,"att"))
    folds = select("fold",(*key,"cohort","att"))
    scores = select("summary",(*key,"cohort"))
    jfold = indexed(summary["onset"]["folds"],*key,"cohort","att")
    jscore = indexed(summary["onset"]["summary"],*key,"cohort")
    require(set(folds)==set(jfold) and set(scores)==set(jscore),"onset JSON inventory")
    require((len(markers),len(folds),len(scores))==(200,720,80) and len(csv)==1000,"onset CSV inventory")
    events_by_key, curves = defaultdict(dict), {}
    for i in sorted(IDS):
        s = segments[i,0]
        for clock in ("t_phys","t_nominal"):
            axis = s.t if clock=="t_phys" else s.z["t_nominal"]-s.z["t_nominal"][0]
            t = np.arange(0.,min(180.,axis[-1])+1e-9,.5)
            if clock=="t_phys":
                fits = s.fits
            else:
                dv = np.diff(s.v[s.u])
                fits = {"o2":fit_o2(axis,s.u,dv,np.ones(len(dv),bool))}
                for gas in ("co2","co"):
                    fits[gas] = fit_gas(axis,plateaus(axis,s.z[gas+"_raw"]))
            primitive = fits["o2"].antiderivative()
            x = primitive(t)-primitive(0.)
            curves[clock,i] = t,x
            gaps = np.flatnonzero(s.z["gap_after"])
            for gas in ("CO2","CO"):
                y = fits[gas.lower()](t)
                base = np.median(y[:10])
                for level,secs in ((1.,3),(.5,3),(2.,3),(1.,1),(1.,5)):
                    above = y>=base+level
                    starts = np.flatnonzero(above & ~np.r_[False,above[:-1]])
                    crossing = next(k for k in starts if k+2*secs<len(y) and above[k:k+2*secs+1].all())
                    left = max(0,crossing-1)
                    tau = t[left] if left==crossing else t[left]+.5*(base+level-y[left])/(y[crossing]-y[left])
                    dose = np.interp(tau,t,x)
                    oxygen = fits["o2"](tau).item()
                    gap = any(t[left]<axis[g+1] and t[crossing]+secs>axis[g] for g in gaps)
                    group = clock,gas,level,secs
                    expected = dict(baseline=base,onset_s=tau,dose_m3=dose,q_early_10s=x[20]/10,
                        q_early_20s=x[40]/20,avg_q_to_marker=dose/tau,inst_q_at_crossing=oxygen,
                        below_4_m3s=bool(oxygen<4),in_marked_gap=gap)
                    check_fields(markers[(*group,i)],expected,"onset marker")
                    events_by_key[group][i] = expected
    primary = events_by_key["t_phys","CO",1.,3]
    require(primary[6]["in_marked_gap"] and [i for i in primary if primary[i]["below_4_m3s"]]==[5],
            "physical CO marker support")
    require(all(r["below_4_m3s"] for r in events_by_key["t_phys","CO2",1.,3].values()),"physical CO2 support")
    for group,events_by_id in events_by_key.items():
        for cohort,omit in (("all10",set()),("without_heat5",{5}),("without_heat6",{6}),("without_heat5_6",{5,6})):
            ids = sorted(IDS-omit)
            def median(field, use):
                return np.median([events_by_id[i][field] for i in use])
            errors = []
            for i in ids:
                train = sorted(set(ids)-{i})
                dose, constant = median("dose_m3",train),median("onset_s",train)
                e = events_by_id[i]
                t,x = curves[group[0],i]
                right = np.searchsorted(x,dose,side="left")
                require(0<right<len(x),"dose outside counter")
                pred = t[right-1]+(t[right]-t[right-1])*(dose-x[right-1])/(x[right]-x[right-1])
                early10,early20 = dose/e["q_early_10s"],dose/e["q_early_20s"]
                for record in (folds[(*group,cohort,i)],jfold[(*group,cohort,i)]):
                    require(list(map(int,record["train_ids"].split(",")))==train,"onset training fold")
                    check_fields(record,dict(training_dose=dose,dose_prediction=pred,constant_prediction=constant,
                        onset_s=e["onset_s"],early10_prediction=early10,early20_prediction=early20),"onset LOHO")
                errors.append(np.array([pred,constant,early10,early20])-e["onset_s"])
            stats = dict(n_heats=len(ids),median_dose=median("dose_m3",ids),median_onset=median("onset_s",ids))
            for name,err in zip(("dose","constant","early10","early20"),np.array(errors).T,strict=True):
                stats["mae_"+name] = np.mean(abs(err))
                stats["rmse_"+name] = rms(err)
            for record in (scores[(*group,cohort)],jscore[(*group,cohort)]):
                check_fields(record,stats,"onset cohort")
    return dict(markers=len(markers),folds=len(folds),summaries=len(scores),att6_CO_gap=True,
                physical_low_flow_CO2=10,physical_low_flow_CO=1)


def audit_detrend(values, indices):
    residual = np.empty_like(values)
    decay = np.exp(-2/30)
    for j, value in enumerate(values):
        if j==0 or indices[j]!=indices[j-1]+1:
            baseline = value
        else:
            baseline += (1-decay)*(value-baseline)
        residual[j] = value-baseline
    return residual


def audit_paired(a,b):
    a,b = np.asarray(a),np.asarray(b)
    if np.array_equal(a,b):
        return dict(mean_delta=0.,wilcoxon_p=1.,paired_t_p=1.)
    return dict(mean_delta=np.mean(a-b),wilcoxon_p=wilcoxon(a,b).pvalue,paired_t_p=ttest_rel(a,b).pvalue)


def optical_blocks(segments, indices, configs):
    """Independently build counter first passages, prefix-aligned spectral features and scoring blocks."""
    blocks = {}
    for i in sorted(IDS):
        s = segments[i,0]
        h = s.h
        t = s.t
        lattice = np.arange(0,t[-1]+1e-10,.5)
        def bands(values):
            columns = []
            for j,(lo,hi) in enumerate(((400,700),(600,800),(400,700),(588,590),(766,770),(450,500),(650,680))):
                region = values[:,(h.wavelengths>=lo)&(h.wavelengths<=hi)].astype(float).clip(0)
                columns.append(np.log1p(np.median(region,axis=1)) if j==2 else region.mean(axis=1)/10000)
            return np.array(columns).T
        root = ROOT/".cache/q1-hyx/models"
        with np.load(root/f"att{i:02}_{h.heat_no}_routeB.npz",allow_pickle=False) as z:
            route = bands(z["reconstructed"][s.rows])
        raw = bands(h.intensity[s.rows])
        times,_,rates,_ = receipt_state(h)
        when = indices[i]*2.
        select = t.searchsorted(when,side="right")-1
        y2,y1 = s.fits["co2"](when),s.fits["co"](when)
        labels = np.c_[y2,y1,y2+.5*y1]
        primitive = s.fits["o2"].antiderivative()
        vphys = np.interp(t,lattice,s.v[0]+primitive(lattice)-primitive(0.))
        qphys = np.interp(t,lattice,s.fits["o2"](lattice))
        for kind,clock,v,q,intensity in (
            ("offline",t,vphys,qphys,route),
            ("receipt_model",times[s.rows],s.v,np.nan_to_num(rates[s.rows]),route),
            ("receipt_native",times[s.rows],s.v,np.nan_to_num(rates[s.rows]),raw)):
            design = []
            for anchor,law,fraction,mix in configs:
                if law=="plug":
                    end = np.searchsorted(clock,clock-anchor*(1-fraction),side="right")-1
                    displacement = anchor*4.74*fraction
                    src = np.minimum(end,v.searchsorted(v[np.maximum(end,0)]-displacement,side="right")-1)
                else:
                    scale = 1.
                    if law=="optical_inverse":
                        scale = .75+.5*np.clip(np.log1p(10000*intensity[:,1])/np.log(65536),0,1)
                    delay = anchor*((1-fraction)+fraction*4.74*scale/np.maximum(q,.75))
                    fifo = np.maximum.accumulate(clock+delay.clip(2,90))
                    src = np.searchsorted(fifo,clock,side="right")-1
                require((src<=np.arange(len(v))).all() and (src[select]>=0).all(),"optical time ordering")
                output = intensity[np.maximum(src,0)].copy()
                if mix:
                    weight = -np.expm1(-np.diff(clock)/mix)
                    for pos,w in enumerate(weight,1):
                        output[pos] = output[pos-1]+w*(output[pos]-output[pos-1])
                stage = v[select]/3400
                design.append(np.c_[np.ones(len(select)),stage,stage*stage,output[select],labels])
            blocks[kind,i] = np.stack(design)
    return blocks


def audit_optical_fit(moment,j):
    """Fit each one-component optical regression from the inner training covariance."""
    mean = moment[:,0,3:10]
    covariance = moment[:,3:10,3:10] - mean[:,:,None]*mean[:,None,:]
    sd = np.maximum(np.diagonal(covariance,axis1=1,axis2=2),1e-12)**.5
    corr = covariance/(sd[:,:,None]*sd[:,None,:])
    pc = np.linalg.svd(corr,hermitian=True)[2][:,0,:]/sd
    cross = (moment[:,3:10,10+j]-mean*moment[:,0,10+j,None])/sd
    pls = cross/np.maximum(1e-12,np.linalg.norm(cross,axis=1,keepdims=True))/sd
    directions = np.zeros((len(mean),7,7))
    directions[:,:5,:5] = np.eye(5)
    directions[:,5,:],directions[:,6,:] = pc,pls
    n = len(mean)
    gram = np.zeros((n,7,4,4))
    gram[:,:,:3,:3] = moment[:,None,:3,:3]
    gram[:,:,:3,3] = np.einsum("nij,nkj->nki",moment[:,:3,3:10],directions)
    gram[:,:,3,:3] = gram[:,:,:3,3]
    gram[:,:,3,3] = np.einsum("nki,nij,nkj->nk",directions,moment[:,3:10,3:10],directions)
    rhs = np.zeros((n,7,4))
    rhs[:,:,:3] = moment[:,None,:3,10+j]
    rhs[:,:,3] = np.einsum("nki,ni->nk",directions,moment[:,3:10,10+j])
    beta = np.linalg.solve(gram+np.diag([1e-10,1e-5,1e-5,1e-5]),rhs[...,None])[...,0]
    return np.concatenate((beta[:,:,:3],beta[:,:,3,None]*directions),axis=2)


def optical_refit(segments,indices,report):
    features = ["visible","red","log_median","Na","K","PCA1","PLS1"]
    configs = [(a,law,f,T) for a in (10,25,40,55)
        for law,fracs in (("constant",[0]),("plug",[.5,1]),("inverse",[.5,1]),("optical_inverse",[.5,1]))
        for f in fracs for T in (0,12)]
    require([tuple(p) for p in report["configs"]]==configs and report["features"]==features,"optical search grid")
    blocks = optical_blocks(segments,indices,configs)
    moments = {key:z.transpose(0,2,1)@z/z.shape[1] for key,z in blocks.items()}
    folds = indexed(report["folds"],"arm","cohort","channel","att","model")
    aggregates = indexed(report["summary"],"arm","cohort","channel")
    require(len(folds)==228 and len(aggregates)==12,"optical fold inventory")
    @lru_cache(maxsize=256)
    def fit(kind, train, channel):
        return audit_optical_fit(np.mean([moments[kind,i] for i in train],axis=0),channel)
    for arm,training,testing in (("strict","receipt_model","receipt_native"),("offline","offline","offline")):
        for cohort,ids in (("all10",IDS),("without_heat5",IDS-{5})):
            for j,channel in enumerate(("CO2","CO","Combined")):
                pairs = []
                for hold in sorted(ids):
                    train = tuple(sorted(ids-{hold}))
                    inner_loss = []
                    for val in train:
                        inner_train = tuple(i for i in train if i!=val)
                        beta = fit(training,inner_train,j)
                        m = moments[testing,val]
                        residual = np.concatenate((beta,-np.ones((*beta.shape[:2],1))),axis=2)
                        use = [*range(10),10+j]
                        m = m[:,use,:][:,:,use]
                        inner_loss.append(np.einsum("nki,nij,nkj->nk",residual,m,residual))
                    mse = np.mean(inner_loss,axis=0)
                    scores = []
                    for model in ("fixed","dynamic"):
                        outer = folds[arm,cohort,channel,hold,model]
                        require(tuple(outer["train_ids"])==train,"optical training complement")
                        candidates = [k for k,c in enumerate(configs) if (c[1]=="constant")==(model=="fixed")]
                        k,feature = np.unravel_index(np.argmin(mse[candidates]),(len(candidates),len(features)))
                        k = candidates[k]
                        require(configs[k]==tuple(outer["config"]) and features[feature]==outer["feature"],
                                f"optical inner selection {arm}/{hold}/{channel}/{model}")
                        beta = fit(training,train,j)[k,feature]
                        close(outer["beta"],beta,"fold-only optical coefficients",atol=2e-6,rtol=2e-7)
                        block = blocks[testing,hold][k]
                        y,pred = block[:,10+j],block[:,:10]@beta
                        err = rms(pred-y)
                        r = np.corrcoef(audit_detrend(pred,indices[hold]),audit_detrend(y,indices[hold]))[0,1]
                        check_fields(outer,dict(n=len(y),inner_mse=mse[k,feature],rmse=err,r=r),"held-out optics")
                        scores.extend([err,r])
                    pairs.append(scores)
                fixed_rmse,fixed_r,dynamic_rmse,dynamic_r = np.array(pairs).T
                check_fields(aggregates[arm,cohort,channel],dict(fixed_rmse=fixed_rmse.mean(),fixed_r=fixed_r.mean(),
                    dynamic_rmse=dynamic_rmse.mean(),dynamic_r=dynamic_r.mean(),
                    rmse_test=audit_paired(dynamic_rmse,fixed_rmse),r_test=audit_paired(dynamic_r,fixed_r)),"optical pairs")
    return len(folds)


def optical_poison_replay(segments, grid, indices):
    """Exercise the producer as a system under test, comparing complete prediction vectors."""
    from contextlib import nullcontext
    from unittest.mock import patch
    import delay_q2 as producer

    mains,frames,folds,heats = {},{},{},[]
    for i in sorted(IDS):
        s = segments[i,0]
        heats.append(s.h)
        mains[i] = SimpleNamespace(t_phys=s.t,row_id=s.rows,cum_o2=s.v,co2=s.z["co2_raw"],co=s.z["co_raw"])
        frames[i] = grid[(grid.att==i)&(grid.segment_id==0)]
        folds[i] = dict(detector_grid_indices=indices[i])
    original_load = np.load
    original_filter = producer.detrended
    def replay(poison):
        inputs = []
        def observe(series,idx):
            inputs.append(np.array(series,copy=True))
            return original_filter(series,idx)
        def archive(path,*args,**kwargs):
            obj = original_load(path,*args,**kwargs)
            if poison is None or Path(path).name!=f"att{poison:02}_{segments[poison,0].h.heat_no}_routeB.npz":
                return obj
            with obj:
                reconstruction = obj["reconstructed"]
            # Reverse spectral and temporal order and change brightness, entirely in memory.
            return nullcontext({"reconstructed":100.+.37*reconstruction[::-1,::-1]})
        with patch.object(np,"load",archive),patch.object(producer,"detrended",observe):
            result = producer.optical_validation(heats,mains,frames,folds)
        require(len(inputs)==2*len(result["folds"]),"optical predictions observed")
        return {(r["arm"],r["cohort"],r["channel"],r["att"],r["model"]):inputs[2*j]
                for j,r in enumerate(result["folds"])}
    clean = replay(None)
    checked = 0
    for i in sorted(IDS):
        poisoned = replay(i)
        hold = [k for k in clean if k[3]==i]
        for k in hold:
            if k[0]=="strict":
                same(clean[k].view(np.uint64),poisoned[k].view(np.uint64),"strict optical poison replay")
                checked += 1
        require(any(not np.array_equal(clean[k],poisoned[k]) for k in hold if k[0]=="offline"),
                "poison did not affect offline control")
    return checked


def alignment_and_optical_checks(segments, grid, summary, data):
    report = summary["frozen_alignment"]
    indices = {i:np.flatnonzero(d.masks["primary"]) for i,d in data.items()}
    sizes = [len(indices[i]) for i in sorted(IDS)]
    same(sizes,[291,280,284,295,291,283,293,283,292,302],"frozen support per heat")
    require(sum(sizes)==2894,"primary common rows")
    fits = indexed(table("delay_models_loho").query("scenario=='primary'").to_dict("records"),"att","model")
    folds = indexed(report["folds"],"att","channel","model")
    out = indexed(report["summary"],"channel","model")
    require((len(folds),len(out))==(120,12),"alignment inventory")
    check_fields(report, dict(filter_time_s=30,step_s=2),"detrending definition")
    alignments = ("Unaligned","D0_const","D1_plug","Quantile-PWL")
    values = defaultdict(list)
    for i,d in data.items():
        ix = indices[i]
        same(ix,summary["loho_support"]["primary"][str(i)]["detector_grid_indices"],"frozen row indices")
        gas2,gas1 = d.s.fits["co2"](d.t[ix]),d.s.fits["co"](d.t[ix])
        for name in alignments:
            src = d.t
            if name!="Unaligned":
                fit = json.loads(fits[i,name]["fit_json"])
                if name=="D0_const":
                    src = d.t-fit["parameters"][0]
                elif name=="D1_plug":
                    src = transport(d.s,d.t,fit["parameters"],False)
                else:
                    src = empirical_source(d.t,np.interp(d.q,fit["knots"],fit["curves"][1]))
            x = audit_detrend(d.s.fits["o2"](src[ix]),ix)
            for gas,y in (("CO2",gas2),("CO",gas1),("Combined",gas2+.5*gas1)):
                r = np.corrcoef(x,audit_detrend(y,ix))[0,1]
                check_fields(folds[i,gas,name],dict(n=len(ix),r=r),"aligned correlation")
                values[gas,name].append(r)
    for (gas,name),v in values.items():
        check_fields(out[gas,name],dict(mean=np.mean(v),median=np.median(v),
            vs_fixed=audit_paired(v,values[gas,"D0_const"]),
            vs_unaligned=audit_paired(v,values[gas,"Unaligned"])),"paired timing alignment")
    optical_folds = optical_refit(segments,indices,summary["optical_delay"])
    poison_count = optical_poison_replay(segments,grid,indices)
    return dict(detector_rows=sum(sizes),alignments=len(folds),nested_optical_folds=optical_folds,
                poisoned_holdouts=10,strict_prediction_vectors_bit_identical=poison_count)


def figures():
    folder = PACKAGE / "figures"
    names = ["01_all10_6curves_overlay","02_outlier_step_and_clock_diagnostics",
             "03_vo2_gas_relationships","04_dynamic_delay_tau_q",
             "05_validation_loho_synthetic_spectral","06_onset_and_alignment_validation"]
    sizes = [(4080,2880),(4380,2940),(4740,3450),(4560,3840),(4800,2550),(4740,2640)]
    expected = {f"fig_q2_{n}.png":size for n,size in zip(names,sizes,strict=True)}
    require(set(expected)=={p.relative_to(folder).as_posix() for p in folder.rglob("*.png")},"PNG inventory")
    out = {}
    signatures = set()
    for name,size in expected.items():
        path = folder / name
        with Image.open(path) as im:
            require(im.format=="PNG" and im.size==size, f"PNG dimensions {name}")
            dpi = im.info["dpi"]
            # PNG stores integer pixels/metre. 11811 px/m is the encoding of 300 DPI.
            same(np.rint(np.asarray(dpi)/.0254), [11811,11811], "PNG physical resolution")
            im.verify()
        with Image.open(path) as im:
            im.load()
            gray = im.convert("L")
            entropy = gray.entropy()
            require(entropy>.25 and gray.getextrema()[0]<80, "blank figure " + name)
            signatures.add(hashlib.sha256(gray.tobytes()).hexdigest())
            out[name] = dict(size=list(size),dpi=list(dpi),entropy=entropy)
    require(len(signatures)==6,"duplicate figure pixels")
    return out


def static_checks():
    sources = sorted(SCRIPTS.glob("*.py"))
    links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", (PACKAGE/"README.md").read_text(encoding="utf8"))
    require(links, "README link inventory")
    for target in links:
        require((PACKAGE/unquote(target)).exists(),"README link "+target)
    # Enumerate write destinations, including callers of the local write wrappers.
    # Review a changed sink before accepting a new output path in this audit.
    permitted = {
        "causal_q3_contract": {"mkdir":{"cache","dest.parent"}, "replace":{"tmp -> path","temp -> dest"},
            "open":{"tmp wb","temp w"}, "unlink":{"tmp","temp"}, "savez_compressed":{"stream"}, "dump":{"stream"}},
        "delay_q2": {"mkdir":{"path.parent"}, "savez_compressed":{"path"}},
        "plotting_q2": {"mkdir":{"path.parent"},"open":{"temp wb"},"savefig":{"stream"},
            "replace":{"temp -> path"}, "unlink":{"temp"},
            "save":{f"OVERVIEWS[{i}]" for i in range(6)}},
        "validate_q2": {"mkdir":{"path.parent"},"open":{"temp w"},"unlink":{"temp"},
            "replace":{"temp -> path"},"dump":{"stream"},"to_csv":{"stream"},"write_file":{"path","RESULTS / name"},
            "write_json":{"RESULTS / TABLE_NAMES[3]","RESULTS / TABLE_NAMES[6]","RESULTS / TABLE_NAMES[7]",
                          "CACHE / 'c2_clock_sliding.json'"},
            "write_csv":{f"TABLE_NAMES[{i}]" for i in (0,1,2,4,5,8,9,10)}},
        "verify_q2":{"write_text":{"OUTPUT"}},
    }
    bindings = {
        "delay_q2":{"path":"CACHE / 'delay_bootstrap.npz'"},
        "plotting_q2":{"path":"FIGURES / name","temp":"path.with_name(f'{path.name}.tmp.{os.getpid()}')"},
        "validate_q2":{"temp":"path.with_name(f'{path.name}.tmp.{os.getpid()}')"},
        "causal_q3_contract":{"dest":"PACKAGE / 'results/q2_q3_handoff.json'","cache":"CACHE / 'handoff'",
                              "stem":"cache / f'att{i:02}_seg{s.segment_id}.npz'",
                              "tmp":"stem.with_name(f'{stem.name}.tmp.{os.getpid()}')",
                              "temp":"dest.with_name(f'{dest.name}.tmp.{os.getpid()}')",
                              "path":"cache / f'att{i:02}_seg{s.segment_id}_{digest[:16]}.npz'"},
    }
    calls = {}
    for path in sources:
        tree = ast.parse(path.read_bytes(),filename=str(path))
        compile(tree,str(path),"exec")
        # Import smoke tests for all modules, including imports inside entry points.
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                for alias in node.names:
                    importlib.import_module(alias.name)
            elif isinstance(node,ast.ImportFrom) and node.module!="__future__":
                module = importlib.import_module(node.module)
                for alias in node.names:
                    require(hasattr(module,alias.name),f"{path.name}: missing {node.module}.{alias.name}")
        if path.resolve()!=Path(__file__).resolve():
            importlib.import_module(path.stem)
        sinks = defaultdict(set)
        bound = {}
        for node in ast.walk(tree):
            if isinstance(node,ast.Assign):
                for lhs in node.targets:
                    if isinstance(lhs,ast.Name) and lhs.id in bindings.get(path.stem,{}):
                        bound.setdefault(lhs.id,set()).add(ast.unparse(node.value))
            if not isinstance(node,ast.Call):
                continue
            func = ast.unparse(node.func)
            name = func.split(".")[-1]
            owner = ast.unparse(node.func.value) if isinstance(node.func,ast.Attribute) else ""
            if name in {"mkdir","unlink","write_text","write_bytes","touch","rmdir"}:
                dest = owner
            elif name=="replace" and owner and len(node.args)==1:
                dest = owner+" -> "+ast.unparse(node.args[0])
            elif name=="open" and func=="open":
                require(len(node.args)==2 and isinstance(node.args[1],ast.Constant)
                        and node.args[1].value in ("w","wb"),"unreviewed file mode")
                dest = ast.unparse(node.args[0])+" "+node.args[1].value
            elif name in {"savefig","savez_compressed","to_csv","write_file","write_json","write_csv","dump","save"}:
                dest = ast.unparse(node.args[1 if name in {"save","dump"} else 0])
            elif name=="open" and func!="Image.open":
                require(len(node.args)==1 and ast.literal_eval(node.args[0])=="rb","unreviewed open: "+func)
                continue
            else:
                require(name not in {"NamedTemporaryFile","remove","rename","rmtree","move","copyfile","copytree","system","Popen","tofile"},
                        "unreviewed filesystem/process call: "+func)
                continue
            sinks[name].add(dest)
        require(sinks==permitted.get(path.stem,{}),f"unreviewed write destinations {path.name}: {dict(sinks)}")
        for k,expr in bindings.get(path.stem,{}).items():
            require(bound.get(k)=={expr},f"unreviewed path binding {path.stem}.{k}")
        calls[path.name] = {k:sorted(vals) for k,vals in sinks.items()}
    data = sys.modules["data_io_q2"]
    plots,validate = sys.modules["plotting_q2"],sys.modules["validate_q2"]
    require(data.CACHE.resolve()==ROOT/".cache/q2-hyx" and data.PACKAGE.resolve()==PACKAGE
            and plots.FIGURES.resolve()==PACKAGE/"figures" and validate.RESULTS.resolve()==RESULTS,
            "C2 output roots")
    for root,names in [(plots.FIGURES,plots.FIGURE_NAMES),(RESULTS,validate.TABLE_NAMES)]:
        require(all((root/name).resolve().is_relative_to(root) and (root/name).is_file() for name in names),
                "producer path outside artifact root")
    return dict(parsed_and_imported=[p.name for p in sources],readme_links=links,reviewed_write_destinations=calls)


def read_only(event, args):
    # Actual CPython filesystem audit during C3, including producer imports and replay.
    if event=="open":
        path, _, flags = args
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            if not isinstance(path, (str,bytes,os.PathLike)) or Path(os.fsdecode(path)).resolve()!=OUTPUT:
                raise PermissionError(f"C3 write outside report: {path}")
    elif event in {"os.remove","os.rename","os.rmdir","os.mkdir","os.link","os.symlink","os.chmod","os.truncate",
                   "os.utime","shutil.copyfile","subprocess.Popen","os.system"}:
        raise PermissionError(f"C3 disallows {event}")


def main():
    started = perf_counter()
    sys.addaudithook(read_only)
    report = dict(status="FAIL", checks={}, failures=[])
    def run(label, function, *args):
        try:
            result = function(*args)
            report["checks"][label] = dict(status="PASS", evidence=result)
            print("PASS", label, flush=True)
            return result
        except Exception as e:
            message = f"{type(e).__name__}: {e}"
            report["checks"][label] = dict(status="FAIL",error=message)
            report["failures"].append(label+": "+message)
            print("FAIL",label,message,flush=True)
    try:
        with threadpool_limits(limits=1):
            summary = read_json(RESULTS/"q2_validation_summary.json")
            hand = read_json(RESULTS/"q2_q3_handoff.json")
            heats,segments,q1,hashes = inputs(summary,hand)
            run("provenance",lambda:dict(sha256=hashes,segments=len(segments),offline_assets=12,
                Q1_and_Q2_manifests=3,source_modules=len(hand["provenance"]["module_sha256"])))
            metrics = table("reconstruction_metrics").set_index(["att","segment_id"],verify_integrity=True)
            grid = table("continuous_curves_all_heats")
            groups = grid.groupby(["att","segment_id"])
            require(set(metrics.index)==set(groups.groups)==KEYS, "CSV segment inventory")
            require(len(grid)==summary["curve_rows"]==15411 and summary["heats"]==10
                    and summary["segments"]==12 and summary["grid_step_s"]==.5, "summary inventory")
            close(metrics.groupby(level="att").runtime_segment_s.transform("sum"),metrics.runtime_heat_s,"runtime totals")
            require((metrics.runtime_segment_s>0).all(), "segment runtimes")
            close(metrics[[g+"_quadrature_relative" for g in CHANNELS]].max().max(),
                  summary["reconstruction"]["maximum_quadrature_relative"], "quadrature summary")
            for key,s in segments.items():
                run(f"curves/{key[0]}/{key[1]}",curves,s,groups.get_group(key),metrics.loc[key])
            run("Q0_Q1_offline_lineage",upstream,segments,summary,hand,q1)
            run("relations_LOHO",transfer_checks,grid,summary)
            run("classic_response_statistics",classic_checks,segments,summary)
            run("unconstrained_window_lags",window_lag_checks,segments,summary)
            run("startup_onset_LOHO",onset_checks,segments,summary)
            run("stage_B_interventions",interventions,segments,metrics,summary)
            sensitivity = summary["optimization_sensitivities"]
            run("short_series_calibration",tail_blocks,segments,sensitivity)
            run("gas_lambda",gas_penalties,segments,sensitivity["gas_lambda"])
            run("blind_clock_deletion",deletion,segments,summary)
            run("dual_clock",clock_windows,segments,summary)
            run("delay_lookup",lookup,summary)
            run("LOHO",loho,segments,summary,hand)
            run("synthetic_recovery",synthetic,summary)
            run("Att5_gap_sensitivity",gap_sensitivity,segments[5,0],hand["folds"]["5"]["tau_parameters"],
                summary["gap_sensitivity"])
            mech_rows = table("mechanisms_summary")
            mech = indexed(read_json(RESULTS/"q2_mechanisms_summary.json")["segments"],"att","segment_id")
            mech_csv = mech_rows.groupby(["att","segment_id"])
            require(set(mech)==set(mech_csv.groups)==KEYS,"mechanism inventory")
            for key,s in segments.items():
                run(f"mechanisms/{key[0]}/{key[1]}",mechanisms,s,hand["folds"][str(s.i)]["tau_parameters"],
                    mech[key],mech_csv.get_group(key),sensitivity["stage_II_HAC"])
                if not s.seg:
                    run(f"spectral/{s.i}",spectral,s,summary["spectral_corroboration"][str(s.i)])
                    run(f"channel_delay/{s.i}",channel_delay,s,summary["channel_delay"][str(s.i)])
            def stage_counts():
                hac_report = sensitivity["stage_II_HAC"]
                same(hac_report["spline_knots"],[.25,.4,.55,.7],"HAC knots")
                return {m:sum(segments[i,0].stage_slopes[m]<0 for i in IDS)
                        for m in ("quadratic","cubic","spline")}
            run("stage_II_negative_slopes",stage_counts)
            run("causal_multiband",causal_spectrum,segments,summary)
            run("Q3",causal,heats,q1,hand,summary)
            data = {i:frozen_support(segments[i,0]) for i in sorted(IDS)}
            run("frozen_alignment_and_nested_optical",alignment_and_optical_checks,segments,grid,summary,data)
            D = np.diff(np.eye(10),n=2,axis=0)
            ridge = .0003*(D.T@D)+1e-7*np.eye(10)
            for scenario in WASH:
                search = search_problem(data,scenario,ridge)
                run("nested_timing/"+scenario,nested_timing,data,scenario,search,summary,20)
                if scenario=="primary":
                    run("refined_profile_and_bootstrap",profile_bootstrap,search,summary,ridge)
                    run("mixing_ceiling_32",nested_timing,data,scenario,search,summary,32)
    except Exception as e:
        report["failures"].append(f"required inputs or inventory: {type(e).__name__}: {e}")
        print(report["failures"][-1],flush=True)
    run("figures",figures)
    run("code_and_README",static_checks)
    report["n_failures"] = len(report["failures"])
    report["elapsed_seconds"] = perf_counter()-started
    report["status"] = "FAIL" if report["failures"] else "PASS"
    OUTPUT.write_text(json.dumps(report,indent=2,allow_nan=False,default=lambda v:v.item()),encoding="utf8")
    print(f"C3 {report['status']} ({report['n_failures']} failures)")
    return int(bool(report["failures"]))


if __name__=="__main__":
    sys.exit(main())
