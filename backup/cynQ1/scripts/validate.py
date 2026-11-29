"""Independent held-out observation and synthetic-pulse checks for the Q1 detector and local-only repair.

The surface file checks cover the published rank-fusion output. Published repair and pulse
tests are run by robustness/Q1/notes_review/validate_published_rank.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d

from reconstruct import detect, evaluate_surface, repair

PROJECT = Path(__file__).resolve().parents[1]
SEED = 20261126
CENTRES = (0.2, 0.5, 0.8)
RADIUS = 16
EDGE = 4
OBSERVED_CEILING = 65535


def window_bounds(array, fraction):
    centre = round((len(array) - 1) * fraction)
    return slice(centre - RADIUS, centre + RADIUS + 1)


def interior(shape):
    region = np.zeros(shape, dtype=bool)
    region[EDGE:-EDGE, EDGE:-EDGE] = True
    return region


def choose_sites(valid, rng, count=64):
    """Draw separated test centres without using signal magnitude or residual."""
    sites = np.argwhere(valid & interior(valid.shape))
    rng.shuffle(sites)
    blocked = np.zeros(valid.shape, dtype=bool)
    chosen = []
    for row, col in sites:
        if not blocked[row, col]:
            chosen.append((row, col))
            blocked[row - 2:row + 3, col - 4:col + 5] = True
            if len(chosen) == count:
                break
    if len(chosen) != count:
        raise ValueError("Could not draw the predeclared number of test sites")
    return np.asarray(chosen)


def make_masks(raw, valid, rng):
    sites = choose_sites(valid, rng)
    mask = np.zeros(raw.shape, dtype=bool)
    mask[tuple(sites.T)] = True
    yield "single_node", mask

    # A rectangle is held out in full. Only valid original values are scored.
    mask = np.zeros(raw.shape, dtype=bool)
    centres = choose_sites(valid, rng, count=12)
    for row, col in centres:
        mask[row-1:row+2, col-2:col+3] = True
    yield "rectangle_3x5", mask

    mask = np.zeros(raw.shape, dtype=bool)
    mask[rng.integers(EDGE, len(raw) - EDGE), :] = True
    yield "full_frame", mask


def structures(raw, valid, region):
    signal = np.where(valid, raw, np.nan)
    columns = raw.shape[1]
    neighbours = [signal[:, 2 + k: columns - 2 + k] for k in (-2, -1, 1, 2)]
    contrast = signal[:, 2:-2] - np.maximum.reduce(neighbours)
    positive = contrast[np.isfinite(contrast) & (contrast > 0)]
    peaks = np.zeros(raw.shape, dtype=bool)
    if len(positive):
        peaks[:, 2:-2] = contrast >= np.quantile(positive, .95)
    near = maximum_filter1d(peaks, size=3, axis=1)
    persistent = np.zeros(raw.shape, dtype=bool)
    persistent[1:-1] = peaks[1:-1] & near[:-2] & near[2:]

    level = np.nanmedian(signal, axis=1)
    delta = np.abs(np.diff(level, prepend=np.nan))
    row_candidates = np.flatnonzero(region.any(axis=1) & np.isfinite(delta))
    rows = row_candidates[np.argsort(delta[row_candidates])[-int(np.ceil(.10 * len(row_candidates))):]]
    jumps = np.zeros(raw.shape, dtype=bool)
    jumps[rows, :] = True
    return persistent & valid & region, jumps & valid & region


def compare_repair(raw, valid, time, wavelength, base, rng, records, vectors):
    eligible = valid & (raw < OBSERVED_CEILING)
    for pattern, mask in make_masks(raw, eligible, rng):
        observed = raw.copy()
        observed[mask] = np.nan
        target = mask & eligible
        for method, baseline in (("two_axis", False), ("baseline", True)):
            out = repair(time, wavelength, observed, mask | ~valid, baseline=baseline)
            errors = np.asarray(out, dtype='float64')[target] - raw[target]
            if not np.isfinite(errors).all():
                raise ValueError(f"Nonfinite repair at held-out site: {base} {pattern} {method}")
            vectors.setdefault((pattern, method), []).append(errors)
            records.append(dict(**base, pattern=pattern, method=method, n=len(errors),
                                mae=float(np.mean(np.abs(errors))), rmse=float(np.sqrt(np.mean(errors**2))),
                                median_ae=float(np.median(np.abs(errors)))))


def safe_ratio(n, d):
    return n / d if d else None


def compare_thinned_grid(raw, valid, time, wavelength, base, records):
    """Assess the actual continuous evaluator on a coarser grid with held-out knots."""
    region = valid & interior(raw.shape) & (raw < OBSERVED_CEILING)
    row, col = np.indices(raw.shape)
    for pattern, stride_t, stride_w in (("time",2,1), ("wavelength",1,2), ("both_axes",2,2)):
        ts, ws = time[::stride_t], wavelength[::stride_w]
        values = raw[::stride_t,::stride_w].copy()
        bad = ~np.isfinite(values) | (values < 0)
        if bad.any():
            values = repair(ts, ws, values, bad)
        test = region.copy()
        if stride_t == 2:
            test &= (row % 2 == 1) & (row < (len(ts)-1)*2)
        if stride_w == 2:
            test &= (col % 2 == 1) & (col < (len(ws)-1)*2)
        rr, cc = np.where(test)
        error = evaluate_surface(ts,ws,values,time[rr],wavelength[cc])-raw[test]
        records.append(dict(**base, pattern=pattern, n=len(error), mae=float(np.abs(error).mean()),
                            rmse=float(np.sqrt(np.mean(error**2)))))


def add_detection_metrics(row):
    row['recall'] = safe_ratio(row['hits'], row['pulses'])
    row['recall_positive'] = safe_ratio(row['hits_positive'], row['positive'])
    row['recall_negative'] = safe_ratio(row['hits_negative'], row['negative'])
    row['incremental_precision'] = safe_ratio(row['new_hit'], row['new_flags'])
    return row


def compare_detection(raw, valid, time, wavelength, base, rng, threshold, records, structure_records):
    region = interior(raw.shape) & valid
    persistent, jumps = structures(raw, valid, region)
    sites = choose_sites(valid & (raw < OBSERVED_CEILING), rng)
    rr, cc = sites.T
    signs = np.repeat([1, -1], len(sites) // 2)
    rng.shuffle(signs)
    lo, hi = np.quantile(raw[valid], [.05, .95])
    versions = {}
    for level in (.02, .10):
        amp = float((hi - lo) * level)
        if amp <= 0:
            raise ValueError(f"Zero pulse amplitude: {base}")
        values = raw[rr, cc] + signs * amp
        include = (values >= 0) & (values < OBSERVED_CEILING)
        injected = raw.copy()
        injected[rr[include], cc[include]] = values[include]
        perturb = np.zeros(raw.shape, dtype=np.int8)
        perturb[rr[include], cc[include]] = signs[include]
        versions[level] = (injected, perturb, amp)

    for method, baseline, factor in (("baseline", True, 1.0), ("two_axis", False, .8),
                                      ("two_axis", False, 1.0), ("two_axis", False, 1.2)):
        kval = threshold * factor
        clean_flags = detect(raw, threshold=kval, baseline=baseline) != 0
        structure_records.append(dict(**base, method=method, factor=factor, threshold=kval,
                                      region_nodes=int(region.sum()), flags=int((region & clean_flags).sum()),
                                      peak_nodes=int(persistent.sum()), peak_flags=int((persistent & clean_flags).sum()),
                                      jump_nodes=int(jumps.sum()), jump_flags=int((jumps & clean_flags).sum())))
        for level, (injected, truth, amp) in versions.items():
            altered = detect(injected, threshold=kval, baseline=baseline) != 0
            new = altered & ~clean_flags & region
            positive, negative = truth > 0, truth < 0
            target = positive | negative
            pos_hit = int((positive & altered).sum())
            neg_hit = int((negative & altered).sum())
            row = dict(**base, method=method, factor=factor, threshold=kval, amplitude_fraction=level,
                       amplitude=amp, positive=int(positive.sum()), negative=int(negative.sum()),
                       pulses=int(target.sum()), hits=pos_hit+neg_hit, hits_positive=pos_hit, hits_negative=neg_hit,
                       new_flags=int(new.sum()), new_hit=int((new & target).sum()),
                       flagged_before=int((target & clean_flags).sum()))
            if factor == 1:
                # This end-to-end error includes both missed detections and repairs.
                out = repair(time, wavelength, injected, altered, baseline=baseline)
                error = np.asarray(out, dtype='float64')[target] - raw[target]
                row['end_to_end_abs_err_sum'] = float(np.abs(error).sum())
                row['uncorrected_abs_err_sum'] = float(np.abs(injected[target] - raw[target]).sum())
            records.append(add_detection_metrics(row))


def audit_surface(index, original):
    file = PROJECT / 'data' / f'surface{index:02}.npz'
    with np.load(file) as z:
        t, wavelength, grid, mask = (z[key] for key in ('t','wavelength','intensity','mask'))
        rank_used = z['rank_used_at_flags'].astype(bool)
        local = z['local_at_flags'].astype(float)
        bounded = z['rank_bounded_at_flags']
        lower,upper = z['rank_lower_at_flags'],z['rank_upper_at_flags']
        merged=grid[mask].astype(float)
        expected=local.copy()
        expected[rank_used]=np.clip((local[rank_used]+bounded[rank_used])/2,lower[rank_used],upper[rank_used])
        if not np.array_equal(expected.astype(grid.dtype),grid[mask]):
            raise ValueError("Published nodes do not match saved local/rank component values")
        ceiling = z['ceiling']
    measured = original['intensity']
    if grid.shape != measured.shape:
        raise ValueError("Surface and original shape disagree")
    valid = ~mask.astype(bool)
    exact_diff = np.abs(grid[valid].astype('float64') - measured[valid].astype('float64'))
    rng = np.random.default_rng([SEED, index, 2])
    ii = rng.integers(0, len(t)-1, 2048)
    jj = rng.integers(0, len(wavelength)-1, 2048)
    u, v = rng.random(len(ii)), rng.random(len(jj))
    tq = (1-u)*t[ii] + u*t[ii+1]
    wq = (1-v)*wavelength[jj] + v*wavelength[jj+1]
    query = evaluate_surface(t, wavelength, grid, tq, wq)
    corners = np.stack([grid[ii,jj],grid[ii+1,jj],grid[ii,jj+1],grid[ii+1,jj+1]])
    distance_outside_hull = np.maximum.reduce([np.min(corners,axis=0)-query,
                                                 query-np.max(corners,axis=0), np.zeros(len(ii))])
    ii2 = np.r_[ii,0,0,len(t)-1,len(t)-1]
    jj2 = np.r_[jj,0,len(wavelength)-1,0,len(wavelength)-1]
    nodal_err = np.abs(evaluate_surface(t, wavelength, grid, t[ii2], wavelength[jj2])-grid[ii2,jj2])
    return dict(heat=index, nodes=grid.size, flagged=int((~valid).sum()), all_finite=bool(np.isfinite(grid).all()),
                published_rank_used=int(rank_used.sum()), published_local_fallback=int((~rank_used).sum()),
                published_fusion_formula_residual=float(np.max(np.abs(expected-merged),initial=0.)),
                ceiling_changed=int(np.count_nonzero(measured[ceiling]!=grid[ceiling])),
                retained_node_max_change=float(exact_diff.max()), n_interior_queries=len(ii),
                interior_max_overshoot=float(distance_outside_hull.max()), nodal_max_residual=float(nodal_err.max()))


def aggregate_repair(vectors):
    summary = []
    for (pattern, method), parts in vectors.items():
        err = np.concatenate(parts)
        summary.append(dict(pattern=pattern, method=method, n=len(err), mae=float(np.abs(err).mean()),
                            rmse=float(np.sqrt((err**2).mean())), median_ae=float(np.median(np.abs(err)))))
    return summary


def aggregate_detection(frame):
    counts = ('pulses','hits','positive','negative','hits_positive','hits_negative','new_flags','new_hit','flagged_before')
    summary = []
    for (method, factor, level), group in frame.groupby(['method','factor','amplitude_fraction']):
        row = dict(method=method, factor=float(factor), amplitude_fraction=float(level))
        row.update({k: int(group[k].sum()) for k in counts})
        if factor == 1:
            row['end_to_end_mae'] = float(group.end_to_end_abs_err_sum.sum() / row['pulses'])
            row['uncorrected_mae'] = float(group.uncorrected_abs_err_sum.sum() / row['pulses'])
        summary.append(add_detection_metrics(row))
    return summary


def aggregate_structure(frame):
    counts = ('region_nodes','flags','peak_nodes','peak_flags','jump_nodes','jump_flags')
    summary = []
    for (method, factor), group in frame.groupby(['method','factor']):
        row = dict(method=method, factor=float(factor))
        row.update({k:int(group[k].sum()) for k in counts})
        row.update(flag_rate=safe_ratio(row['flags'],row['region_nodes']),
                   peak_flag_rate=safe_ratio(row['peak_flags'],row['peak_nodes']),
                   jump_flag_rate=safe_ratio(row['jump_flags'],row['jump_nodes']))
        summary.append(row)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threshold', type=float, default=6.0, help='The frozen threshold of reconstruct.py')
    args = parser.parse_args()
    outdir = PROJECT / 'results'
    outdir.mkdir(exist_ok=True)
    repairs, detections, structures_rows, thinned, surfaces, errors_all = [], [], [], [], [], {}
    for heat in range(1, 11):
        with np.load(PROJECT / 'data' / f'heat{heat:02}.npz') as z:
            t, wavelength, intensity = (z[k] for k in ('t','wavelength','intensity'))
        for idx, fraction in enumerate(CENTRES):
            sl = window_bounds(t, fraction)
            raw = np.asarray(intensity[sl], dtype='float64')
            valid = np.isfinite(raw) & (raw>=0)
            base = dict(heat=heat, window=idx+1, start_s=float(t[sl.start]), end_s=float(t[sl.stop-1]))
            rng_r = np.random.default_rng([SEED, heat, idx, 0])
            rng_d = np.random.default_rng([SEED, heat, idx, 1])
            compare_repair(raw, valid, t[sl], wavelength, base, rng_r, repairs, errors_all)
            compare_detection(raw, valid, t[sl], wavelength, base, rng_d, args.threshold, detections, structures_rows)
            compare_thinned_grid(raw, valid, t[sl], wavelength, base, thinned)
        print(f'Validated attachment {heat:02}', flush=True)
    for heat in range(1, 11):
        with np.load(PROJECT / 'data' / f'heat{heat:02}.npz') as z:
            surfaces.append(audit_surface(heat, z))
    typed_frames = [('repair',repairs),('detection',detections),('structure',structures_rows),
                    ('surface',surfaces),('thinned_grid',thinned)]
    frames = {}
    for name, rows in typed_frames:
        frames[name] = pd.DataFrame(rows)
        if name in ('detection','repair'):
            frames[name]['repair_scope']=np.where(frames[name]['method']=='baseline','wavelength_baseline','local_only')
        frames[name].to_csv(outdir/f'validation_{name}.csv',index=False,encoding='utf-8-sig')
    script = Path(__file__).with_name('reconstruct.py')
    rank_script=Path(__file__).with_name('rank_repair.py')
    info = dict(tested_claim="Offline spike detection, local-only repair comparators and published surface checks",
                method_labels={"two_axis":"two-axis detector and local-only repair; excludes rank fusion",
                               "baseline":"wavelength-only detector and wavelength linear repair",
                               "whole_surface":"current published surface, including bounded rank fusion",
                               "published_rank_confirmation":"robustness/Q1/notes_review/published_rank_holdout_summary.csv",
                               "published_end_to_end":"robustness/Q1/notes_review/published_rank_pulse_summary.csv"},
                setting=dict(seed=SEED,centres=CENTRES,frames_per_window=2*RADIUS+1,
                             threshold=args.threshold,relative_thresholds=[.8,1.,1.2],
                             reference_exclusive_ceiling=OBSERVED_CEILING),
                sources=["data/heat01.npz ... heat10.npz","data/surface01.npz ... surface10.npz",
                         "scripts/reconstruct.py","scripts/validate.py","robustness/Q1/validation_design.md",
                         "results/validation_repair.csv","results/validation_detection.csv",
                         "results/validation_structure.csv","results/validation_surface.csv","results/validation_thinned_grid.csv"],
                reconstruction_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
                rank_repair_sha256=hashlib.sha256(rank_script.read_bytes()).hexdigest(),
                repair=aggregate_repair(errors_all),
                detection=aggregate_detection(frames['detection']),
                structural_retention=aggregate_structure(frames['structure']),
                thinned_grid=[dict(pattern=pattern, n=int(g.n.sum()), mae=float(np.average(g.mae,weights=g.n)),
                                  rmse=float(np.sqrt(np.average(g.rmse**2,weights=g.n))))
                              for pattern,g in frames['thinned_grid'].groupby('pattern')],
                whole_surface=surfaces,
                status="CONDITIONAL",
                limitations=["Masked original observations provide repeatable references, with no calibrated physical ground truth.",
                             "Artificial amplitudes, durations and window locations define the scope of detection evidence.",
                             "Existing anomaly labels are unknown. Incremental precision covers only changes in marks caused by injections.",
                             "The independent check uses the observed wavelength-time domain and offline neighborhoods."])
    target = PROJECT / 'robustness' / 'Q1' / 'q1_robustness_summary.json'
    target.write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


if __name__ == '__main__':
    main()
