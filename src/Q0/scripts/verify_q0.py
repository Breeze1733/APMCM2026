"""Independent, read-only audit of the released Q0 bundle. Run with python -B."""
import sys
sys.dont_write_bytecode = True

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]
RESULTS = PACKAGE / "results"
CACHE = ROOT / ".cache/q0"
sys.path.insert(0, str(ROOT / "src/Q1/scripts"))
from timebase_q0 import prepare_segments, physical_clock, read_for_preprocessing, read_segments
from align_q0 import CONFIG, blind_align, cow, dtw, inverse, p0_clock_with_audit
from benchmark_q0 import Case
from features_q0 import BlindQueryInput, FullQueryInput
from io_q0 import Heat
from templates_q0 import build

HEATS = set(range(1, 11))
DENSE = HEATS - {5}
SIZES = (1479, 1311, 1413, 1420, 752, 1343, 1435, 1373, 1459, 1461)
BLIND = ("B0_RowLinear", "P2a_COW_Pure", "P2a_COW_Anchored", "P1_Blind", "P2b_Blind")
CHANNELS = ("co2", "co", "r_na_tot", "r_k_tot")
METHODS = set(BLIND) | {"Gas_DTW", "Opt_DTW", "P0_IVS_Clock", "O2_Template_Inv",
                        "O2_Only_DTW", "P1_SC_WMDTW", "Symmetric_DTW", "P2b_Full"}
RMSES = ("rmse_abs", "rmse_elapsed", "rmse_rel")
FIGURES = (
    "fig_q0_01_all10_missingness_and_templates", "fig_q0_02_att5_warping_paths_and_gap_heatmap",
    "fig_q0_03_blind_deletion_4mode_benchmark", "fig_q0_04_slope_distortion_and_p0_failure_boundary",
    "fig_q0_05_cross_modal_corroboration_and_landmarks", "fig_q0_06_att5_att6_zoomed_burst_diagnostics",
)


def document(path):
    return json.loads(path.read_bytes())


def rows(name):
    with (RESULTS / f"q0_{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_value(value):
    """Preserve a failed non-finite measurement as text in strict JSON."""
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


class Audit:
    def __init__(self):
        self.checks = []

    def check(self, name, passed, threshold, **measured):
        status = "INFO" if passed is None else ("PASS" if passed else "FAIL")
        self.checks.append(dict(check=name, status=status, threshold=threshold, measured=measured))

    def run(self, name, function, *args):
        try:
            return function(self, *args)
        except Exception as exc:
            self.check(name + ".execution", False, "all required evidence readable and valid",
                       error=f"{type(exc).__name__}: {str(exc).replace(str(ROOT), '.')}")


def protected_snapshot():
    return {
        path.relative_to(ROOT).as_posix(): digest(path)
        for directory in ("Data", "src/Q1", "src/Q2")
        for path in sorted((ROOT / directory).rglob("*"))
        if path.is_file()
    }


def hygiene(audit, stage, before=None):
    current = protected_snapshot()
    changed = [] if before is None else [
        path for path in sorted(before.keys() | current.keys())
        if before.get(path) != current.get(path)
    ]
    audit.check("protected_paths." + stage, bool(current) and not changed,
                "Readable inputs with unchanged SHA-256 digests during verification",
                entries=len(current), changed=changed)
    return current


def provenance(audit, hand, summary, manifest):
    q1 = document(ROOT / "src/Q1/results/q1_q3_handoff.json")["targets"]
    targets = {r["att_idx"]: r for r in q1}
    files = sorted((ROOT / "Data").glob("Attachment *.xlsb"))
    ids = [int(re.fullmatch(r"Attachment (\d+)\..+\.xlsb", p.name)[1]) for p in files]
    hashes = {}
    audit.check("raw.inventory", len(files) == len(q1) == 10 and set(ids) == set(targets) == HEATS,
                "10 unique attachment IDs 1..10", files=len(files), ids=sorted(ids))
    for i, path in zip(ids, files):
        h = str(i)
        hashes[h] = {"raw": digest(path), "Q1": targets[i]["source_sha256"],
                     "Q0_handoff": hand["heats"][h]["sha256"], "summary": summary["source_hashes"][h],
                     "manifest": manifest["source_hashes"][h]}
    audit.check("raw.sha256", len(hashes) == 10 and all(len(set(v.values())) == 1 for v in hashes.values()),
                "all 10 digests identical across all sources", by_heat=hashes)
    heats = {}
    for i, path in zip(ids, files):
        raw = read_for_preprocessing(path)
        segments = prepare_segments(raw)
        for expected, released in zip(segments, read_segments(raw), strict=True):
            for field in fields(expected):
                if field.name != "clock":
                    np.testing.assert_array_equal(getattr(released, field.name), getattr(expected, field.name))
            for field in fields(expected.clock):
                np.testing.assert_array_equal(getattr(released.clock, field.name), getattr(expected.clock, field.name))
        s = segments[0]
        r = s.row_id
        exclusion = [dict(segment=v.segment_id, first=int(v.row_id[0]), last=int(v.row_id[-1]),
                          break_increment_m3=v.break_increment) for v in segments[1:]]
        h = hand["heats"][str(i)]
        valid = (raw.att_idx == i and raw.heat_no == h["heat_no"] == targets[i]["heat_no"]
                 and np.array_equal(r, np.flatnonzero(raw.segment_id == 0))
                 and np.array_equal(r, np.arange(SIZES[i-1])) and h["seg0"] == [0, len(r)-1]
                 and h["excluded"] == exclusion and len(raw.sequence) == sum(len(v.row_id) for v in segments))
        audit.check(f"segmentation.heat_{i}", valid, {"seg0_rows": SIZES[i-1], "exclusions": h["excluded"]},
                    seg0_rows=len(r), raw_rows=len(raw.sequence), seg0=[int(r[0]), int(r[-1])],
                    excluded_rows=len(raw.sequence)-len(r), excluded=exclusion)
        def band(low, high):
            mask = (raw.wavelengths >= low) & (raw.wavelengths <= high)
            return raw.intensity[r][:, mask].mean(axis=1, dtype=float)
        brightness = np.maximum(1., band(400, 950))
        blind = BlindQueryInput(s.co2, s.co, band(585, 593)/brightness, band(763, 773)/brightness)
        heats[i] = Heat(i, raw.heat_no, targets[i]["group"], s.t_phys, s.t_nominal,
                        FullQueryInput(blind, s.cum_o2), {})
    return heats


def train_ids(row):
    return tuple(int(x) for x in row["training_ids"].split("|")) if row["training_ids"] else ()


def group_key(row):
    return tuple(row[k] for k in ("truth_kind", "suite", "pattern", "method"))


def lineage(audit, table, endpoint, entries):
    for name, data in (("benchmark", table), ("endpoint_loss", endpoint)):
        folds = defaultdict(list)
        errors = []
        counts = Counter(r["row_kind"] for r in data)
        for r in data:
            if r["row_kind"] == "replicate":
                h = int(r["heat"])
                ids = train_ids(r)
                folds[group_key(r)].append((h, ids))
                if (set(ids) != DENSE-{h} or len(ids) != len(set(ids))
                        or list(ids) != entries[r["case_id"]]["training_ids"]):
                    errors.append([r["case_id"], r["method"]])
        for n, r in enumerate(data):
            if r["row_kind"] == "replicate":
                continue
            group = folds[group_key(r)]
            if r["row_kind"] == "heat_mean":
                group = [(h, ids) for h, ids in group if h == int(r["heat"])]
            if (r["row_kind"] not in ("heat_mean", "heat_balanced_mean") or not group
                    or any(h in ids or 5 in ids or not ids for h, ids in group)
                    or (r["training_ids"] and any(set(train_ids(r)) != set(ids) for _, ids in group))):
                errors.append([n+2, r["method"]])
        audit.check(f"training.{name}", bool(data) and not errors, "0 leaking or untraceable rows",
                    rows=len(data), by_kind=counts, aggregate_rows_traced=len(data)-counts["replicate"],
                    violations=errors)
    audit.check("training.endpoint_subset", endpoint == [r for r in table if r["pattern"].startswith("endpoint_loss_")],
                "exact row equality with benchmark subset", endpoint_rows=len(endpoint))
    bad = []
    declared = 0
    for key, d in entries.items():
        if "training_ids" in d:
            h = int(key.split("_")[0][1:])
            ids = d["training_ids"]
            declared += 1
            if not ids or len(ids) != len(set(ids)) or not set(ids) <= DENSE-{h}:
                bad.append(key)
    audit.check("training.manifest", declared > 0 and not bad, "all declared templates exclude target and Att 5",
                templates_checked=declared, violations=bad)


def blind_tests(audit, heats, entries, z):
    rng = np.random.default_rng(85127)
    keys = ["h5_observed", "h1_att5_rhythm_realistic_0", "h6_contiguous_blackout_plateau_0",
            "h9_stage_uneven_sparse_forward_2026"]
    for key in keys:
        d = entries[key]
        h = heats[int(key.split("_")[0][1:])]
        ids = tuple(sorted(DENSE-{h.id}))
        tpl = build(heats, ids)
        keep = z[key+"_keep"] if "case" in d else np.arange(len(h.t_phys))
        clean = BlindQueryInput(*(getattr(h.raw.blind, f)[keep].copy() for f in CHANNELS))
        fits, _ = blind_align(clean, tpl)
        exported = dict(zip(d["method_order"], z[key+"_paths"], strict=True))
        delta = {m: float(np.max(abs(fits[m].path-exported[m]))) for m in BLIND}
        schema = [f.name for f in fields(clean)]
        status = {m: fits[m].status for m in BLIND}
        ok = (tuple(schema) == CHANNELS and np.array_equal(clean.index, np.arange(len(keep)))
              and all(s == "ok" for s in status.values()) and all(e <= 1e-9 for e in delta.values()))
        audit.check("oxygen_removal."+key, ok, "four retained channels, fresh indices, max difference <= 1e-9 s",
                    fields=schema, retained=len(keep), training_ids=ids, fit_status=status, max_error_s=delta)
        if "case" not in d:
            continue
        deleted = np.setdiff1d(np.arange(len(h.t_phys)), keep)
        poisoned = []
        for f in CHANNELS:
            values = getattr(h.raw.blind, f).copy()
            values[deleted] = rng.choice([-1., 1.], len(deleted))*rng.uniform(1e6, 1e9, len(deleted))
            poisoned.append(values)
        changed = replace(h, raw=FullQueryInput(BlindQueryInput(*poisoned), h.raw.cum_o2))
        # Exercise the actual evaluator-to-estimator boundary after poisoning the parent heat.
        query = Case(changed, 0, d["case"], d["rep"], keep, d["sensor"]).query().blind
        other, _ = blind_align(query, tpl)
        delta = {m: float(np.max(abs(other[m].path-fit.path))) for m, fit in fits.items()}
        same = all(np.array_equal(getattr(query, f), getattr(clean, f)) for f in CHANNELS)
        audit.check("deleted_perturbation."+key, len(deleted) > 0 and same and all(v == 0. for v in delta.values()),
                    "all retained channels identical and every blind path changes by exactly 0.0 s",
                    retained=len(keep), deleted=len(deleted), changed_scalars=4*len(deleted),
                    retained_identical=same, max_change_s=delta)


def event_counts(path, truth, injected):
    """Match above-threshold retained edges by midpoint distance in the evaluator clock."""
    mid = (truth[1:]+truth[:-1])/2
    candidates = np.flatnonzero(np.diff(path)-0.5 >= 4.)
    distances = abs(mid[candidates, None]-mid[injected])
    a, b = np.nonzero(distances <= 2.)
    used_a, used_b = set(), set()
    for i, j in sorted(zip(a, b), key=lambda pair: distances[pair]):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
    tp = len(used_a)
    fp, fn = len(candidates)-tp, len(injected)-tp
    return (tp, fp, fn, 2*tp/(2*tp+fp+fn) if tp+fp+fn else 1.)


def rmse_values(path, truth):
    error2 = np.square(path-truth)
    span = np.ptp(truth)
    elapsed_mse = np.dot(np.diff(truth), (error2[:-1]+error2[1:])/2)/span
    relative = (path-path[0])/np.ptp(path)*span - (truth-truth[0])
    return np.sqrt([error2.mean(), elapsed_mse, np.mean(relative**2)])


def window_metrics(truth, path, width):
    boundaries = truth[0]+width*np.arange(int(np.floor((truth[-1]-truth[0])/width))+1)
    left = truth.searchsorted(boundaries[:-1], side="right")-1
    right = truth.searchsorted(boundaries[1:])
    supported = truth[right]-truth[left] <= 2*width
    slopes = np.diff(np.interp(boundaries, truth, path))/width
    low = supported & (slopes < .25)
    transitions = np.flatnonzero(np.diff(np.r_[False, low, False]))
    longest = max(transitions[1::2]-transitions[::2], default=0)*width
    valid = slopes[supported]
    if not len(valid):
        return dict(unsupported=len(slopes), under=None, over=None, log50=None, log95=None, longest_s=None)
    q50, q95 = np.quantile(abs(np.log(np.maximum(1e-9, valid))), [.5, .95])
    return dict(unsupported=len(slopes)-len(valid), under=(valid < .25).mean(), over=(valid > 4).mean(),
                log50=q50, log95=q95, longest_s=longest)


class Comparisons:
    """Accumulate exact denominators, maximum error and localized discrepancies."""
    def __init__(self):
        self.count = self.missing = 0
        self.maximum = 0.
        self.errors = []

    def compare(self, key, actual, expected, tolerance):
        self.count += 1
        if expected in (None, "") or actual is None:
            if actual is None and expected in (None, ""):
                self.missing += 1
                return
        else:
            diff = abs(actual-float(expected))
            if np.isfinite(diff):
                self.maximum = max(self.maximum, float(diff))
                if diff < tolerance:
                    return
        self.errors.append(dict(id=key, computed=actual, reported=expected))

    def report(self, audit, name, threshold):
        audit.check(name, self.count > self.missing and not self.errors, threshold, comparisons=self.count,
                    jointly_unavailable=self.missing, max_absolute_difference=self.maximum,
                    mismatches=len(self.errors), examples=self.errors[:20])


def labels_for(key, d, heats, z):
    h = d["heat"]
    keep, truth = z[key+"_keep"], z[key+"_truth"]
    # Synthetic generator acquisition is 2 Hz, analytic alias counterexamples are 0.5 Hz.
    parent = heats[h].t_phys if h in HEATS else np.arange(keep[-1]+1)*(.5 if h < 200 else 2.)
    removed = np.flatnonzero(np.diff(keep) > 1)
    exposure = parent[keep[removed+1]]-parent[keep[removed]+1]
    labels = np.column_stack((keep[removed], keep[removed+1], exposure))
    ok = (keep.dtype.kind in "iu" and np.all(np.diff(keep) > 0) and np.min(keep) >= 0
          and np.array_equal(truth, parent[keep]) and np.array_equal(labels, z[key+"_inj"]))
    return truth, removed[exposure >= 4.], ok


def score_audit(audit, heats, entries, z, table):
    index = {(r["case_id"], r["method"]): r for r in table if r["row_kind"] == "replicate"}
    cases = {k: d for k, d in entries.items() if "case" in d}
    expected = {(k, m) for k in cases for m in METHODS}
    count = sum(r["row_kind"] == "replicate" for r in table)
    audit.check("scores.coverage", count == len(index) and set(index) == expected,
                "one replicate row per case and method", rows=count, cases=len(cases),
                missing=len(expected-index.keys()), unexpected=len(index.keys()-expected))
    rmse, slopes, events, endpoints = Comparisons(), Comparisons(), Comparisons(), Comparisons()
    heat_values = defaultdict(list)
    labels_bad, event_totals = [], defaultdict(lambda: np.zeros(3, dtype=int))
    absent = 0
    for k, d in cases.items():
        t, injected, ok = labels_for(k, d, heats, z)
        if not ok:
            labels_bad.append(k)
        pre = {a[4:]: z[k+"_"+a] for a in d["arrays"] if a.startswith("pre_")}
        for m, p in zip(d["method_order"], z[k+"_paths"], strict=True):
            r = index[k, m]
            label = k+"/"+m
            h = d["heat"]
            parent_end = heats[h].t_phys[-1] if h in HEATS else t[-1]
            for metric, v in (("observed_start_s", t[0]), ("observed_end_s", t[-1]), ("parent_end_s", parent_end)):
                endpoints.compare(label+"/"+metric, v, r[metric], 1e-6)
            defined = np.isfinite(p).all()
            for metric, v in (("start_error_s", p[0]-t[0]), ("end_error_s", p[-1]-t[-1]),
                              ("span_error_s", np.ptp(p)-(t[-1]-t[0]))):
                endpoints.compare(label+"/"+metric, v if defined else None, r[metric], 1e-6)
            if not defined:
                absent += 1
                for metric in RMSES:
                    rmse.compare(label+"/"+metric, None, r[metric], 1e-6)
                continue
            values = rmse_values(p, t)
            heat_values[group_key(r), r["heat"]].append(values)
            for metric, v in zip(RMSES, values):
                rmse.compare(label+"/"+metric, v, r[metric], 1e-6)
            result = event_counts(p, t, injected)
            event_totals[r["suite"]] += result[:3]
            for metric, v in zip(("tp", "fp", "fn", "f1"), result):
                events.compare(label+"/"+metric, v, r["inj4_"+metric], 1e-8)
            for w in (5, 10, 20):
                post = window_metrics(t, p, w)
                before = window_metrics(t, pre[m], w) if m in pre else post
                for prefix, measured in (("", post), ("pre_", before)):
                    for metric, v in measured.items():
                        name = f"{prefix}w{w}_{metric}"
                        slopes.compare(label+"/"+name, v, r[name], 1e-6)
    audit.check("scores.truth_and_injected_labels", not labels_bad, "exact retained times and injected labels",
                cases=len(cases), violations=labels_bad)
    rmse.report(audit, "scores.replicate_RMSE", "absolute, elapsed-weighted and relative differences < 1e-6 s")
    endpoints.report(audit, "scores.declared_endpoints", "observed and parent times and signed endpoint/span errors within 1e-6 s")
    means = {k: np.mean(v, axis=0) for k, v in heat_values.items()}
    balanced = defaultdict(list)
    for (group, _), v in means.items():
        balanced[group].append(v)
    aggregate = Comparisons()
    for r in table:
        g = group_key(r)
        if r["row_kind"] == "replicate":
            continue
        v = (means.get((g, r["heat"])) if r["row_kind"] == "heat_mean"
             else np.mean(balanced[g], axis=0) if balanced[g] else None)
        for j, metric in enumerate(RMSES):
            aggregate.compare([r["row_kind"], g, r["heat"], metric], None if v is None else v[j], r[metric], 1e-6)
    aggregate.report(audit, "scores.aggregate_RMSE", "within-heat means then equal heat weights, differences < 1e-6 s")
    events.report(audit, "scores.injected_events", "missing duration >= 4 s, midpoint tolerance <= 2 s, F1 difference < 1e-8")
    audit.check("scores.event_counts", None, "pooled counts across finite replicate predictions",
                by_suite={k: dict(zip(("TP", "FP", "FN"), v)) for k, v in event_totals.items()},
                unavailable_predictions=absent)
    slopes.report(audit, "scores.physical_window_slopes", "5/10/20 s pre/post window statistics, difference < 1e-6")


def geometry(audit, heats, entries, z, table, hand, summary):
    statuses = {(r["case_id"], r["method"]): r["status"] for r in table if r["row_kind"] == "replicate"}
    fine_status = {(r["case_id"]+"_grid05", r["method"]): r.get("status") for r in summary["grid_pairs"]}
    variants = {f"h{r['heat']}_template_{r['pool']}_{r['phase']}_{r['duration']}": r
                for r in summary["template_sensitivity"]}
    scales = {r["artifact"]: r for r in summary["preprocessing_sensitivity"]}
    observed = {f"h{i}_observed" for i in HEATS}
    cases = {r["case_id"] for r in table if r["row_kind"] == "replicate"}
    required = (cases | observed | set(variants) | set(scales)
                | {k+"_grid05" for k in cases} | {k+"_0_grid05" for k in observed})
    named = {d["exact_array_key"] if "exact_array_key" in d else k+"_"+a
             for k, d in entries.items() for a in d.get("arrays", ["paths"])}
    audit.check("paths.inventory", required == set(entries) and named == set(z.files) and len(z.files) == len(named),
                "all expected manifest families and NPZ arrays, no orphan keys", entries=len(entries),
                npz_arrays=len(z.files), missing_entries=sorted(required-entries.keys()),
                unexpected_entries=sorted(entries.keys()-required), missing_arrays=sorted(named-set(z.files)),
                unexpected_arrays=sorted(set(z.files)-named))
    counts, absent, invalid, reversed_final, reversed_pre, endpoints = Counter(), [], [], [], [], []
    bounds = Comparisons()
    bad_sources, bad_configs = [], []
    nan_count = inf_count = 0
    max_endpoint = 0.
    for key, d in entries.items():
        h = int(key.split("_")[0][1:])
        base = d.get("evaluator_entry", key)
        if key in scales:
            base = key.rsplit("_", 2)[0]
            if base.endswith("_observed_0"):
                base = base[:-2]
        if key in variants:
            base = f"h{h}_observed"
        origin = entries[base]
        ids = d.get("training_ids", origin.get("training_ids"))
        duration = variants[key]["duration"] if key in variants else "t_phys"
        expected_end = np.median([getattr(heats[i], duration)[-1] for i in ids])
        if (not ids or not set(ids) <= DENSE-{h}
                or (key in variants and (variants[key]["ids"] != ids or abs(variants[key]["T_ref"]-expected_end)>1e-9))
                or (key not in variants and set(ids) != DENSE-{h})):
            bad_configs.append(key)
        t = z[base+"_truth"]
        signal_key = "_raw_signals" if base in observed else "_signals"
        if key in observed:
            hr = heats[h]
            signals = np.column_stack([hr.raw.cum_o2, *(getattr(hr.raw.blind, f) for f in CHANNELS)])
            if not np.array_equal(z[key+signal_key], signals) or not np.array_equal(t, hr.t_phys):
                bad_sources.append(key)
            meta = hand["heats"][str(h)]
            for side in ("lo", "hi"):
                bracket = np.asarray(meta["p0_"+side])
                clock = physical_clock(hr.raw.cum_o2)
                err = np.max(abs(bracket-clock.bracket_time(side)))
                bounds.compare(key+"/"+side, err, 0, 1e-9)
                if not (np.isfinite(bracket).all() and np.all(np.diff(bracket) >= -1e-12)):
                    bad_sources.append(key+"/p0_"+side)
        names = d["method_order"]
        full_set = key not in scales and key not in variants
        expected_names = METHODS if full_set else set(BLIND) | {"Gas_DTW", "Opt_DTW"}
        if set(names) != expected_names or len(names) != len(expected_names):
            bad_configs.append(key+"/method_order")
        mat = z[d["exact_array_key"] if key in scales else key+"_paths"]
        checks = list(zip(names, mat, strict=True))
        checks.extend((a, z[key+"_"+a]) for a in d.get("arrays", []) if a.startswith("pre_"))
        p0_end = physical_clock(z[base+signal_key][:, 0]).time[-1] if "P0_IVS_Clock" in names else None
        for name, path in checks:
            label = key+"/"+name
            pre = name.startswith("pre_")
            counts["pre_projection" if pre else "final_slots"] += 1
            nans = int(np.isnan(path).sum())
            infs = int(np.isinf(path).sum())
            nan_count += nans
            inf_count += infs
            if path.shape != t.shape:
                invalid.append(label+"/shape")
                continue
            if nans or infs:
                status = fine_status.get((key, name)) if "evaluator_entry" in d else statuses.get((key, name))
                if nans == len(t) and status and status.startswith(("infeasible", "unresolved")):
                    absent.append(dict(entry=key, method=name, status=status, nan_values=nans))
                else:
                    invalid.append(label)
                continue
            counts["finite_pre" if pre else "finite_final"] += 1
            steps = np.diff(path)
            if np.min(steps) < -1e-12:
                (reversed_pre if pre else reversed_final).append(
                    dict(path=label, reversed_edges=int(np.sum(steps < -1e-12)), min_step_s=float(steps.min())))
            end = p0_end if name == "P0_IVS_Clock" else expected_end
            e = max(abs(path[0]), abs(path[-1]-end))
            max_endpoint = max(e, max_endpoint)
            if e > 1e-9:
                endpoints.append(dict(path=label, start=path[0], end=path[-1], expected_end=end))
            if key in observed and not pre:
                if not np.array_equal(path, hand["heats"][str(h)]["paths"][name]):
                    bad_sources.append(label+"/handoff")
    audit.check("paths.raw_and_handoff", not bad_sources and not bad_configs,
                "all intact signals, evaluator axes, handoff paths, methods and fold endpoints agree",
                intact_heats=len(observed), entries=len(entries), mismatches=bad_sources+bad_configs)
    bounds.report(audit, "paths.handoff_brackets", "all Q2 lower/upper bracket paths within 1e-9 s")
    audit.check("paths.literal_finiteness", nan_count == inf_count == 0, "0 NaN/Inf in every exported slot",
                **counts, nan_values=nan_count, inf_values=inf_count, declared_absences=absent,
                unexpected_invalid=invalid)
    audit.check("paths.usable_geometry", not invalid and not reversed_final and counts["finite_final"] > 0,
                "correct shape, finite values and diff >= -1e-12 s for all returned paths",
                **counts, declared_absences=len(absent), invalid=invalid, reversed_paths=reversed_final)
    audit.check("paths.pre_projection_monotonicity", not reversed_pre and counts["finite_pre"] > 0,
                "literal diff >= -1e-12 s applied to exported diagnostics before monotone projection",
                paths=counts["pre_projection"], reversed_paths=len(reversed_pre),
                reversed_edges=sum(v["reversed_edges"] for v in reversed_pre), examples=reversed_pre[:10])
    audit.check("paths.endpoints", not endpoints and not invalid and counts["finite_final"] > 0,
                "starts at 0, ends within 1e-9 s of retained P0 or median training endpoint on declared axis",
                tested=counts["finite_final"]+counts["finite_pre"], max_error_s=max_endpoint, violations=endpoints)


def grid_audit(audit, heats, entries, z, summary):
    data = summary["grid_pairs"]
    paired = {(r["case_id"], r["method"]): r for r in data}
    groups = defaultdict(lambda: defaultdict(list))
    measured = Comparisons()
    bad_flags = []
    counts = Counter()
    totals = Counter()
    by_method = defaultdict(Counter)
    def verdict(r, f):
        return bool(abs(r) <= 1 and abs(f) <= .05)
    for k, d in entries.items():
        if "evaluator_entry" not in d:
            continue
        base = d["evaluator_entry"]
        if "case" in entries[base]:
            t, injected, _ = labels_for(base, entries[base], heats, z)
        else:
            t, injected = z[base+"_truth"], np.array([], dtype=int)
        coarse = dict(zip(entries[base]["method_order"], z[base+"_paths"], strict=True))
        for m, fine in zip(d["method_order"], z[k+"_paths"], strict=True):
            case = k.removesuffix("_grid05")
            record = paired[case, m]
            key = (record["truth_kind"], record["pattern"], m)
            bucket = groups[key][record["heat"]]
            if np.isfinite(fine).all() and np.isfinite(coarse[m]).all():
                dr = rmse_values(fine, t)[0]-rmse_values(coarse[m], t)[0]
                df = event_counts(fine, t, injected)[-1]-event_counts(coarse[m], t, injected)[-1]
                flag = verdict(dr, df)
                bucket.append([dr, df])
            else:
                dr = df = flag = None
            for field, value in (("delta_rmse_s", dr), ("delta_f1", df)):
                measured.compare([case, m, field], value, record.get(field), 1e-8)
            if record["passed"] is not flag:
                bad_flags.append([case, m])
            name = {True: "PASS", False: "FAIL", None: "unavailable"}[flag]
            counts[name] += 1
            by_method[m][name] += 1
    gates = summary["gates"]["grid"]
    reported = {(r["truth_kind"], r["pattern"], r["method"]): r for r in gates}
    for key, per_heat in groups.items():
        means = [np.mean(v, axis=0) for v in per_heat.values() if v]
        dr, df = np.mean(means, axis=0) if means else (None, None)
        flag = verdict(dr, df) if means else None
        r = reported[key]
        for field, value in (("mean_delta_rmse_s", dr), ("mean_delta_f1", df)):
            measured.compare([*key, field], value, r[field], 1e-8)
        if flag is not r["passed"]:
            bad_flags.append(key)
        totals[{True: "PASS", False: "FAIL", None: "unavailable"}[flag]] += 1
    measured.report(audit, "grid.delta_reproduction", "coarse/fine RMSE and injected F1 delta errors < 1e-8")
    audit.check("grid.flag_reproduction", not bad_flags and sum(counts.values()) == len(data) == len(paired)
                and groups.keys() == reported.keys() and len(reported) == len(gates),
                "every reported pair and heat-balanced group has the independently reproduced flag",
                pairs=len(data), groups=len(gates), discrepancies=bad_flags)
    for label, tally in (("pairs", counts), ("heat_balanced_groups", totals)):
        audit.check("grid.invariance."+label, tally["PASS"] > 0 and tally["FAIL"] == 0,
                    "absolute RMSE delta <= 1 s and absolute F1 delta <= 0.05 for each evaluable comparison",
                    counts=tally, total=sum(tally.values()), **({"by_method": by_method} if label == "pairs" else {}))


def gaps_and_integrals(audit, heats, hand, cross, entries, z):
    inventory = rows("all10_gap_inventory")
    subset = rows("att5_gap_inventory")
    h = heats[5]
    volume = h.raw.cum_o2
    updates = np.r_[0, np.flatnonzero(np.diff(volume) > 0)+1]
    dv = np.diff(volume[updates])
    burst = {int(j): (int(updates[j]), int(updates[j+1]), dv[j]) for j in np.flatnonzero(dv > 15.)}
    for label, data in (("all10", [r for r in inventory if r["heat"] == "5"]), ("att5", subset)):
        actual = [(int(r["plc_update_id"]), int(r["row_edge_id"])) for r in data if r["burst_gt15"] == "True"]
        expected = [(j, i) for j, (lo, hi, _) in burst.items() for i in range(lo, hi)]
        bad = []
        for r in data:
            if r["burst_gt15"] == "True":
                j = int(r["plc_update_id"])
                l, u, delta = burst.get(j, (-1, -1, 0))
                i = int(r["row_edge_id"])
                if ((l, u, i, i+1) != tuple(int(r[f]) for f in ("update_left", "update_right", "row_left", "row_right"))
                        or abs(float(r["delta_volume_m3"])-delta)>1e-7):
                    bad.append(j)
        audit.check("gaps.att5."+label, len(burst) == 15 and sorted(actual) == sorted(expected) and not bad,
                    "15 unique raw PLC intervals with dV > 15 m3, all row edges and volumes match",
                    raw_intervals=burst, reported_intervals=len(set(j for j, _ in actual)),
                    reported_edges=len(actual), incorrect=bad)
    audit.check("gaps.att5_subset", subset == [r for r in inventory if r["heat"] == "5"],
                "identical full Att 5 inventories", att5_rows=len(subset), all10_rows=len(inventory))
    h6 = heats[6]
    t = h6.t_phys
    upd = np.r_[0, np.flatnonzero(np.diff(h6.raw.cum_o2) > 0)+1]
    j = int(upd.searchsorted(191))
    update, edge = t[193]-t[191], t[193]-t[192]
    rec = [r for r in inventory if r["heat"] == "6" and int(r["plc_update_id"]) == j]
    ok = (np.array_equal(upd[j:j+2], [191, 193]) and abs(update-5.032)<.001 and abs(edge-2.516)<.001
          and sorted(int(r["row_edge_id"]) for r in rec) == [191, 192])
    for r in rec:
        i = int(r["row_edge_id"])
        ok &= ((191, 193, i, i+1) == tuple(int(r[k]) for k in ("update_left", "update_right", "row_left", "row_right"))
               and abs(float(r["p0_update_s"])-update)<1e-7 and abs(float(r["p0_edge_s"])-(t[i+1]-t[i]))<1e-7)
    audit.check("gaps.att6_dual_index", ok, "191->193 ~5.032 s, 192->193 ~2.516 s, CSV errors < 1e-7 s",
                plc_update_id=j, update_s=update, last_row_edge_s=edge, reported_edges=len(rec))
    boundaries = [0, 248, 467, 751]
    compare = cross["heats"]["5"]["comparison"]
    axes = dict(zip(entries["h5_observed"]["method_order"], z["h5_observed_paths"], strict=True))
    axes["Nominal"] = h.t_nom
    results, failures = {}, []
    gas = h.raw.blind.co2+.5*h.raw.blind.co
    for name, axis in axes.items():
        d = compare[name]
        ratio = np.dot(np.diff(axis), (gas[1:]+gas[:-1])/2)/(volume[-1]-volume[0])
        spans = np.diff(axis[boundaries])
        results[name] = dict(o_ratio=ratio, tertile_s=spans)
        if (d["indices"] != boundaries or np.max(abs(spans-d["tertile_s"]))>1e-9
                or abs(ratio-d["o_ratio"])>1e-9 or (name != "Nominal" and
                not np.array_equal(axis, hand["heats"]["5"]["paths"][name]))):
            failures.append(name)
    audit.check("att5.integrals_and_tertiles", not failures and set(axes) == set(compare),
                "all cross-modal indices exact, ratios and durations within 1e-9, handoff paths identical",
                indices=boundaries, axes=len(axes), values=results, failures=failures)


def counterexamples(audit):
    # Two neighboring predictions compete for one label. A third is close in row
    # number but separated by a long physical gap. The prediction clock differs.
    truth = np.array([100., 110., 111., 112., 113., 143., 144.])
    path = np.array([0., 1., 6., 7., 12., 17., 18.])
    tp, fp, fn, f1 = event_counts(path, truth, np.array([2, 5]))
    audit.check("unit.one_to_one_events", (tp, fp, fn, f1) == (1, 2, 1, .4),
                "3 predictions, 2 labels, exactly 1 match in evaluator seconds", tp=tp, fp=fp, fn=fn, f1=f1)
    for name, volume in (("two_tick_alias", np.arange(102, dtype=float)*8.), ("constant", np.full(102, 12.))):
        fit, _ = p0_clock_with_audit(SimpleNamespace(cum_o2=volume))
        audit.check("unit."+name, fit.status.startswith("unresolved"), "P0 explicitly reports unresolved",
                    samples=len(volume), increments=len(volume)-1, known_elapsed_s=(len(volume)-1)*2,
                    fit_status=fit.status, diagnostic_end_s=fit.path[-1] if fit.path is not None else None)
    variance = np.ones(2)
    for name, estimator, n, m, param in (("DTW", dtw, 3, 101, .005), ("COW", cow, 30, 3, 2.5)):
        # DTW cannot advance 100 seconds in two capped steps. COW has more
        # strictly increasing segments than available reference intervals.
        fit = estimator(np.zeros((n, 2)), np.zeros((m, 2)), variance, np.arange(m, dtype=float), param)
        audit.check("unit.infeasible_"+name, fit.path is None and fit.status.startswith("infeasible"),
                    "no path and explicit infeasible status", query_rows=n, reference_end_s=m-1,
                    fit_status=fit.status, path_absent=fit.path is None)
    t = np.arange(101, dtype=float)
    plateau = np.full((32, 2), .5)
    ref = np.full((len(t), 2), .5)
    for name, estimator, param in (("DTW", dtw, .005), ("COW", cow, 0.)):
        fit = estimator(plateau, ref, variance, t, param)
        p = fit.path
        valid = (fit.status == "ok" and p is not None and p.shape == (32,) and np.isfinite(p).all()
                 and p[0] == 0. and p[-1] == 100. and np.all(np.diff(p) >= -1e-12))
        audit.check("unit.flat_"+name, valid, "finite monotone endpoint-constrained path on a constant signal",
                    fit_status=fit.status, distinct_signal_values=1, path_rows=0 if p is None else len(p))
    levels = np.array([0., .5, .5, .5, 1.])
    p = inverse(np.array([0., .5, .5, 1.]), SimpleNamespace(t=np.arange(5.), x=levels[:, None])).path
    audit.check("unit.nonunique_inverse", np.array_equal(p, [0., 2., 2., 4.]),
                "midpoint at 2 s for the non-unique inverse on [1, 3] s", returned=p)


def contract(audit, hand, summary, cross, manifest, table, heats):
    q3 = hand.get("q3_online_prohibition", "")
    ok = ("Q3 online inference must not consume" in q3 and all(
        word in q3 for word in ("paths", "full-heat scales", "endpoints", "two-sided clocks")))
    audit.check("handoff.offline_boundary", hand.get("offline_only") is True and ok,
                "offline_only true and explicit Q3 prohibition covering all four data products",
                offline_only=hand.get("offline_only"), q3_online_prohibition=q3)
    provenance_text = hand.get("segment_provenance", "")
    meta = hand["heats"]
    bad = []
    for i in HEATS:
        rec = meta[str(i)]
        ids = rec["training_ids"]
        if not (len(ids) == len(set(ids)) and set(ids) == DENSE-{i} and rec["config"] == CONFIG
                and rec["phase_axis"] == rec["duration_source"] == "t_phys"
                and rec["operational_duration_source"] == "within_heat_local_tick_envelope"
                and abs(rec["template_duration_s"]-np.median([heats[j].t_phys[-1] for j in ids]))<1e-9
                and set(rec["statuses"]) == set(rec["paths"]) == METHODS
                and rec["p0_status"] == rec["statuses"]["P0_IVS_Clock"]
                and (not rec["p0_status"].startswith("unresolved") or rec["operational"] is None)):
            bad.append(i)
    configs = {r["config"] for r in table if r["row_kind"] == "replicate"}
    audit.check("handoff.heat_contract", set(meta) == set(map(str, HEATS)) and not bad
                and all(term in provenance_text for term in ("Q1", "Q2", "seg0"))
                and configs == {summary["config"]} == {cross["config"]} == {manifest["config"]} == {CONFIG},
                "10 seg0 heats, correct training IDs, duration priors, operational sources and frozen config",
                heats=len(meta), violations=bad, segment_provenance=provenance_text, config=CONFIG)


def budget(audit, summary):
    for kind in ("cold", "warm"):
        timing = summary["timings"][kind]
        seconds, latency = timing["end_to_end_s"], timing["max_alignment_s"]
        rss, tree = timing["peak_rss_bytes"], timing["sampled_tree_peak_rss_bytes"]
        ok = 0 < seconds < 120 and 0 < latency < 3 and 0 < rss < 1_000_000_000 and 0 < tree < 1_000_000_000
        audit.check("recorded_budget."+kind, ok and summary["budget_pass"][kind] is ok,
                    "end-to-end < 120 s, max alignment < 3 s, worker and sampled tree RSS < 1 GB (decimal)",
                    **timing, reported_pass=summary["budget_pass"][kind])


def figure(audit, name):
    from PyPDF2 import PdfReader

    path = PACKAGE / "figures" / (name + ".pdf")
    with path.open("rb") as stream:
        pages = PdfReader(stream).pages
        valid = len(pages) == 1 and bool(pages[0].extract_text().strip())
        audit.check("figures." + name, valid, "Single-page PDF with searchable labels",
                    bytes=path.stat().st_size, pages=len(pages))


def bundle(audit):
    hand = document(RESULTS/"q0_timebase_handoff.json")
    summary = document(RESULTS/"q0_benchmark_summary.json")
    cross = document(RESULTS/"q0_cross_modal_corroboration.json")
    manifest = document(CACHE/"q0_run_artifacts_manifest.json")
    entries = manifest["entries"]
    table, endpoint = rows("blind_deletion_benchmark"), rows("endpoint_loss")
    audit.run("budget", budget, summary)
    audit.run("training", lineage, table, endpoint, entries)
    heats = audit.run("provenance", provenance, hand, summary, manifest)
    audit.run("contract", contract, hand, summary, cross, manifest, table, heats)
    file = CACHE/"q0_run_artifacts.npz"
    sha = digest(file)
    audit.check("bundle.npz_sha256", sha == manifest["npz_sha256"], manifest["npz_sha256"], sha256=sha)
    with np.load(file, allow_pickle=False) as z:
        audit.run("blind_inputs", blind_tests, heats, entries, z)
        audit.run("scores", score_audit, heats, entries, z, table)
        audit.run("geometry", geometry, heats, entries, z, table, hand, summary)
        audit.run("grid", grid_audit, heats, entries, z, summary)
        audit.run("gaps_and_integrals", gaps_and_integrals, heats, hand, cross, entries, z)


def main():
    audit = Audit()
    before = audit.run("initial_hygiene", hygiene, "before")
    audit.run("bundle", bundle)
    audit.run("units", counterexamples)
    for name in FIGURES:
        audit.run("figures."+name, figure, name)
    if before is not None:
        audit.run("final_hygiene", hygiene, "after", before)
    counts = Counter(c["status"] for c in audit.checks)
    summary = dict(total_checks=len(audit.checks), passed=counts["PASS"], failed=counts["FAIL"],
                   info=counts["INFO"], failed_checks=[c["check"] for c in audit.checks if c["status"] == "FAIL"])
    output = RESULTS/"q0_independent_verification.json"
    tmp = output.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(json_value(dict(summary=summary, checks=audit.checks)), stream, indent=2, allow_nan=False)
        stream.write("\n")
    tmp.replace(output)
    print(json.dumps(summary, indent=2))
    return int(bool(counts["FAIL"]))


if __name__ == "__main__":
    raise SystemExit(main())
