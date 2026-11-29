"""Q3 receipt clock and delayed gas targets for frozen snapshot 8c826cd."""

import hashlib
import importlib
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


Q3 = Path(__file__).resolve().parents[1]
ROOT = Q3.parent
CACHE = Q3 / "scratch" / "cache"
RESULTS = Q3 / "results"
ATTACHMENTS = range(1, 11)
INPUTS = ("SO", "S", "O")
GASES = ("CO2", "CO")
CURVE_COLUMNS = [f"q_{gas}" for gas in GASES]


def upstream_root(parent, override):
    """Select the team checkout, or the archived 8c826cd checkout used locally."""
    if override is not None and not override.strip():
        raise ValueError("APMCM_UPSTREAM_ROOT is empty")
    required = ("src/Q0/results", "src/Q1/scripts", "src/Q2/scripts", "src/Q2/results", "Data")
    candidates = ([Path(override).expanduser().resolve()] if override is not None else
                  [parent, *parent.parents, parent / "队伍仓库拉取记录" / "2026-11-27_main_8c826cd"])
    for candidate in candidates:
        if all((candidate / part).is_dir() for part in required):
            return candidate
    if override is not None:
        raise ValueError("APMCM_UPSTREAM_ROOT must contain Data and the frozen src/Q0, Q1, Q2 directories")
    # Cached evaluation can run without upstream. Raw-input steps validate the files when used.
    return candidates[-1]


SNAPSHOT = upstream_root(ROOT, os.environ.get("APMCM_UPSTREAM_ROOT"))
SRC = SNAPSHOT / "src"


@contextmanager
def atomic_path(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen_modules(report):
    sys.dont_write_bytecode = True
    os.environ["NUMBA_CACHE_DIR"] = str(CACHE / "numba")
    modules = {}
    for question, names in [("Q1", ["data_io", "causal_q3"]),
                            ("Q2", ["delay_q2", "causal_q3_contract", "data_io_q2"])]:
        directory = SRC / question / "scripts"
        sys.path.insert(0, str(directory))
        for name in names:
            module = importlib.import_module(name)
            require(Path(module.__file__).resolve() == directory / (name + ".py"),
                    f"Unexpected import source for {name}")
            modules[name] = module
            report["imports"][name] = str(Path(module.__file__).relative_to(SNAPSHOT))
    modules["data_io"].CACHE_RAW_DIR = CACHE / "raw"
    return modules


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_files(report):
    source = SNAPSHOT / "Data"
    original_dirs = (parent / "2026 APMCM Problem B" / "Data" for parent in Q3.parents)
    original = next((path for path in original_dirs if path.is_dir()), None)
    manifest = Q3 / "checksums" / "inputs.sha256"
    if manifest.exists():
        lines = manifest.read_text(encoding="utf-8").splitlines()
        reference = {name: digest for digest, name in (line.split(" *", 1) for line in lines)}
    else:
        audit = json.loads((RESULTS / "q3_input_check.json").read_text(encoding="utf-8"))
        reference = {row["filename"]: row["original_sha256"] for row in audit["files"]}
    names = sorted(path.name for path in source.glob("*.xlsb"))
    require(len(names) == 10 and names == sorted(reference), "Expected the ten archived workbook names")
    if original is not None:
        require(names == sorted(p.name for p in original.glob("*.xlsb")), "Original workbook names differ")
    for name in names:
        a = sha256(source / name)
        b = sha256(original / name) if original is not None else reference[name]
        require(b == reference[name], f"Original workbook hash differs: {name}")
        report["files"].append(dict(filename=name, snapshot_sha256=a, original_sha256=b, equal=a == b))
    require(all(f["equal"] for f in report["files"]), "Workbook SHA-256 mismatch")


@dataclass
class Heat:
    att: int
    heat_no: str
    sequence: np.ndarray
    t: np.ndarray
    cum_o2: np.ndarray
    observed_gas: np.ndarray
    grid: pd.DataFrame
    n_segment1: int


def load_heats(data_io, report):
    require(Path(data_io.DATA_DIR) == SNAPSHOT / "Data", "Unexpected Q1 data directory")
    mapping = pd.read_csv(SRC / "Q0/results/q0_half_second_row_mapping.csv",
                          usecols=["attachment", "heat_no", "segment_id", "sequence", "grid_seconds"])
    curves = pd.read_csv(SRC / "Q2/results/curves.csv",
                         usecols=["att", "heat_no", "segment_id", "t_s", "observed", "supported", *CURVE_COLUMNS])
    require(set(mapping.attachment) == set(curves.att) == set(ATTACHMENTS), "Attachment set mismatch")
    require(not mapping.duplicated(["attachment", "segment_id", "sequence"]).any()
            and not curves.duplicated(["att", "segment_id", "t_s"]).any(), "Duplicate input key")
    require(all(curves[c].dtype == bool for c in ["observed", "supported"]), "Invalid curve flags")
    heats = {}
    for att in ATTACHMENTS:
        raw = data_io.load_heat(att)
        m = mapping.loc[mapping.attachment == att].sort_values("sequence")
        grids = curves.loc[curves.att == att].sort_values(["segment_id", "t_s"])
        require(set(m.heat_no) == set(grids.heat_no) == {raw.heat_no}, f"Heat ID mismatch in {att}")
        np.testing.assert_array_equal(m.sequence, raw.sequence)
        np.testing.assert_array_equal(m.segment_id, raw.segment_id)
        require(set(m.segment_id) == set(grids.segment_id) <= {0, 1}, f"Segment mismatch in {att}")
        for sid, grid in grids.groupby("segment_id"):
            times = m.loc[m.segment_id == sid, "grid_seconds"].to_numpy()
            np.testing.assert_array_equal(grid.t_s, np.arange(len(grid)) * 0.5)
            np.testing.assert_array_equal(times, grid.loc[grid.observed, "t_s"])
            require(times[-1] == grid.t_s.iloc[-1], f"Segment end mismatch in {att}/{sid}")
        main = raw.segment_id == 0
        n0 = int(main.sum())
        n1 = len(main) - n0
        require(n1 == {5: 23, 7: 120}.get(att, 0), f"Segment 1 count in {att}: {n1}")
        g = grids.loc[grids.segment_id == 0]
        require(np.isfinite(g.loc[g.supported, CURVE_COLUMNS]).all().all(), f"Missing supported gas in {att}")
        heats[att] = Heat(att, raw.heat_no, raw.sequence[main], m.loc[main, "grid_seconds"].to_numpy(),
                          raw.cum_o2[main], np.column_stack((raw.co2[main], raw.co[main])), g, n1)
        report["heats"].append(dict(att=att, heat_no=raw.heat_no, n_raw=len(main), n_segment0=n0,
                                    n_segment0_mapped_observed=int(g.observed.sum()), n_segment1=n1))
    report["n_segment0"] = sum(len(h.t) for h in heats.values())
    require(report["n_segment0"] == 13446, "Expected 13,446 main-segment rows")
    return heats


def read_delay_handoff():
    handoff = json.loads((SRC / "Q2/results/q2_q3_handoff.json").read_text(encoding="utf-8"))
    require(handoff["schema_version"] == 2, "Unknown handoff schema")
    return handoff


def fold_plugs(plug_class, heats):
    handoff = read_delay_handoff()
    plugs = {}
    for entry in handoff["heats"]:
        att = entry["att"]
        heat = heats[att]
        require(att not in plugs and entry["heat_no"] == heat.heat_no
                and entry["n_rows"] == len(heat.t) and entry["duration_s"] == heat.t[-1]
                and entry["time_source"] == "ticks", f"Q2 handoff mismatch in {att}")
        plugs[att] = plug_class(**entry["fold_D1_plug"])
    require(set(plugs) == set(ATTACHMENTS), "Incomplete fold parameters")
    return plugs


def supported_labels(grid, due, eligible):
    """Interpolate only on a closed half-second interval with two supported ends."""
    t = grid.t_s.to_numpy()
    supported = grid.supported.to_numpy()
    gas = grid[CURVE_COLUMNS].to_numpy()
    labels = np.full((len(due), 2), np.nan)
    rows = np.flatnonzero(eligible)
    d = due[rows]
    right = np.searchsorted(t, d, side="left").clip(1, len(t) - 1)
    left = right - 1
    # At an exact knot either adjacent supported interval yields the same value.
    use_next = (d == t[right]) & ~supported[left] & (right < len(t) - 1)
    left[use_next] += 1
    right[use_next] += 1
    ok = supported[left] & supported[right]
    lo, hi = left[ok], right[ok]
    w = ((d[ok] - t[lo]) / (t[hi] - t[lo]))[:, None]
    labels[rows[ok]] = (1 - w) * gas[lo] + w * gas[hi]
    return labels


def match_observed(heat, due, eligible):
    """Return raw segment-row indices, with -1 for an unscored issue."""
    indices = np.full(len(due), -1, dtype=int)
    rows = np.flatnonzero(eligible)
    d = due[rows]
    t = heat.t
    right = np.searchsorted(t, d).clip(0, len(t) - 1)
    left = (right - 1).clip(0)
    nearest = np.where(np.abs(t[left] - d) <= np.abs(t[right] - d), left, right)
    ok = np.abs(t[nearest] - d) <= 0.5
    indices[rows[ok]] = nearest[ok]
    return indices


def distribution(values, name):
    values = values[~np.isnan(values)]  # Keep +inf horizons from the frozen Plug.
    stats = (np.min(values), np.median(values), np.max(values)) if len(values) else (np.nan,) * 3
    return dict(zip([f"{name}_{s}_s" for s in ("min", "median", "max")], stats))


def targets_for_heat(fold, heat, plug, backward):
    t = heat.t
    gas = heat.observed_gas
    q, horizon = backward(t, heat.cum_o2, *gas.T, plug, window_s=6.0)[:, 4:6].T
    masked = np.full(len(t), np.nan)
    replay = backward(t, heat.cum_o2, masked, masked, plug, window_s=6.0)
    np.testing.assert_array_equal(np.column_stack((q, horizon)), replay[:, 4:6])
    np.testing.assert_array_equal(np.isnan(q), np.isnan(horizon))
    require(np.all(horizon[~np.isnan(q)] >= 0), "Invalid negative delay")
    due = t + horizon
    missing = np.isnan(q)
    late = due > t[-1]  # Includes infinite horizon when q_back == q0 == 0.
    eligible = ~(missing | late)
    curve = supported_labels(heat.grid, due, eligible)
    has_curve = np.isfinite(curve).all(axis=1)
    test = fold == heat.att
    match = match_observed(heat, due, eligible) if test else np.full(len(t), -1, dtype=int)
    scored = match >= 0
    realized = np.full(len(t), np.nan)
    realized[scored] = t[match[scored]] - t[scored]
    deviation = realized - horizon
    unsupported = eligible & ~has_curve & (not test)
    no_observed = eligible & ~scored & test
    train_label = has_curve & (not test)
    require(np.all(missing.astype(int) + late + unsupported + no_observed + train_label + scored == 1),
            f"Exclusions do not partition fold {fold}, attachment {heat.att}")
    matched_t = np.full(len(t), np.nan)
    primary = np.full((len(t), 2), np.nan)
    matched_seq = np.full(len(t), -1, dtype=int)
    matched_t[scored] = t[match[scored]]
    primary[scored] = gas[match[scored]]
    matched_seq[scored] = heat.sequence[match[scored]]
    table = pd.DataFrame(dict(
        sequence=heat.sequence, t_s=t, cum_o2=heat.cum_o2, q_back_6s=q, h_s=horizon, d_s=due,
        excluded_q_back_nan=missing, excluded_beyond_end=late, excluded_unsupported=unsupported,
        excluded_no_observed=no_observed, has_train_label=train_label, has_primary_truth=scored,
        has_auxiliary_truth=has_curve & test, curve_CO2=curve[:, 0], curve_CO=curve[:, 1],
        matched_sequence=matched_seq, matched_t_s=matched_t, primary_CO2=primary[:, 0],
        primary_CO=primary[:, 1], realized_h_s=realized, match_deviation_s=deviation))
    summary = dict(
        fold=fold, att=heat.att, heat_no=heat.heat_no, role="test" if test else "train",
        verification="frozen_contract_gas_mask_passed",
        n_rows=len(t), n_segment1_excluded=heat.n_segment1, n_q_back_nan=missing.sum(),
        n_beyond_end=late.sum(), n_unsupported=unsupported.sum(), n_no_observed=no_observed.sum(),
        n_train_labels=train_label.sum(), n_test_scored=scored.sum(),
        n_distinct_observed=np.unique(match[scored]).size, n_test_aux=(test & has_curve).sum(),
        n_test_primary_and_aux=(scored & has_curve).sum(), n_h_below_36=(horizon < 36).sum(),
        n_h_above_58=(horizon > 58).sum(), n_h_infinite=np.isinf(horizon).sum(),
        **distribution(horizon, "h"), **distribution(realized, "realized_h"),
        **distribution(deviation, "match_deviation"),
        match_mean_abs_deviation_s=np.mean(np.abs(deviation[scored])) if scored.any() else np.nan)
    return table, summary


def write_targets(heats, modules):
    plugs = fold_plugs(modules["delay_q2"].Plug, heats)
    backward = modules["causal_q3_contract"].causal_backward_features
    CACHE.mkdir(parents=True, exist_ok=True)
    summaries = []
    for fold in ATTACHMENTS:
        tables = {}
        for att, heat in heats.items():
            table, summary = targets_for_heat(fold, heat, plugs[fold], backward)
            tables[f"att_{att:02}"] = table.to_records(index=False)
            summaries.append(summary)
        path = CACHE / f"q3_targets_fold_{fold:02}.npz"
        with atomic_path(path) as temporary, temporary.open("wb") as stream:
            np.savez_compressed(stream, **tables)
    coverage = pd.DataFrame(summaries)
    path = RESULTS / "q3_targets_coverage.csv"
    with atomic_path(path) as temporary:
        coverage.to_csv(temporary, index=False)
    return coverage
