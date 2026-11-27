"""Frozen per-fold spectral scores and segment-local, causal Q3 feature rows."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import multiprocessing
import os
import sys
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
from scipy.interpolate import BSpline

from q3_data import ATTACHMENTS, CACHE, RESULTS, SRC, atomic_path, fold_plugs, require


RANK, SAMPLES = 16, 96
WINDOW = 6.0
O2_KNOTS = np.r_[np.zeros(3), np.arange(0, 3601, 400), np.full(3, 3600)]
SCORE_DTYPE = np.dtype([("sequence", "i8"), ("scores", "f8", (RANK,)),
                        ("usable_band_coverage", "f8"), ("low_confidence", "?"),
                        ("solver_converged", "i1")])  # -1 if the diagnostic is unavailable
_projector = None


def write_json(path, obj):
    with atomic_path(path) as tmp:
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                       encoding="utf-8")


def target_tables(fold):
    with np.load(CACHE / f"q3_targets_fold_{fold:02}.npz", allow_pickle=False) as f:
        return {att: f[f"att_{att:02}"] for att in ATTACHMENTS}


def score_path(fold):
    return CACHE / f"q3_scores_fold_{fold:02}.npz"


def training_ids(fold):
    return [att for att in ATTACHMENTS if att != fold]  # fold 0 is the all-heat final fit


def score_key(fold):
    return f"8c826cd/fold={fold}/rank={RANK}/samples={SAMPLES}/format=1"


def read_scores(fold, sequences):
    with np.load(score_path(fold), allow_pickle=False) as f:
        require(f["cache_key"].item() == score_key(fold), f"Stale score cache for fold {fold}")
        np.testing.assert_array_equal(f["train_ids"], training_ids(fold))
        # Keep the native projector keys intact so from_payload can restore it directly.
        required = {"knots", "coeff", "score_sd", "noise", "common_wl",
                    "native_wl_6B", "native_wl_6C", "bad_6B", "bad_6C"}
        require(required.issubset(f.files), f"Missing fold {fold} projector payload")
        by_heat = {att: f[f"att_{att:02}"] for att in ATTACHMENTS}
    for att, rows in by_heat.items():
        require(rows.dtype == SCORE_DTYPE and np.isfinite(rows["scores"]).all(),
                f"Invalid score records in fold {fold}, heat {att}")
        np.testing.assert_array_equal(rows["sequence"], sequences[att])
    return by_heat


def _init_worker(payload):
    global _projector
    sys.dont_write_bytecode = True
    os.environ["NUMBA_CACHE_DIR"] = str(CACHE / "numba")
    sys.path.insert(0, str(SRC / "Q1/scripts"))
    from causal_q3 import CausalSpectralProjector
    _projector = CausalSpectralProjector.from_payload(payload)


def _score_chunk(job):
    att, start, frames, wl, group, sequence = job
    out = np.empty(len(sequence), dtype=SCORE_DTYPE)
    out["sequence"] = sequence
    for i, frame in enumerate(frames):
        scores, _, diag = _projector.transform_frame(frame, wl, group)
        out["scores"][i] = scores
        out["usable_band_coverage"][i] = diag["usable_band_coverage"]
        out["low_confidence"][i] = diag["low_confidence"]
        out["solver_converged"][i] = diag.get("solver_converged", -1)
    return att, start, out


def _chunks(raw):
    for att, h in raw.items():
        main = np.flatnonzero(h.segment_id == 0)
        for start in range(0, len(main), 256):
            indices = main[start:start + 256]
            yield att, start, h.intensity[indices], h.wavelengths, h.heat_no[:2], h.sequence[indices]


def cache_scores(fold, raw, sequences, projector_class, workers, sample_cache):
    path = score_path(fold)
    if path.exists():
        try:
            cached = read_scores(fold, sequences)
        except (ValueError, KeyError, AssertionError, BadZipFile, EOFError) as exc:
            print(f"Rebuilding fold {fold} score cache: {str(exc)!a}", flush=True)
        else:
            print(f"Fold {fold} reuses {path.name}", flush=True)
            return cached

    fit_start = perf_counter()
    ids = training_ids(fold)
    projector = projector_class().fit([raw[a] for a in ids], rank=RANK, samples_per_heat=SAMPLES,
                                      sample_cache=sample_cache)
    payload = projector.payload()
    np.testing.assert_array_equal(payload["train_ids"], ids)
    transform_start = perf_counter()
    fit_s = transform_start - fit_start
    print(f"Fold {fold} fit {fit_s:.2f} s; projecting with {workers} workers", flush=True)
    by_heat = {a: np.empty(len(sequences[a]), dtype=SCORE_DTYPE) for a in ATTACHMENTS}
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"  # inherited before the spawned interpreter imports NumPy
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_worker, initargs=(payload,)) as pool:
        for att, start, rows in pool.map(_score_chunk, _chunks(raw)):
            by_heat[att][start:start + len(rows)] = rows
    transform_s = perf_counter() - transform_start
    for att, rows in by_heat.items():
        np.testing.assert_array_equal(rows["sequence"], sequences[att])
        require(np.isfinite(rows["scores"]).all(), f"Nonfinite scores in fold {fold}, heat {att}")
        print(f"  heat {att:02} low confidence {rows['low_confidence'].mean():.3%}", flush=True)
    with atomic_path(path) as tmp, tmp.open("wb") as stream:
        np.savez_compressed(stream, cache_key=score_key(fold), **payload,
                            **{f"att_{a:02}": rows for a, rows in by_heat.items()})
    print(f"Fold {fold} transform {transform_s:.2f} s; saved {path.name}", flush=True)
    return by_heat


def run_features(folds, workers, modules):
    raw = {a: modules["data_io"].load_heat(a) for a in ATTACHMENTS}
    sample_cache = {}  # frozen Q1 per-heat calibration samples; each fit selects only its train IDs
    for fold in folds:
        sequences = {a: t["sequence"] for a, t in target_tables(fold).items()}
        cache_scores(fold, raw, sequences, modules["causal_q3"].CausalSpectralProjector,
                     workers, sample_cache)


def feature_matrices(t, scores, cum_o2, q_back):
    """One segment in receipt order. The open left boundary excludes a frame exactly 6 s old."""
    left = np.searchsorted(t, t - WINDOW, side="right")
    stop = np.arange(1, len(t) + 1)
    prefix = np.vstack((np.zeros(scores.shape[1]), np.cumsum(scores, axis=0)))
    rolling = (prefix[stop] - prefix[left]) / (stop - left)[:, None]
    oxygen = BSpline.design_matrix(np.clip(cum_o2, 0, 3600), O2_KNOTS, 3).toarray()
    return np.column_stack((scores, rolling)), np.column_stack((oxygen, q_back))


@dataclass
class FeatureRows:
    target: np.ndarray
    low: np.ndarray
    S: np.ndarray
    O: np.ndarray

    def matrix(self, name):
        if name == "SO":
            return np.column_stack((self.S, self.O))
        return {"S": self.S, "O": self.O}[name]


def assemble(targets, scores):
    rows = {}
    for att, t in targets.items():
        s = scores[att]
        np.testing.assert_array_equal(s["sequence"], t["sequence"])
        spectral, oxygen = feature_matrices(t["t_s"], s["scores"], t["cum_o2"], t["q_back_6s"])
        rows[att] = FeatureRows(t, s["low_confidence"], spectral, oxygen)
    return rows


def load_fold(fold):
    targets = target_tables(fold)
    scores = read_scores(fold, {a: t["sequence"] for a, t in targets.items()})
    return assemble(targets, scores)


def prefix_check(modules, heats):
    fold, seed = 1, 20261127
    rows = load_fold(fold)
    rng = np.random.default_rng(seed)
    plug = fold_plugs(modules["delay_q2"].Plug, heats)[fold]
    backward = modules["causal_q3_contract"].causal_backward_features
    report = dict(fold=fold, seed=seed, scores="cached stateless single-frame transforms", checks=[])
    try:
        for att, r in rows.items():
            h = heats[att]
            cuts = np.sort(rng.choice(np.arange(1, len(h.t)), size=5, replace=False))
            for m in cuts:
                report["checks"].append(dict(att=att, prefix_rows=int(m), passed=False))
                t, v = h.t[:m], h.cum_o2[:m]
                gas = np.full(len(t), np.nan)
                contract = backward(t, v, gas, gas, plug, window_s=WINDOW)
                s, o = feature_matrices(t, r.S[:m, :RANK], v, contract[:, 4])
                for actual, full in [(s, r.S), (o, r.O), (contract[:, 5], r.target["h_s"])]:
                    np.testing.assert_array_equal(actual.view(np.uint64), full[:m].view(np.uint64))
                report["checks"][-1]["passed"] = True
        report["passed"] = True
    except Exception as exc:
        report.update(passed=False, error=str(exc))
        raise
    finally:
        write_json(RESULTS / "q3_prefix_check.json", report)
    print(f"Passed {len(report['checks'])} bitwise prefix checks across {len(rows)} heats.")
