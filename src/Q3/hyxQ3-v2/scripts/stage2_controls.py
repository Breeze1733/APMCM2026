"""Fold-local controls for the stage 2 HYX replay."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from features_q3 import trajectory
from models_q3 import (A_MAIN, B_O2, OBSERVERS, OBSERVER_PERIODS, PERIODS,
                       hgb, masked_gas, observe_per_gas, scheduled)
from training_q3 import rmse

# Reuse the team's observed-row scoring contract, including its exact tie rule.
sys.path.append(str(Path(__file__).resolve().parents[3]))
from Q3.src.q3_data import match_observed


# Descending order makes argmin choose the slowest decay in an exact tie.
PHI_GRID = np.array([1., .999, .995, .99, .98, .95])


def primary_indices(segment, target):
    """Indices in the segment's raw gas array, or -1 for ineligible issues."""
    return match_observed(SimpleNamespace(t=segment["t"]), target["dest"], target["inside"])


def ar_forecast(gas, mask, mu, phi, lead):
    """Causal gas-only AR forecast on the nominal half-second receipt clock."""
    receipt = np.arange(len(mask))
    latest = np.maximum.accumulate(np.where(mask, receipt, -1))
    available = latest >= 0
    out = np.zeros((len(mask), 2))
    last_value = gas[latest[available]]
    elapsed = .5 * (receipt[available] - latest[available]) + lead
    # This form returns the original reading exactly for phi=1.
    toward_mean = 1. - np.asarray(phi) ** elapsed[:, None]
    out[available] = last_value + (mu - last_value) * toward_mean
    return out


def _observer_scores(fold, validation, train):
    soft = np.maximum(0., fold.oxygen_fits.tuned(train).predict(fold.o[validation]))
    source = fold.source[validation]["B+C"]
    rows = fold.allrows[validation]
    truth = fold.y[validation][rows]
    scores = np.zeros((len(OBSERVERS), 2))
    for period in OBSERVER_PERIODS:
        mask = scheduled(len(soft), period, 0.)
        delivered = masked_gas(fold.raw[validation]["gas"], mask)
        for i, pair in enumerate(OBSERVERS):
            params = np.tile(pair, (2, 1))
            pred, _ = observe_per_gas(soft, delivered, mask, source, params)
            scores[i] += rmse(truth, pred[rows])
    return scores


def _ar_scores(fold, alignment, validation, mu, lead):
    segment = alignment.segments[validation, 0]
    target = alignment.target(validation, 0, fold.plug)
    matched = primary_indices(segment, target)
    valid = matched >= 0
    if not valid.any():
        raise ValueError(f"No measured validation targets in heat {validation}")
    rows = target["idx"][valid]
    truth = segment["gas"][matched[valid]]
    gas = fold.raw[validation]["gas"]
    scores = np.zeros((len(PHI_GRID), 2))
    for period in PERIODS:
        for phase in np.arange(4) * period / 4:
            mask = scheduled(len(gas), period, phase)
            for i, phi in enumerate(PHI_GRID):
                pred = ar_forecast(gas, mask, mu, phi, lead)
                scores[i] += np.mean(abs(pred[rows] - truth), axis=0)
    return scores


def fit_controls(fold, alignment, bundle, trace):
    """Train on the outer training heats and predict every receipt of the held-out heat.

    Returns soft O, pooled HGB O and SO, fitted O+C parameters (gas by T/D),
    AR phi, AR mean, and a JSON-serializable inner-selection record.
    """
    held = fold.outer
    ids = fold.train
    if held in ids or len(set(ids)) != 9:
        raise ValueError(f"Unexpected outer fold {held}, training heats {ids}")
    lead = fold.plug["tau0"] + fold.plug["V_eff"] / (4.74 + fold.plug["q0"])
    means = {i: alignment.segments[i, 0]["gas"].mean(axis=0) for i in ids}
    observer_scores = np.zeros((len(OBSERVERS), 2))
    ar_scores = np.zeros((len(PHI_GRID), 2))
    inner = {}
    for val in ids:
        train = tuple(i for i in ids if i != val)
        inner_mu = np.mean([means[i] for i in train], axis=0)
        observer_scores += _observer_scores(fold, val, train)
        ar_scores += _ar_scores(fold, alignment, val, inner_mu, lead)
        inner[str(val)] = dict(training_heats=list(train), mu=inner_mu.tolist(),
                               oxygen_ridges=list(fold.oxygen_fits.choices[train]))
    observer_params = np.asarray(OBSERVERS)[np.argmin(observer_scores, axis=0)]
    phi = PHI_GRID[np.argmin(ar_scores, axis=0)]
    mu = np.mean(list(means.values()), axis=0)

    soft_o = trace[B_O2]
    spec = {i: trajectory(fold.bases[i], bundle.bounds) for i in (*ids, held)}
    np.testing.assert_allclose(soft_o, np.maximum(0., bundle.oxygen.predict(fold.o[held])),
                               rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(trace[A_MAIN], bundle.trees.predict(spec[held]),
                               rtol=1e-10, atol=1e-10)
    oxy, weights = fold.block(fold.o, ids)
    spectrum, _ = fold.block(spec, ids)
    labels, _ = fold.block(fold.y, ids)
    o_tree = hgb(oxy, labels, weights)
    so_tree = hgb(np.column_stack((spectrum, oxy)), labels, weights)
    so_features = np.column_stack((spec[held], fold.o[held]))
    hgb_o = o_tree.predict(fold.o[held])
    hgb_so = so_tree.predict(so_features)
    scratch = Path(__file__).resolve().parents[1] / "scratch"
    tree_dir = scratch / "gpu_hgb_inputs"
    tree_dir.mkdir(parents=True, exist_ok=True)
    tree_arrays = dict(sequence=fold.raw[held]["sequence"])
    for name, tree, features, prediction in (
        ("s", bundle.trees, spec[held], trace[A_MAIN]),
        ("o", o_tree, fold.o[held], hgb_o), ("so", so_tree, so_features, hgb_so),
    ):
        for field in ("nodes", "roots", "baseline"):
            tree_arrays[f"{name}_{field}"] = getattr(tree, field)
        tree_arrays[f"{name}_features"] = features
        tree_arrays[f"{name}_cpu_pred"] = prediction
    np.savez_compressed(tree_dir / f"heat_{held:02d}.npz", **tree_arrays)
    ridge_dir = scratch / "stage2_cuda"
    ridge_dir.mkdir(parents=True, exist_ok=True)
    ridge_arrays = {}
    for i in (*ids, held):
        train = ids if i == held else tuple(j for j in ids if j != i)
        ridge_arrays[f"x_{i:02}"] = fold.o[i]
        ridge_arrays[f"y_{i:02}"] = fold.y[i]
        ridge_arrays[f"rows_{i:02}"] = fold.rows[i]
        ridge_arrays[f"valid_{i:02}"] = fold.allrows[i]
        reference = fold.oxygen_fits.tuned(train)
        ridge_arrays[f"alpha_{i:02}"] = fold.oxygen_fits.choices[train]
        ridge_arrays[f"cpu_soft_{i:02}"] = np.maximum(0., reference.predict(fold.o[i]))
    np.savez_compressed(ridge_dir / f"ridge_input_{held:02d}.npz", **ridge_arrays)

    detail = dict(
        held_out=held, inner=inner, gas_order=["CO2", "CO"], ar_lead_s=float(lead),
        o2_observer_params=observer_params.tolist(), ar_phi=phi.tolist(), ar_mu=mu.tolist(),
        observer_candidates=list(map(list, OBSERVERS)),
        observer_mean_curve_rmse=(observer_scores / (len(ids)*len(OBSERVER_PERIODS))).tolist(),
        ar_candidates=PHI_GRID.tolist(),
        ar_mean_measured_mae=(ar_scores / (len(ids)*len(PERIODS)*4)).tolist(),
        hgb_features=dict(S=spectrum.shape[1], O=oxy.shape[1], SO=spectrum.shape[1]+oxy.shape[1]),
        hgb_training_rows={str(i): len(fold.rows[i]) for i in ids},
    )
    return soft_o, hgb_o, hgb_so, observer_params, phi, mu, detail
