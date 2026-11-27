"""Outer LOHO evaluation, heat-specific ridge experts and the separate all-heat fit."""

from io import BytesIO

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from q3_data import (ATTACHMENTS, CACHE, GASES, INPUTS, RESULTS, atomic_path, load_heats,
                     read_delay_handoff, require, targets_for_heat)
from q3_features import (O2_KNOTS, WINDOW, assemble, cache_scores, load_fold,
                         score_path, training_ids, write_json)


# argmin returns the first minimum, so an exact tie selects the larger alpha.
ALPHAS = np.array([1000., 100., 10., 1., .1, .01])
SHARING = ("Inner validation reuses the enclosing fit's frozen projector, pooled labeled-row "
           "standardization and delay plug. Each validation heat is excluded from its expert ensemble.")


def ridge_path(x, y):
    """One heat. Two independent right-hand sides share the same centered Gram matrix."""
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    xc = x - xm
    gram, rhs = xc.T @ xc, xc.T @ (y - ym)
    identity = np.eye(gram.shape[0])
    weights = np.stack([np.linalg.solve(gram + alpha * identity, rhs) for alpha in ALPHAS])
    return weights, ym - xm @ weights


def ensemble(x, weights, intercept):
    # (experts, rows, gases). Clip each expert, then take the equal-weight mean.
    return np.maximum(x @ weights + intercept[:, None, :], 0.).mean(axis=0)


def select_experts(rows, ids, name):
    matrices, labels = [], []
    for a in ids:
        r = rows[a]
        use = r.target["has_train_label"]
        x = r.matrix(name)[use]
        y = np.column_stack([r.target[f"curve_{g}"][use] for g in GASES])
        require(len(x) and np.isfinite(x).all() and np.isfinite(y).all(), f"Invalid labels/inputs in {a}")
        matrices.append(x)
        labels.append(y)
    pool = np.concatenate(matrices)
    mu, sd = pool.mean(axis=0), np.maximum(pool.std(axis=0, ddof=0), 1e-12)
    matrices = [(x - mu) / sd for x in matrices]
    paths = [ridge_path(x, y) for x, y in zip(matrices, labels, strict=True)]
    # (alphas, experts, features, gases), and (alphas, experts, gases)
    weights, intercepts = (np.stack(group, axis=1) for group in zip(*paths, strict=True))
    inner_mae = np.empty((len(ALPHAS), len(ids), len(GASES)))
    for j, (x, y) in enumerate(zip(matrices, labels, strict=True)):
        other = np.arange(len(ids)) != j
        for i in range(len(ALPHAS)):
            pred = ensemble(x, weights[i, other], intercepts[i, other])
            inner_mae[i, j] = np.abs(pred - y).mean(axis=0)
    errors = inner_mae.mean(axis=1)
    require(np.isfinite(errors).all(), "Nonfinite inner MAE")
    best = errors.argmin(axis=0)
    coef = np.stack([weights[i, :, :, g] for g, i in enumerate(best)], axis=-1)
    bias = np.stack([intercepts[i, :, g] for g, i in enumerate(best)], axis=-1)
    model = dict(mean=mu, sd=sd, weights=coef, intercept=bias, alpha=ALPHAS[best])
    return model, errors


def predict(model, x):
    z = (x - model["mean"]) / model["sd"]
    require(np.isfinite(z).all(), "Invalid evaluation features")
    return ensemble(z, model["weights"], model["intercept"])


def outer_predictions(att, heat_no, name, rows, model):
    t = rows.target
    # Preserve every within-segment issue with a defined horizon, including auxiliary-only rows.
    issued = ~(t["excluded_q_back_nan"] | t["excluded_beyond_end"])
    r = t[issued]
    pred = predict(model, rows.matrix(name)[issued])
    primary, aux = r["has_primary_truth"], r["has_auxiliary_truth"]
    require(primary.any() and aux.any(), f"No evaluation coverage for {att}")
    low = rows.low[issued]
    n, distinct = int(primary.sum()), len(np.unique(r["matched_sequence"][primary]))
    predictions, metrics = [], []
    for g, gas in enumerate(GASES):
        y, curve = r[f"primary_{gas}"], r[f"curve_{gas}"]
        np.testing.assert_array_equal(np.isfinite(y), primary)
        np.testing.assert_array_equal(np.isfinite(curve), aux)
        error = pred[primary, g] - y[primary]
        metrics.append(dict(att=att, heat_no=heat_no, group=heat_no[:2], input=name, gas=gas,
                            n_pred=n, n_distinct=distinct, coverage=n / len(t),
                            MAE=np.abs(error).mean(), RMSE=np.sqrt(np.mean(error**2)),
                            MAE_aux=np.abs(pred[aux, g] - curve[aux]).mean(), n_aux=int(aux.sum()),
                            low_conf_frac=rows.low.mean(), low_conf_primary_frac=low[primary].mean()))
        predictions.append(pd.DataFrame(dict(
            fold=att, att=att, sequence=r["sequence"], t_s=r["t_s"], h_s=r["h_s"], d_s=r["d_s"],
            matched_sequence=r["matched_sequence"], input=name, gas=gas, y_pred=pred[:, g],
            y_primary=y, y_curve=curve, low_confidence=low,
            has_primary_truth=primary, has_auxiliary_truth=aux)))
    return predictions, metrics


def summarize(metrics):
    means = metrics.groupby(["input", "gas"], as_index=False)[["MAE", "RMSE", "MAE_aux"]].mean()
    worst = metrics.loc[metrics.groupby(["input", "gas"]).MAE.idxmax(), ["input", "gas", "att", "MAE"]]
    paired = []
    for gas in GASES:
        table = metrics.loc[metrics.gas == gas].pivot(index="att", columns="input", values="MAE")
        require(list(table.index) == list(ATTACHMENTS) and np.isfinite(table).all().all(),
                "Incomplete outer heat pairs")
        for comparator in ("SO", "S"):
            delta = table.O - table[comparator]
            wins, nonzero = int((delta > 0).sum()), int((delta != 0).sum())
            p = binomtest(wins, nonzero, p=.5, alternative="two-sided").pvalue if nonzero else 1.
            paired.append(dict(gas=gas, difference=f"MAE(O) - MAE({comparator})",
                               by_att={str(a): float(v) for a, v in delta.items()},
                               mean=float(delta.mean()), n_improved=wins, n_tied=len(delta) - nonzero,
                               exact_two_sided_sign_p=float(p)))
    return dict(validation="Outer leave-one-heat-out; each reported mean weights the ten heats equally.",
                inner_validation=SHARING, clip_rule="Clip each expert at zero before averaging.",
                primary_unit="One issue per matched raw reading; retain repeated matches.",
                coverage="n_pred is primary-scored issues; coverage divides by all segment-0 rows.",
                low_conf_frac="Fraction of all segment-0 frames flagged by the outer projector.",
                significance="Descriptive exact two-sided sign test; omit exact zero differences.",
                equal_heat_means=means.to_dict("records"), worst_primary_MAE=worst.to_dict("records"),
                paired_delta_MAE=paired)


def write_csv(name, frame):
    with atomic_path(RESULTS / name) as tmp:
        frame.to_csv(tmp, index=False)


def run_models():
    handoff = read_delay_handoff()
    names = {h["att"]: h["heat_no"] for h in handoff["heats"]}
    predictions, metrics, selection = [], [], []
    for fold in ATTACHMENTS:
        rows = load_fold(fold)
        ids = training_ids(fold)
        for name in INPUTS:
            model, errors = select_experts(rows, ids, name)
            for g, gas in enumerate(GASES):
                selection.append(dict(fold=fold, input=name, gas=gas, alpha=model["alpha"][g],
                                      inner_MAE=errors[:, g].min(), n_inner_heats=len(ids),
                                      **{f"MAE_alpha_{a:g}": err for a, err in zip(ALPHAS, errors[:, g])}))
            preds, stats = outer_predictions(fold, names[fold], name, rows[fold], model)
            predictions.extend(preds)
            metrics.extend(stats)
        print(f"Finished outer fold {fold:02}; {stats[0]['n_pred']} primary issues", flush=True)
    metrics = pd.DataFrame(metrics)
    coverage = pd.read_csv(RESULTS / "q3_targets_coverage.csv")
    expected = coverage.loc[coverage.role == "test"].set_index("att").loc[metrics.att]
    np.testing.assert_array_equal(metrics[["n_pred", "n_distinct", "n_aux"]].to_numpy(),
                                  expected[["n_test_scored", "n_distinct_observed", "n_test_aux"]].to_numpy())
    summary = summarize(metrics)
    write_csv("q3_predictions_loho.csv", pd.concat(predictions, ignore_index=True))
    write_csv("q3_metrics_by_heat.csv", metrics)
    write_csv("q3_alpha_selected.csv", pd.DataFrame(selection))
    write_json(RESULTS / "q3_summary.json", summary)


def fit_final_model(workers=20):
    """Step 5 callable. Fit all ten heats using the global plug and all-heat LOHO alpha selection."""
    from q3_data import frozen_modules

    modules = frozen_modules({"imports": {}})
    heats = load_heats(modules["data_io"], {"heats": []})
    raw = {a: modules["data_io"].load_heat(a) for a in ATTACHMENTS}
    handoff = read_delay_handoff()
    params = handoff["global_D1_plug"]
    plug = modules["delay_q2"].Plug(**params)
    targets = {}
    for att, h in heats.items():
        table, _ = targets_for_heat(0, h, plug, modules["causal_q3_contract"].causal_backward_features)
        targets[att] = table.to_records(index=False)
    scores = cache_scores(0, raw, {a: h.sequence for a, h in heats.items()},
                          modules["causal_q3"].CausalSpectralProjector, workers, {})
    rows = assemble(targets, scores)
    with np.load(score_path(0), allow_pickle=False) as f:
        payload = {key: f[key] for key in f.files if not key.startswith("att_")}
    payload.update(o2_knots=O2_KNOTS, o2_degree=3, window_s=WINDOW, gases=GASES, inputs=INPUTS,
                   inner_validation=SHARING, feature_order="current_scores, backward_mean_scores, "
                   "clamped_cubic_O2_basis, q_back_6s", clip_each_expert=True,
                   **{f"plug_{k}": v for k, v in params.items()})
    appendix = []
    ids = training_ids(0)
    for name in INPUTS:
        model, _ = select_experts(rows, ids, name)
        payload.update({f"{name}_{k}": v for k, v in model.items()})
        for a, r in rows.items():
            use = r.target["has_train_label"]
            pred = predict(model, r.matrix(name)[use])
            for g, gas in enumerate(GASES):
                err = pred[:, g] - r.target[f"curve_{gas}"][use]
                appendix.append(dict(evaluation="training fit", att=a, input=name, gas=gas,
                                     n_rows=len(err), MAE_curve=np.abs(err).mean(),
                                     RMSE_curve=np.sqrt(np.mean(err**2))))
    archive = BytesIO()
    np.savez_compressed(archive, **payload)
    directory = RESULTS if archive.tell() < 5_000_000 else CACHE
    path = directory / "q3_final_model.npz"
    with atomic_path(path) as tmp:
        tmp.write_bytes(archive.getvalue())
    write_csv("q3_appendix_training_fit.csv", pd.DataFrame(appendix))
    print(f"Saved all-heat parameters to {path.relative_to(directory.parent).as_posix()}", flush=True)
    return path
