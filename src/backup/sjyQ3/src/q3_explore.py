"""Post-hoc exploratory Q3 diagnostics on the frozen outer-fold caches."""

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from q3_data import ATTACHMENTS, GASES, INPUTS, RESULTS, require
from q3_features import RANK, feature_matrices, load_fold, training_ids, write_json
from q3_models import (ALPHAS, ensemble, outer_predictions, ridge_path,
                       select_experts, write_csv)


OUT = RESULTS / "exploratory"
EXTRA = np.array([1e6, 1e5, 1e4])
WIDE = np.r_[EXTRA, ALPHAS]


def causal_features(row, floor, stop=None):
    t = row.target[:stop]
    scores = row.S[:stop, :RANK]
    mean, m2 = np.zeros(RANK), np.zeros(RANK)
    z = np.zeros_like(scores)
    for i, frame in enumerate(scores):
        delta = frame - mean
        mean += delta / (i + 1)
        m2 += delta * (frame - mean)
        scale = np.maximum(np.sqrt(np.maximum(m2, 0.) / (i + 1)), floor)
        np.divide(frame - mean, scale, out=z[i], where=scale > 0)
    return feature_matrices(t["t_s"], z, t["cum_o2"], t["q_back_6s"])


def check_prefix(rows, causal, floor):
    seed = 20261127
    rng = np.random.default_rng(seed)
    report = dict(fold=1, seed=seed, checks=[], passed=False)
    try:
        for att in rng.choice(list(ATTACHMENTS), 3, replace=False):
            cuts = rng.choice(np.arange(1, len(rows[att].target)), 5, replace=False)
            for cut in sorted(cuts):
                check = dict(att=int(att), prefix_rows=int(cut), passed=False)
                report["checks"].append(check)
                spectral, oxygen = causal_features(rows[att], floor, cut)
                for prefix, full in ((spectral, causal[att].S), (oxygen, causal[att].O)):
                    np.testing.assert_array_equal(prefix.view("u8"), full[:cut].view("u8"))
                check["passed"] = True
        report["passed"] = True
    finally:
        write_json(OUT / "explore_prefix_check.json", report)


def samples_for(rows, ids, name):
    samples = []
    for att in ids:
        row = rows[att]
        use = row.target["has_train_label"]
        y = np.column_stack([row.target[f"curve_{gas}"][use] for gas in GASES])
        x = row.matrix(name)[use]
        require(len(x) and np.isfinite(x).all() and np.isfinite(y).all(), f"Invalid fit rows: {att}")
        samples.append((x, y))
    return samples


def scaler(pool):
    return pool.mean(axis=0), np.maximum(pool.std(axis=0), 1e-12)


def solve_path(gram, rhs, alphas):
    identity = np.eye(len(gram))
    return np.stack([np.linalg.solve(gram + a * identity, rhs) for a in alphas])


def selected_model(mu, sd, weights, intercepts, alphas, errors):
    # Paths are indexed by alpha, expert, [feature,] gas.
    require(np.isfinite(errors).all(), "Nonfinite inner MAE")
    best = errors.argmin(axis=0)
    return dict(mean=mu, sd=sd, alpha=alphas[best],
                weights=np.stack([weights[i, :, :, g] for g, i in enumerate(best)], axis=-1),
                intercept=np.stack([intercepts[i, :, g] for g, i in enumerate(best)], axis=-1))


def wide_experts(samples):
    mu, sd = scaler(np.concatenate([x for x, _ in samples]))
    paths, matrices = [], []
    for x, y in samples:
        z = (x - mu) / sd
        matrices.append(z)
        locked_w, locked_b = ridge_path(z, y)
        xm, ym = z.mean(axis=0), y.mean(axis=0)
        xc = z - xm
        extra_w = solve_path(xc.T @ xc, xc.T @ (y - ym), EXTRA)
        paths.append((np.concatenate((extra_w, locked_w)),
                      np.concatenate((ym - xm @ extra_w, locked_b))))
    weights, biases = (np.stack(group, axis=1) for group in zip(*paths, strict=True))
    inner = np.empty((len(WIDE), len(samples), len(GASES)))
    for j, z in enumerate(matrices):
        _, y = samples[j]
        other = np.arange(len(samples)) != j
        for i in range(len(WIDE)):
            pred = ensemble(z, weights[i, other], biases[i, other])
            inner[i, j] = np.abs(pred - y).mean(axis=0)
    errors = inner.mean(axis=1)
    return selected_model(mu, sd, weights, biases, WIDE, errors), errors


def pooled_path(samples):
    x = np.concatenate([x for x, _ in samples])
    y = np.concatenate([y for _, y in samples])
    mu, sd = scaler(x)
    z = (x - mu) / sd
    w = np.concatenate([np.full(len(xh), 1. / len(xh)) for xh, _ in samples])
    xm, ym = np.average(z, axis=0, weights=w), np.average(y, axis=0, weights=w)
    xc = z - xm
    weighted_t = (w[:, None] * xc).T
    coef = solve_path(weighted_t @ xc, weighted_t @ (y - ym), ALPHAS)
    return mu, sd, coef, ym - xm @ coef


def pooled_model(samples):
    inner = []
    for j, (x, y) in enumerate(samples):
        mu, sd, coef, bias = pooled_path(samples[:j] + samples[j + 1:])
        pred = np.maximum(((x - mu) / sd) @ coef + bias[:, None, :], 0.)
        inner.append(np.abs(pred - y).mean(axis=1))
    errors = np.mean(inner, axis=0)
    mu, sd, coef, bias = pooled_path(samples)
    model = selected_model(mu, sd, coef[:, None], bias[:, None], ALPHAS, errors)
    return model, errors


def record(metrics, selection, experiment, name, display, fold, row, model, grid, errors, heat_no):
    _, stats = outer_predictions(fold, heat_no, name, row, model)
    mode = "wide_grid" if experiment == "E1" else "locked_grid"
    for g, stat in enumerate(stats):
        key = dict(experiment=experiment, input=display, att=fold, gas=stat["gas"])
        metrics.append(dict(**key, MAE=stat["MAE"], RMSE=stat["RMSE"],
                            alpha_mode="infinite_limit" if grid is None else mode))
        if grid is not None:
            for alpha, error in zip(grid, errors[:, g], strict=True):
                selection.append(dict(**key, alpha=alpha, inner_MAE=error,
                                      selected=alpha == model["alpha"][g]))


def summary(frame, locked):
    keys = ["experiment", "input", "gas"]
    means = frame.groupby(keys, as_index=False)[["MAE", "RMSE"]].mean()
    paired = []
    for (exp, name, gas), group in frame.groupby(keys):
        test = group.set_index("att").MAE.sort_index()
        require(list(test.index) == list(ATTACHMENTS), "Incomplete exploratory heat pairs")
        for ref in ("O", "SO"):
            base = locked.loc[(locked.input == ref) & (locked.gas == gas)].set_index("att").MAE
            require(base.index.is_unique and set(base.index) == set(test.index), "Invalid locked pairs")
            delta = base.reindex(test.index) - test
            require(np.isfinite(delta).all(), "Nonfinite paired MAE")
            wins, n = int((delta > 0).sum()), int((delta != 0).sum())
            paired.append(dict(experiment=exp, input=name, gas=gas, locked_input=ref,
                               by_att={str(a): v for a, v in delta.items()}, mean=delta.mean(),
                               n_improved=wins, n_tied=len(delta) - n,
                               exact_two_sided_sign_p=binomtest(wins, n).pvalue if n else 1.))
    return dict(label="post-hoc exploratory; main table unchanged", units="m³/s",
                E2_floor="0.1 times segment-0 score SD across all frames of the nine training heats.",
                E3_fit="Unweighted pooled feature mean/SD on each fit's labeled rows (8 or 9 heats). "
                       "Weighted squared-error sum with row weight 1/n_h and penalty alpha * ||beta||².",
                delta="Locked MAE minus exploratory MAE; exact ties omitted in descriptive sign tests.",
                equal_heat_means=means.to_dict("records"), paired_delta_MAE=paired)


def run_explore():
    locked = pd.read_csv(RESULTS / "q3_metrics_by_heat.csv", float_precision="round_trip")
    names = locked.drop_duplicates("att").set_index("att").heat_no
    metrics, selection = [], []
    for fold in ATTACHMENTS:
        rows, ids = load_fold(fold), training_ids(fold)
        floor = .1 * np.concatenate([rows[a].S[:, :RANK] for a in ids]).std(axis=0)
        causal = {}
        for att, row in rows.items():
            spectral, oxygen = causal_features(row, floor)
            causal[att] = replace(row, S=spectral, O=oxygen)
        if fold == 1:
            check_prefix(rows, causal, floor)
        for name in INPUTS:
            samples = samples_for(rows, ids, name)
            model, errors = wide_experts(samples)
            record(metrics, selection, "E1", name, name, fold, rows[fold], model, WIDE, errors, names[fold])
            if name == "O":
                # Infinite penalty removes every slope; each heat supplies one label mean.
                bias = np.mean([y.mean(axis=0) for _, y in samples], axis=0)
                limit = dict(mean=model["mean"], sd=model["sd"], intercept=bias[None],
                             weights=np.zeros_like(model["weights"][:1]))
                record(metrics, selection, "E1", name, "intercept_only", fold, rows[fold],
                       limit, None, None, names[fold])
            else:
                model, errors = select_experts(causal, ids, name)
                display = "S_c" if name == "S" else "S_cO"
                record(metrics, selection, "E2", name, display, fold, causal[fold], model,
                       ALPHAS, errors, names[fold])
            model, errors = pooled_model(samples)
            record(metrics, selection, "E3", name, name, fold, rows[fold], model, ALPHAS, errors, names[fold])
        print(f"Completed exploratory fold {fold:02}", flush=True)
    frame = pd.DataFrame(metrics)
    result = summary(frame, locked)
    write_csv(OUT / "explore_metrics_by_heat.csv", frame)
    write_csv(OUT / "explore_alpha.csv", pd.DataFrame(selection))
    write_json(OUT / "explore_summary.json", result)
