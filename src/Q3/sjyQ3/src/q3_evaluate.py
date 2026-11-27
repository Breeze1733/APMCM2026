"""Evaluate the frozen outer-fold predictions on the reconstructed receipt clock."""

import numpy as np
import pandas as pd

from q3_data import ATTACHMENTS, CACHE, GASES, INPUTS, RESULTS, atomic_path, require


METRIC_KEY = ["att", "input", "gas"]
TARGET_FLAGS = ["has_primary_truth", "has_auxiliary_truth"]
TOL_S = 0.5


def check_numbers(actual, expected, context):
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, err_msg=context)


def load_evidence():
    def read(name):
        return pd.read_csv(RESULTS / name, float_precision="round_trip")

    pred = read("q3_predictions_loho.csv")
    metrics = read("q3_metrics_by_heat.csv").set_index(METRIC_KEY, verify_integrity=True)
    coverage = read("q3_targets_coverage.csv").query("role == 'test'")
    require(coverage.fold.eq(coverage.att).all(), "Non-held-out coverage row")
    coverage = coverage.set_index("att", verify_integrity=True)
    expected = pd.MultiIndex.from_product([ATTACHMENTS, INPUTS, GASES], names=METRIC_KEY)
    require(metrics.index.sort_values().equals(expected.sort_values()), "Incomplete metric keys")
    require(sorted(coverage.index) == list(ATTACHMENTS), "Incomplete held-out coverage")
    require(pred.fold.eq(pred.att).all() and np.isfinite(pred.y_pred).all(), "Invalid predictions")
    require(set(pred.att) == set(ATTACHMENTS), "Unexpected prediction heats")
    for col in TARGET_FLAGS + ["low_confidence"]:
        require(pred[col].dtype == bool, f"Missing or invalid flag: {col}")
    targets = {}
    for att in ATTACHMENTS:
        with np.load(CACHE / f"q3_targets_fold_{att:02}.npz", allow_pickle=False) as cache:
            t = pd.DataFrame.from_records(cache[f"att_{att:02}"]).set_index("sequence", verify_integrity=True)
        t = t.sort_index()
        require(t.t_s.is_monotonic_increasing and t.t_s.is_unique, f"Invalid clock: {att}")
        issued = t.loc[~(t.excluded_q_back_nan | t.excluded_beyond_end)]
        heat = pred.loc[pred.att == att]
        require(len(heat) == 6 * len(issued), f"Six predictions required per issue: {att}")
        low = None
        for name in INPUTS:
            for gas in GASES:
                rows = heat.loc[(heat.input == name) & (heat.gas == gas)].set_index(
                    "sequence", verify_integrity=True).sort_index()
                ctx = f"att={att}, input={name}, gas={gas}"
                if not rows.index.equals(issued.index):
                    raise ValueError(f"Issue keys differ: {ctx}, missing={issued.index.difference(rows.index).tolist()}, "
                                     f"extra={rows.index.difference(issued.index).tolist()}")
                for col in TARGET_FLAGS + ["matched_sequence"]:
                    np.testing.assert_array_equal(rows[col], issued[col], err_msg=ctx + " " + col)
                for col in ["t_s", "h_s", "d_s"]:
                    check_numbers(rows[col], issued[col], ctx + " " + col)
                for col, field, flag in zip(["y_primary", "y_curve"], ["primary", "curve"], TARGET_FLAGS):
                    check_numbers(rows[col], issued[f"{field}_{gas}"], ctx + " " + col)
                    np.testing.assert_array_equal(np.isfinite(rows[col]), rows[flag], err_msg=ctx)
                if low is None:
                    low = rows.low_confidence
                np.testing.assert_array_equal(rows.low_confidence, low, err_msg=ctx)
                p = rows.loc[rows.has_primary_truth]
                m = metrics.loc[(att, name, gas)]
                check_numbers([len(p), p.matched_sequence.nunique(), len(p) / len(t),
                               rows.has_auxiliary_truth.sum(), p.low_confidence.mean(), m.low_conf_frac],
                              [m.n_pred, m.n_distinct, m.coverage, m.n_aux, m.low_conf_primary_frac,
                               metrics.loc[(att, "SO", "CO2"), "low_conf_frac"]], ctx)
        targets[att] = t
    return pred, metrics, coverage, targets


def coverage_and_timing(targets, frozen, metrics):
    records = []
    for att, t in targets.items():
        p = t.loc[t.has_primary_truth]
        source = frozen.loc[att]
        ctx = f"timing/coverage att={att}"
        flags = t[["excluded_q_back_nan", "excluded_beyond_end", "excluded_no_observed",
                   "has_primary_truth"]]
        require(flags.sum(axis=1).eq(1).all() and len(p) > 0, ctx + " invalid partition")
        require(not t.loc[t.excluded_q_back_nan | t.excluded_beyond_end, "has_auxiliary_truth"].any(),
                ctx + " excluded issue carries auxiliary truth")
        matched = t.loc[p.matched_sequence, "t_s"].to_numpy()
        r = matched - p.t_s
        delta = matched - p.d_s
        check_numbers(matched, p.matched_t_s, ctx)
        check_numbers(p.d_s, p.t_s + p.h_s, ctx)
        check_numbers(r, p.realized_h_s, ctx)
        check_numbers(delta, r - p.h_s, ctx)
        check_numbers(delta, p.match_deviation_s, ctx)
        require(delta.abs().max() <= TOL_S, ctx + " exceeds match tolerance")
        counts = dict(n_rows=len(t), n_test_scored=len(p), n_distinct_observed=p.matched_sequence.nunique(),
                      n_test_aux=t.has_auxiliary_truth.sum(), n_test_primary_and_aux=p.has_auxiliary_truth.sum(),
                      n_q_back_nan=t.excluded_q_back_nan.sum(), n_beyond_end=t.excluded_beyond_end.sum(),
                      n_no_observed=t.excluded_no_observed.sum(), n_h_infinite=np.isinf(t.h_s).sum())
        check_numbers(list(counts.values()), [source[k] for k in counts], ctx)
        m = metrics.loc[(att, "SO", "CO2")]
        low_all = round(m.low_conf_frac * len(t))
        low_primary = round(m.low_conf_primary_frac * len(p))
        check_numbers([low_all / len(t), low_primary / len(p)], [m.low_conf_frac, m.low_conf_primary_frac], ctx)
        row = dict(scope="heat", att=att, heat_no=source.heat_no, **counts,
                   n_segment1_excluded=source.n_segment1_excluded, coverage=len(p) / len(t),
                   low_all_count=low_all, low_primary_count=low_primary,
                   low_all_share=m.low_conf_frac, low_primary_share=m.low_conf_primary_frac,
                   mean_abs_delta_s=delta.abs().mean(), max_abs_delta_s=delta.abs().max())
        for field, values in [("lead", p.h_s), ("realized", r), ("delta", delta)]:
            for stat in ["min", "median", "max"]:
                row[f"{field}_{stat}_s"] = getattr(values, stat)()
        records.append(row)
    by_heat = pd.DataFrame(records)
    shares = ["coverage", "low_all_share", "low_primary_share"]
    mean = dict(scope="equal_heat", **by_heat[shares].mean().to_dict())
    count_cols = [c for c in by_heat if c.startswith("n_") or c.endswith("_count")]
    totals = by_heat[count_cols].sum()
    pooled = dict(scope="pooled", **totals.to_dict(), coverage=totals.n_test_scored / totals.n_rows,
                  low_all_share=totals.low_all_count / totals.n_rows,
                  low_primary_share=totals.low_primary_count / totals.n_test_scored)
    return pd.DataFrame([*records, mean, pooled])


def label_comparison(pred, frozen):
    rows = []
    for key, group in pred.groupby(METRIC_KEY, sort=True):
        primary, aux = group.has_primary_truth, group.has_auxiliary_truth
        common = primary & aux
        measured = group.y_pred - group.y_primary
        curve = group.y_pred - group.y_curve
        row = dict(zip(METRIC_KEY, key), scope="heat", n_primary=primary.sum(), n_aux=aux.sum(),
                   n_common=common.sum(), MAE=measured[primary].abs().mean(),
                   RMSE=np.sqrt(measured[primary].pow(2).mean()), MAE_aux=curve[aux].abs().mean(),
                   common_MAE_primary=measured[common].abs().mean(), common_MAE_curve=curve[common].abs().mean())
        cols = ["MAE", "RMSE", "MAE_aux"]
        check_numbers([row[k] for k in cols], frozen.loc[key, cols].to_numpy(dtype=float), str(key))
        rows.append(row)
    table = pd.DataFrame(rows)
    # Propagate NA if any heat is missing a diagnostic instead of changing its weight.
    cols = ["MAE", "RMSE", "MAE_aux", "common_MAE_primary", "common_MAE_curve"]
    means = table.groupby(["input", "gas"])[cols].agg(lambda s: s.mean(skipna=False)).reset_index()
    return pd.concat([table, means.assign(scope="equal_heat")], ignore_index=True)


def reversal_window(pred, gas, att):
    # Fixed 30 s due-time bins. Choose the bin contributing most to the observed
    # direction of the squared-error difference; ties go to the earliest bin.
    subset = pred.loc[(pred.att == att) & (pred.gas == gas) & pred.has_primary_truth]
    pivot = subset.pivot(index=["sequence", "d_s"], columns="input", values="error")
    abs_gain = pivot.O.abs() - pivot.SO.abs()
    sq_gain = pivot.O.pow(2) - pivot.SO.pow(2)
    bins = np.floor(pivot.index.get_level_values("d_s") / 30).astype(int)
    direction = np.sign(sq_gain.sum())
    chosen = (direction * sq_gain.groupby(bins).sum()).idxmax()
    use = bins == chosen
    seq, due = (direction * sq_gain[use]).idxmax()
    other = pivot.loc[~use]
    return dict(window_start_s=30 * chosen, window_end_exclusive_s=30 * (chosen + 1),
                window_n=int(use.sum()), window_sum_abs_gain=abs_gain[use].sum(),
                window_sum_sq_gain=sq_gain[use].sum(), heat_sum_sq_gain=sq_gain.sum(),
                peak_issue_sequence=seq, peak_due_s=due, peak_error_O=pivot.loc[(seq, due), "O"],
                peak_error_SO=pivot.loc[(seq, due), "SO"], remaining_delta_MAE=abs_gain[~use].mean(),
                remaining_delta_RMSE=np.sqrt(other.O.pow(2).mean()) - np.sqrt(other.SO.pow(2).mean()))


def comparison_tables(labels, pred):
    heats = labels.loc[labels.scope == "heat"]
    summary = labels.loc[labels.scope == "equal_heat", ["gas", "input", "MAE", "RMSE", "MAE_aux"]].copy()
    summary["rank"] = summary.groupby("gas").MAE.rank(method="min").astype(int)
    summary = summary.set_index(["gas", "input"]).sort_index()
    summary["worst_attachments"] = ""
    records = []
    for (gas, name), group in heats.groupby(["gas", "input"]):
        key = (gas, name)
        m = group.set_index("att").sort_index()
        worst = m.MAE.max()
        summary.loc[key, "worst_MAE"] = worst
        summary.loc[key, "worst_attachments"] = ",".join(map(str, m.index[m.MAE.eq(worst)]))
        if name == "O":
            continue
        base = heats.loc[(heats.gas == gas) & (heats.input == "O")].set_index("att").sort_index()
        delta = base.MAE - m.MAE
        rmse_gain = base.RMSE - m.RMSE
        loo = (delta.sum() - delta) / (len(delta) - 1)
        for col, value in dict(mean_delta=delta.mean(), improved=(delta > 0).sum(), tied=(delta == 0).sum(),
                               worse=(delta < 0).sum(), loo_min=loo.min(), loo_max=loo.max()).items():
            summary.loc[key, col] = value
        for att in m.index:
            reverse = delta[att] * rmse_gain[att] < 0
            trace = reversal_window(pred, gas, att) if reverse and name == "SO" else {}
            records.append(dict(gas=gas, input=name, att=att, delta_MAE=delta[att], delta_RMSE=rmse_gain[att],
                                mean_delta_omitting_att=loo[att], ranking_reversal=reverse, **trace))
    return summary.reset_index().sort_values(["gas", "rank"]), pd.DataFrame(records)


def residual_distributions(pred):
    curves, rows = {}, []
    for (gas, name), group in pred.loc[pred.has_primary_truth].groupby(["gas", "input"]):
        # Each issue carries 1/(10*n_h). Combine equal residuals into a single ECDF jump.
        weights = 1 / (len(ATTACHMENTS) * group.groupby("att").error.transform("size"))
        mass = weights.groupby(group.error).sum().sort_index()
        x, cdf = mass.index.to_numpy(), mass.cumsum().to_numpy()
        check_numbers(cdf[-1], 1, f"ECDF {gas} {name}")
        cdf[-1] = 1.
        curves[gas, name] = (x, cdf)
        rows.append(dict(gas=gas, input=name, F_zero=mass[mass.index <= 0].sum(),
                         **{f"q{p:02}_m3_s": x[np.searchsorted(cdf, p / 100)] for p in [5, 50, 95]}))
    return curves, pd.DataFrame(rows)


def run_evaluation():
    from plot_q3 import evaluation_figures

    pred, frozen, saved_coverage, targets = load_evidence()
    pred["error"] = pred.y_pred - pred.y_primary
    coverage = coverage_and_timing(targets, saved_coverage, frozen)
    labels = label_comparison(pred, frozen)
    summary, pairs = comparison_tables(labels, pred)
    curves, quantiles = residual_distributions(pred)
    evaluation_figures(pred, targets, coverage, labels, summary, pairs, curves)
    for suffix, table in [("summary", summary), ("pairs", pairs), ("label_comparison", labels),
                          ("coverage_timing", coverage), ("residuals_by_quantile", quantiles)]:
        with atomic_path(RESULTS / f"q3_eval_{suffix}.csv") as tmp:
            table.to_csv(tmp, index=False, na_rep="NA")
    print("Reconciled six predictions per issue and all 60 held-out metric rows.")
    print(summary.to_string(index=False))
    print(coverage.loc[coverage.scope != "heat", ["scope", "coverage", "n_test_primary_and_aux"]].to_string(index=False))
    print(labels.loc[labels.scope == "equal_heat",
                     ["gas", "input", "common_MAE_primary", "common_MAE_curve"]].to_string(index=False))
    print("RMSE reversals (30 s due-time bins):")
    print(pairs.loc[pairs.ranking_reversal].to_string(index=False))
