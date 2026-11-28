"""Paper figures and summary tables from the frozen Q3 outer-fold results."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from q3_data import ATTACHMENTS, GASES, Q3, RESULTS, atomic_path, require
from q3_evaluate import TOL_S
from q3_features import target_tables


EXAMPLE_ATT = 7  # 6C02059
NOW_S = 380.0
WINDOW_S = (300.0, 450.0)
WIDTH = 6.3
GAS_LABEL = {"CO2": "CO₂", "CO": "CO"}
SO_COLOR, O_COLOR, S_COLOR = "#0072B2", "#D55E00", "#009E73"
STYLE = {"font.family": "serif", "font.size": 9, "axes.titlesize": 9,
         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.frameon": False,
         "pdf.fonttype": 42}


def table_one(metrics):
    ids = ["att", "heat_no", "group", "n_pred", "coverage", "n_distinct"]
    table = metrics[ids].drop_duplicates().set_index("att", verify_integrity=True).sort_index()
    require(list(table.index) == list(ATTACHMENTS), "Expected ten held-out heats")
    wide = metrics.pivot(index="att", columns=["input", "gas"], values="MAE")
    for name in ("SO", "S", "O"):
        for gas in GASES:
            table[f"MAE_{name}_{gas}"] = wide[name, gas]
    for gas in GASES:
        table[f"delta_MAE_O_minus_SO_{gas}"] = wide["O", gas] - wide["SO", gas]
    numeric = table.select_dtypes("number")
    require(np.isfinite(numeric.to_numpy()).all(), "Missing numeric Table 1 cell")
    mean = numeric.mean().to_dict()
    table.loc["mean"] = {**mean, "heat_no": "", "group": ""}
    return table.reset_index()


def constant_reference(metrics):
    counts = metrics.loc[metrics.input == "SO"].set_index(["att", "gas"]).n_pred
    rows = []
    for fold in ATTACHMENTS:
        targets = target_tables(fold)
        test = targets.pop(fold)
        for gas in GASES:
            means = [np.nanmean(train[f"curve_{gas}"][train["has_train_label"]])
                     for train in targets.values()]
            truth = test[f"primary_{gas}"][test["has_primary_truth"]]
            require(len(truth) == counts.loc[fold, gas] and np.isfinite(truth).all()
                    and np.isfinite(means).all(), f"Reference label mismatch: fold {fold}, {gas}")
            rows.append((fold, gas, np.abs(truth - np.mean(means)).mean()))
    return pd.DataFrame(rows, columns=["att", "gas", "MAE_const"])


def forecast_lines(ax, rows):
    # The transport delay varies. Issue order need not be due-time order.
    for name, color, style in (("SO", SO_COLOR, "-"), ("O", O_COLOR, "--")):
        series = rows.loc[rows.input == name].sort_values(["d_s", "sequence"])
        ax.plot(series.d_s, series.y_pred, color=color, ls=style, lw=0.9, label=name)


def save_figure(fig, filename):
    try:
        with atomic_path(Q3 / "figures" / filename) as tmp:
            fig.savefig(tmp, format="pdf", metadata={"CreationDate": None, "ModDate": None})
    finally:
        plt.close(fig)


def complementarity(predictions, target):
    rows = predictions.loc[predictions.att == EXAMPLE_ATT]
    issue = target.loc[target.t_s == NOW_S]
    require(len(issue) == 1, "The fixed example issue is missing")
    now, horizon = NOW_S, issue.h_s.iloc[0]
    end = issue.d_s.iloc[0]
    require(WINDOW_S[0] < now < now + horizon < WINDOW_S[1], "Example horizon outside plot")
    issued = rows.loc[(rows.t_s <= now) & (rows.d_s > now) & (rows.d_s <= end)]
    matched = target.loc[target.has_primary_truth]
    matched = matched.drop_duplicates("matched_sequence").sort_values("matched_t_s")
    matched = matched.loc[matched.matched_t_s.between(*WINDOW_S)]
    past = matched.loc[matched.matched_t_s <= now]
    future = matched.loc[matched.matched_t_s > now]
    for gas in GASES:
        group = issued.loc[(issued.input == "SO") & (issued.gas == gas)]
        scored = group.loc[group.has_primary_truth]
        readings = future.loc[future.matched_t_s <= end, f"primary_{gas}"]
        print(f"Fig 1 {gas}: T={now:g} s, end={end:.6f} s, latest shown={past.matched_t_s.max():g} s, "
              f"SO issued={len(group)}, measured={len(scored)}, MAE={scored.error.abs().mean():.6f}, "
              f"mean signed error={scored.error.mean():.6f}, "
              f"later shown reading range=[{readings.min():.3f}, {readings.max():.3f}] m3/s")

    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.8), sharex=True)
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.14, top=0.85, hspace=0.15)
    for ax, gas in zip(axes, GASES):
        ax.axvspan(now, now + horizon, color=SO_COLOR, alpha=0.09, lw=0)
        ax.axvline(now, color="0.25", lw=0.8)
        ax.scatter(past.matched_t_s, past[f"primary_{gas}"], s=5, color="0.25",
                   linewidths=0, label="Matched readings by now")
        ax.scatter(future.matched_t_s, future[f"primary_{gas}"], s=5, color="0.7",
                   linewidths=0, label="Later readings")
        forecast_lines(ax, issued.loc[issued.gas == gas])
        ax.set_ylabel(f"{GAS_LABEL[gas]} (m³/s)")
        ax.set_xlim(*WINDOW_S)
        ax.margins(y=0.24)
    top = axes[0]
    last = past.iloc[-1]
    top.annotate(f"Latest shown reading\nsource ≈ {last.matched_t_s - horizon:.0f} s",
                 xy=(last.matched_t_s, last.primary_CO2), xycoords="data",
                 xytext=(0.025, 0.94), textcoords="axes fraction", va="top", fontsize=8,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1),
                 arrowprops=dict(arrowstyle="->", color="0.25", lw=0.65))
    top.text(now - 1, 1.02, f"Now {now:g} s", ha="right", transform=top.get_xaxis_transform())
    top.text(now + horizon / 2, 1.02, "Gas blind interval", ha="center",
             transform=top.get_xaxis_transform())
    bottom = axes[-1]
    arrow_coords = bottom.get_xaxis_transform()
    bottom.annotate("", xy=(end, 0.12), xytext=(now, 0.12), xycoords=arrow_coords,
                    arrowprops=dict(arrowstyle="->", lw=1.05, color="0.15"))
    bottom.text((now + end) / 2, 0.15, f"Issue {now:g} → due {end:.1f} s", fontsize=7,
                transform=arrow_coords, ha="center")
    axes[-1].set_xlabel("Calibrated receipt time (s)")
    handles, labels = top.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8)
    save_figure(fig, "q3_fig1_complementarity.pdf")


def all_heat_forecasts(predictions, metrics, targets):
    mae = metrics.set_index(["att", "input", "gas"]).MAE
    limits = {}
    for gas, group in predictions.groupby("gas"):
        lower = min(0., group.y_primary.min(), group.y_pred.min())
        upper = max(group.y_primary.max(), group.y_pred.max())
        pad = (upper - lower) * .04
        limits[gas] = (lower - pad, upper + pad)
    fig, axes = plt.subplots(5, 4, figsize=(WIDTH, 7.3))
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.075, top=0.90, hspace=0.95, wspace=0.38)
    for i, att in enumerate(ATTACHMENTS):
        for j, gas in enumerate(GASES):
            ax = axes[i // 2, 2 * (i % 2) + j]
            rows = predictions.loc[(predictions.att == att) & (predictions.gas == gas)]
            primary = rows.loc[(rows.input == "SO") & rows.has_primary_truth]
            # Between consecutive raw receipt times no eligible reading can lie
            # within ±0.5 s of a due time in this open interval.
            times = targets[att].t_s.to_numpy()
            gaps = np.flatnonzero(np.diff(times) > 2 * TOL_S)
            for k in gaps:
                ax.axvspan(times[k] + TOL_S, times[k + 1] - TOL_S, color="0.90", lw=0, zorder=0)
            ax.scatter(primary.d_s, primary.y_primary, color="0.68", s=2, linewidths=0,
                       label="Matched analyser reading")
            forecast_lines(ax, rows)
            ax.set_ylim(*limits[gas])
            so, oxygen = mae.loc[att, "SO", gas], mae.loc[att, "O", gas]
            ax.set_title(f"Att {att} {GAS_LABEL[gas]}\nMAE SO {so:.2f} / O {oxygen:.2f}",
                         fontsize=7.5, pad=3)
            ax.locator_params(axis="both", nbins=3)
            ax.tick_params(labelsize=7, pad=1.5, length=2.5)
    fig.supxlabel("Due time (s)", fontsize=9, y=0.022)
    fig.supylabel("Flow (m³/s)", fontsize=9, x=0.012)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Patch(facecolor="0.90"))
    fig.legend(handles, labels + ["No raw match within ±0.5 s"], loc="upper center", ncol=2, fontsize=8)
    save_figure(fig, "q3_fig2_loho_all10.pdf")


def mae_by_heat(metrics, summary, pairs):
    fig, axes = plt.subplots(2, 2, figsize=(7.7, 7.0), sharey=True)
    fig.subplots_adjust(left=.09, right=.97, bottom=.08, top=.92, hspace=.38, wspace=.14)
    styles = [("SO", SO_COLOR, "o", -.20), ("S", S_COLOR, "^", 0.), ("O", O_COLOR, "s", .20)]
    ticks = [*ATTACHMENTS, 11]
    for (left, right), gas in zip(axes, GASES):
        means = summary.loc[summary.gas == gas].set_index("input")
        for name, color, marker, offset in styles:
            group = metrics.loc[(metrics.input == name) & (metrics.gas == gas)].sort_values("att")
            mean = means.loc[name]
            left.plot([*group.MAE, mean.MAE], np.array(ticks) + offset, lw=0, marker=marker,
                      color=color, ms=4, label=name)
            worst = group.loc[group.MAE == mean.worst_MAE]
            left.scatter(worst.MAE, worst.att + offset, facecolors="none", edgecolors=color, s=65, lw=.7)
            if name != "O":
                diffs = pairs.loc[(pairs.input == name) & (pairs.gas == gas)].sort_values("att")
                ymean = 11 + offset
                right.hlines(ymean, mean.loo_min, mean.loo_max, color=color, lw=2)
                right.plot([mean.loo_min, mean.loo_max], [ymean, ymean], "|", color=color, ms=7)
                right.plot([*diffs.delta_MAE, mean.mean_delta], np.array(ticks) + offset,
                           lw=0, marker=marker, color=color, ms=4)
        left.set_title(f"{GAS_LABEL[gas]}   Measured MAE")
        right.set_title(f"O−SO: {int(means.loc['SO', 'improved'])}/10 improved    "
                        f"O−S: {int(means.loc['S', 'improved'])}/10 improved", fontsize=8)
        left.set(xlabel="MAE (m³/s)", ylabel="Attachment")
        so = means.loc["SO"]
        right.set_xlabel(f"Paired gain over O (m³/s)\nO−SO omission range [{so.loo_min:.3f}, {so.loo_max:.3f}]",
                         fontsize=8)
        right.axvline(0, color="0.45", lw=.7, zorder=0)
        left.set_yticks(ticks, [*map(str, ATTACHMENTS), "Mean"])
        for ax in [left, right]:
            ax.axhline(10.5, color="0.75", lw=.6)
            ax.set_ylim(11.6, .4)
            ax.grid(axis="x", color="0.90", lw=.5)
            ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.extend([Line2D([], [], marker="o", mfc="none", mec="0.4", ls="none"),
                    Line2D([], [], color="0.35", lw=2)])
    fig.legend(handles, labels + ["Worst heat", "Range of means omitting one heat"],
               loc="upper center", ncol=5, fontsize=8)
    save_figure(fig, "q3_fig3_mae_by_heat.pdf")


def residual_ecdf(curves):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.25), sharey=True, layout="constrained")
    half_width = {"CO2": 12., "CO": 40.}
    for ax, gas in zip(axes, GASES):
        limit = half_width[gas]
        tails = []
        for name, color, style in [("SO", SO_COLOR, "-"), ("O", O_COLOR, "--"), ("S", S_COLOR, ":")]:
            x, cdf = curves[gas, name]
            # F(lower-) + 1 - F(upper) excludes observations exactly on either limit.
            before = np.r_[0., cdf]
            left = before[x.searchsorted(-limit, side="left")]
            right = 1. - before[x.searchsorted(limit, side="right")]
            tails.append(f"{name} {100 * (left + right):.2f}%")
            xmin, xmax = min(-limit, x[0]), max(limit, x[-1])
            ax.step(np.r_[xmin, x, xmax], np.r_[0., cdf, 1.], where="post", color=color, ls=style, label=name)
        ax.axvline(0, color="0.5", lw=.7)
        ax.set(title=GAS_LABEL[gas], xlim=(-limit, limit), ylim=(-.015, 1.015),
               xlabel="Forecast − measured (m³/s)")
        ax.text(.5, -.23, "Outside x limits (heat-equal)\n" + "   ".join(tails),
                transform=ax.transAxes, va="top", ha="center", fontsize=8)
    axes[0].set_ylabel("Heat-equal cumulative fraction")
    axes[0].legend(loc="lower right")
    save_figure(fig, "q3_fig4_residual_ecdf.pdf")


def coverage_timing(coverage):
    rows = coverage.loc[coverage.scope == "heat"].sort_values("att")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.7, 4.8), sharex=True)
    fig.subplots_adjust(left=.10, right=.98, bottom=.10, top=.84, hspace=.38)
    bars = [("n_q_back_nan", "Insufficient flow history", "#4B4B4B"),
            ("n_beyond_end", "Due after segment", "#D99035"),
            ("n_no_observed", "No reading in tolerance", "#A889AC"),
            ("n_test_scored", "Scored", "#71A6C4")]
    lower = np.zeros(len(rows))
    for col, label, color in bars:
        pct = 100 * rows[col] / rows.n_rows
        top.bar(rows.att, pct, bottom=lower, color=color, label=label, width=.78)
        lower += pct.to_numpy()
    for row in rows.itertuples():
        top.text(row.att, 102, f"{int(row.n_test_scored)}/{int(row.n_distinct_observed)}",
                 ha="center", va="bottom", fontsize=7)
        top.text(row.att, 112, f"+{int(row.n_segment1_excluded)}", ha="center", fontsize=7)
    top.set(ylabel="Main-blow rows (%)", ylim=(0, 122), yticks=[0, 25, 50, 75, 100])
    top.set_title("Above bars: scored issues / distinct readings; + rows outside segment 0", fontsize=8)
    handles, labels = top.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .985), ncol=4, fontsize=8)
    bottom.vlines(rows.att, rows.delta_min_s, rows.delta_max_s, color=SO_COLOR)
    bottom.scatter(rows.att, rows.delta_median_s, color=SO_COLOR, s=20, zorder=3)
    for y in [-TOL_S, 0., TOL_S]:
        bottom.axhline(y, color="0.5", lw=.7, ls="--" if y else ":")
    bottom.set(xlabel="Attachment", ylabel="Match deviation (s)", xticks=list(ATTACHMENTS),
               yticks=[-.5, -.25, 0, .25, .5], ylim=(-.56, .56))
    bottom.set_title("Matched minus due time: median and full range", fontsize=8)
    save_figure(fig, "q3_fig5_coverage_timing.pdf")


def evaluation_figures(pred, targets, coverage, labels, summary, pairs, curves):
    plotted = pred.loc[pred.input.isin(["SO", "O"])]
    metrics = labels.loc[labels.scope == "heat"]
    with plt.rc_context(STYLE):
        complementarity(plotted, targets[EXAMPLE_ATT])
        all_heat_forecasts(plotted, metrics, targets)
        mae_by_heat(metrics, summary, pairs)
        residual_ecdf(curves)
        coverage_timing(coverage)


def run_plots():
    from q3_evaluate import run_evaluation

    run_evaluation()
    # Preserve the original plots entry point's two legacy table outputs.
    metrics = pd.read_csv(RESULTS / "q3_metrics_by_heat.csv")
    for frame, name in ((table_one(metrics), "q3_table1.csv"),
                        (constant_reference(metrics), "q3_reference_constant.csv")):
        with atomic_path(RESULTS / name) as tmp:
            frame.to_csv(tmp, index=False)
