import sys

sys.dont_write_bytecode = True

import json
from contextlib import ExitStack
import numpy as np
import pandas as pd
import common_q3 as c
from fusion_q3 import OUT as MODEL_DIR
import validation_q3 as validation
from models_q3 import scheduled

FIELDS = ("segment", "sequence", "match", "dest", "inside", "gas", "volume")
CONDITIONS = [(s, np.inf, False) for s in ("Mode A", "Clockless MoE", "Mode B")]
for mode in ("B+C", "A+C", "MoE+C"):
    CONDITIONS.extend((mode, p, False) for p in (60.0, 30.0, 15.0, 0.5))
    if mode == "B+C":
        CONDITIONS.extend([(mode, 120.0, False), (mode, 30.0, True)])


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def phase_indices(configs, period, shutoff=False):
    phases = [0.0] if np.isinf(period) else np.arange(4) * period / 4
    found = []
    for phase in phases:
        ix = [
            i
            for i, d in enumerate(configs)
            if (float(d["period"]), d["phase"], d["shutoff"]) == (period, phase, shutoff)
        ]
        validation.require(len(ix) == 1, f"Ambiguous cadence {period}, {phase}, {shutoff}")
        found.append(ix[0])
    return found


def evaluate():
    rows = []
    with ExitStack() as stack:
        frames = {
            k: stack.enter_context(np.load(MODEL_DIR / f"frames_mode_{k}.npz", allow_pickle=False))
            for k in ("a", "b")
        }
        configs = {k: json.loads(str(v["configs"])) for k, v in frames.items()}
        for h in c.IDS:
            frozen = stack.enter_context(c.frozen_frame(h))
            z = {k: frozen[k] for k in FIELDS}
            main = (z["segment"] == 0) & (z["match"] >= 0)
            constant = np.ptp(z["gas"][z["match"][main]], axis=0) == 0
            streams = {}
            for label, p, stop in CONDITIONS:
                kind, _, _, soft, observer = validation.MODES[validation.SOFT_PARENT.get(label, label)]
                key = soft if np.isinf(p) else observer
                if key not in streams:
                    streams[key] = frames[kind][f"h{h:02}_{key}"]
                predictions = (
                    streams[key][None] if np.isinf(p) else streams[key][phase_indices(configs[kind], p, stop)]
                )
                scores = [c.score_predictions(pred, z) for pred in predictions]
                for g, gas in enumerate(c.GASES):
                    row = dict(
                        condition=label, period=p, shutoff=stop, gas=gas, heat=h, phase_count=len(predictions)
                    )
                    for metric in (
                        "measured_mae",
                        "measured_rmse",
                        "tail5_mae",
                        "early_mae",
                        "middle_mae",
                        "late_mae",
                        "stop_mae",
                        "r2",
                    ):
                        row[metric] = np.mean([score[metric][g] for score in scores])
                    if constant[g]:
                        row["r2"] = np.nan
                    rows.append(row)
    detail = pd.DataFrame(rows)
    validation.require(
        len(detail) == len(CONDITIONS) * len(c.GASES) * len(c.IDS), "Incomplete final evaluation"
    )
    validation.require(np.isfinite(detail.measured_mae).all(), "Non-finite final measured MAE")
    keys = ["condition", "period", "shutoff", "gas"]
    metrics = [
        "measured_mae",
        "measured_rmse",
        "tail5_mae",
        "early_mae",
        "middle_mae",
        "late_mae",
        "stop_mae",
        "r2",
    ]
    summary = detail.groupby(keys, sort=False, dropna=False)[metrics].mean().reset_index()
    summary["n_heats"] = detail.groupby(keys, sort=False, dropna=False).size().to_numpy()
    validation.require((summary.n_heats == len(c.IDS)).all(), "Incomplete final heat groups")
    return detail, summary


def tables():
    detail, summary = evaluate()
    selected = detail[((detail.condition == "B+C") & (~detail.shutoff)) | (detail.condition == "Mode B")]
    matrix = np.empty((len(c.IDS), len(c.CADENCES), len(c.GASES)))
    for hi, h in enumerate(c.IDS):
        for pi, period in enumerate(c.CADENCES):
            label = "Mode B" if np.isinf(period) else "B+C"
            for gi, gas in enumerate(c.GASES):
                cell = selected[
                    (selected.heat == h)
                    & (selected.condition == label)
                    & (selected.period == period)
                    & (selected.gas == gas)
                ]
                validation.require(len(cell) == 1, "Missing cadence score")
                matrix[hi, pi, gi] = cell.measured_mae.iloc[0]
    recommendation = c.period_recommendation(matrix)
    cadence = pd.DataFrame(
        [
            dict(
                gas=gas,
                period=period,
                measured_mae=matrix[:, pi, gi].mean(),
                within=recommendation["within"][pi, gi],
                increase_pct=recommendation["mean_increase_pct"][pi, gi],
                qualifies=recommendation["qualifies"][pi, gi],
                longest=recommendation["longest"][gi],
                joint=recommendation["joint"],
            )
            for gi, gas in enumerate(c.GASES)
            for pi, period in enumerate(c.CADENCES)
        ]
    )
    # Average scheduled reads over the primary segment, phases, and heats.
    fractions = {}
    for period in c.CADENCES:
        heat_fractions = []
        phases = [0.0] if np.isinf(period) else np.arange(4) * period / 4
        for h in c.IDS:
            with c.frozen_frame(h) as frozen:
                primary = frozen["segment"] == 0
                n = len(primary)
                heat_fractions.append(
                    np.mean([scheduled(n, period, phase)[primary].mean() for phase in phases])
                )
        fractions[period] = np.mean(heat_fractions)
    cadence["read_fraction"] = cadence.period.map(fractions)
    cross = read(c.PROJECT / "results/q3_cross_heat.csv")
    coverage = read(c.PROJECT / "results/q3_coverage.csv")
    return detail, summary, cadence, cross, coverage


def figures(detail, summary, cadence, cross, coverage):
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
    )
    folder = c.PROJECT / "figures"
    folder.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.savefig(folder / f"fig_q3_{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    def label(k):
        mode, p, stop = k
        return f"{mode} (off)" if np.isinf(p) else f"{mode} {p:g} s" + (" shutoff" if stop else "")

    fig, axs = plt.subplots(1, 2, figsize=(11, 8), layout="constrained")
    for ax, gas in zip(axs, c.GASES):
        v = (
            summary[summary.gas == gas]
            .set_index(["condition", "period", "shutoff"])
            .reindex(pd.MultiIndex.from_tuples(CONDITIONS))
        )
        ax.barh(np.arange(len(v)), v.measured_mae, color="#3478a8")
        ax.invert_yaxis()
        ax.set(
            yticks=np.arange(len(v)),
            yticklabels=[label(k) for k in CONDITIONS],
            xlabel="Equal-heat measured MAE (m³/s)",
            title=gas,
        )
    save(fig, "final_mae")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, gas in zip(axs, c.GASES):
        v = cadence[cadence.gas == gas].set_index("period").reindex(c.CADENCES)
        ax.plot(np.arange(len(v)), v.measured_mae, marker="o", color="#3478a8")
        for i, p in enumerate(c.CADENCES):
            if p == v.loc[p, "longest"]:
                ax.scatter(i, v.loc[p, "measured_mae"], s=130, facecolors="none", edgecolors="#d87036")
        ax.set(
            xticks=np.arange(len(v)),
            xticklabels=[
                ("Off" if np.isinf(p) else f"{p:g} s") + f"\n{100 * v.loc[p, 'read_fraction']:.2f}%"
                for p in c.CADENCES
            ],
            ylabel="Equal-heat measured MAE (m³/s)",
            xlabel="Cadence and scheduled read fraction",
            title=gas,
        )
        ax.grid(axis="y", alpha=0.2)
    save(fig, "cadence")
    fig, axs = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
    regimes = list(validation.REGIMES)
    for ax, gas in zip(axs, c.GASES):
        v = (
            coverage[coverage.gas == gas]
            .set_index(["regime", "period"])
            .reindex(pd.MultiIndex.from_tuples(regimes))
        )
        ax.scatter(v.coverage, np.arange(len(v)), color="#3478a8")
        ax.axvline(0.9, color="#777777", ls="--")
        ax.set(
            yticks=np.arange(len(v)),
            yticklabels=[label((m, p, False)) for m, p in regimes],
            xlabel="Empirical coverage",
            title=gas,
        )
        ax.invert_yaxis()
    save(fig, "coverage")
    keys = [
        "single_median",
        "unweighted",
        "Administrative",
        "Cross_group",
        "optical_cluster",
        "clockless_moe",
        "global_pooled",
    ]
    names = [
        "Single-heat transfer",
        "Unweighted experts",
        "Administrative group",
        "Cross-group transfer",
        "Optical clusters",
        "Clockless MoE",
        "Global pooled",
    ]
    fig, axs = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for ax, gas in zip(axs, c.GASES):
        v = cross[(cross.heat == 0) & (cross.gas == gas)].set_index("model")
        ax.barh(np.arange(len(keys)), v.loc[keys, "mae"], color=["#999999"] * 5 + ["#4a9a77", "#3478a8"])
        lo, hi = v.loc[["single_Q25", "single_Q75"], "mae"]
        ax.hlines(0, lo, hi, color="black", lw=2)
        ax.plot([lo, hi], [0, 0], "|", color="black")
        ax.set(
            yticks=np.arange(len(keys)),
            yticklabels=names,
            xlabel="Equal-heat measured MAE (m³/s)",
            title=gas,
        )
        ax.invert_yaxis()
    save(fig, "cross_heat")


def main():
    outputs = tables()
    dest = c.PROJECT / "results"
    dest.mkdir(parents=True, exist_ok=True)
    for name, frame in zip(("final_by_heat", "final_metrics", "cadence"), outputs[:3]):
        frame.to_csv(dest / f"q3_{name}.csv", index=False)
    figures(*outputs)
    print("Final evaluation complete.")


if __name__ == "__main__":
    main()
