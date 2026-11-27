"""Render the continuous trajectories and C2 validation at 300 DPI."""
from dataclasses import replace
from pathlib import Path
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from data_io_q2 import PACKAGE
from delay_q2 import Plug, Transport
from mechanisms_q2 import _stage
from reconstruct_q2 import R2_baseline, gas_fit, plateau_samples
from validate_q2 import SCENARIOS, delay_lookup, run_validation


FIGURES = PACKAGE / "figures"
OVERVIEWS = (
    "fig_q2_01_all10_6curves_overlay.png",
    "fig_q2_02_outlier_step_and_clock_diagnostics.png",
    "fig_q2_03_vo2_gas_relationships.png",
    "fig_q2_04_dynamic_delay_tau_q.png",
    "fig_q2_05_validation_loho_synthetic_spectral.png",
    "fig_q2_06_onset_and_alignment_validation.png",
)
FIGURE_NAMES = OVERVIEWS

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8.0, "figure.titlesize": 12.5,
    "figure.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.facecolor": "white", "figure.facecolor": "white",
    "axes.unicode_minus": False, "mathtext.fontset": "dejavusans",
})

COLORS = dict(raw="#6E7B8B", main="#0B559F", baseline="#D95F02", gap="#B2182B",
              o2="#1B9E77", co2="#0B559F", co="#D95F02", purple="#8E44AD", teal="#16A085")
SERIES = {
    "q_O2": ("O2 flow", "m3/s", COLORS["o2"]),
    "V_O2": ("Cumulative O2", "m3", COLORS["o2"]),
    "q_CO2": ("CO2 flow", "m3/s", COLORS["co2"]),
    "q_CO": ("CO flow", "m3/s", COLORS["co"]),
    "Q_CO2": ("Cumulative CO2", "m3", COLORS["co2"]),
    "Q_CO": ("Cumulative CO", "m3", COLORS["co"]),
}
STAGES = ("I", "II", "III")
HEAT_COLORS = plt.get_cmap("tab10").colors
TIME_LABEL = "Physical time (s)"
OVERVIEW_TIME_LABEL = "Physical time (s). Post-break segments are offset for display."
MODELS = {
    "D1_plug": "D1 plug", "C2_exp": "C2 exponential", "D2_lin": "D2 linear",
    "Quantile-PWL": "Quantile PWL", "stage_progress_only": "Stage progress",
    "D3_fallback_group": "D3 group (dormant)", "shared_delay_group_gain": "Shared delay, group gain",
}


def save(fig, name):
    path = FIGURES / name
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=r"Glyph .* missing from font")
            warnings.filterwarnings("error", message=r"constrained_layout not applied.*")
            with open(temp, "wb") as stream:
                fig.savefig(stream, dpi=300, format="png")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
        plt.close(fig)


def panel(ax, title, x=None, y=None):
    ax.set_title(title, loc="left", pad=6)
    ax.set(xlabel=x, ylabel=y)
    ax.grid(axis="y", color="#DDE2E8", linewidth=.55, alpha=.85)
    ax.set_axisbelow(True)


def line(color, label, **kwargs):
    return Line2D([], [], color=color, label=label, **kwargs)


OVERLAY_SERIES = (
    ("q_O2", "O2 flow (q_O2)", "m³/s"),
    ("V_O2", "Cumulative O2 (V_O2)", "m³"),
    ("q_CO2", "CO2 flow (q_CO2)", "m³/s"),
    ("Q_CO2", "Cumulative CO2 (Q_CO2)", "m³"),
    ("q_CO", "CO flow (q_CO)", "m³/s"),
    ("Q_CO", "Cumulative CO (Q_CO)", "m³"),
)


def timed_data(segments):
    offset = 0.
    for s in segments:
        yield s, offset
        offset += s.t_phys[-1] + 8.


def all10_curves_overlay(run, heats):
    fig, axes = plt.subplots(3, 2, figsize=(13.6, 9.6), sharex=True, layout="constrained")
    common_end = min(run.trajectories[att, 0]["t_phys"].iloc[-1] for att in heats)
    t_grid = np.arange(0., common_end + 1e-9, .5)
    att6 = heats[6][0]
    gap_spans = [(att6.t_phys[i], att6.t_phys[i + 1]) for i in np.flatnonzero(att6.gap_after)]
    for ax, (name, title, units) in zip(axes.flat, OVERLAY_SERIES, strict=True):
        panel(ax, title, y=units)
        for lo, hi in gap_spans:
            ax.axvspan(lo, hi, color=COLORS["gap"], alpha=.14, linewidth=0, zorder=0)
        stacked = []
        for att, segments in heats.items():
            color = HEAT_COLORS[att - 1]
            for s, offset in timed_data(segments):
                frame = run.trajectories[s.att, s.segment_id]
                t = frame["t_phys"].to_numpy()
                y = frame[name].where(frame["observed_mask"]).to_numpy(dtype=float)
                if s.segment_id == 0:
                    ax.plot(t, y, color=color, linewidth=1.15, alpha=.80, zorder=2)
                    stacked.append(np.interp(t_grid, t, y, left=np.nan, right=np.nan))
                else:
                    ax.plot(t + offset, y, color=color, linestyle="--", linewidth=1.20, alpha=.88, zorder=3)
                    ax.scatter(t[0] + offset, y[0], color=color, s=13, zorder=4)
        matrix = np.asarray(stacked, dtype=float)
        valid = np.sum(np.isfinite(matrix), axis=0) >= 9
        median = np.full(len(t_grid), np.nan)
        median[valid] = np.nanmedian(matrix[:, valid], axis=0)
        ax.plot(t_grid, median, color="#1E242B", linewidth=2.05, zorder=5)
        ax.margins(x=.02)
    handles = [line(HEAT_COLORS[att - 1], f"Att {att:02d} ({segments[0].heat_no})", lw=1.6)
               for att, segments in heats.items()]
    handles.extend([
        line("#1E242B", "10-heat median (seg 0)", lw=2.2),
        line("#444444", "Post-break seg 1 (dashed)", ls="--", lw=1.4),
    ])
    fig.get_layout_engine().set(rect=(.01, 0, .99, .895))
    fig.suptitle("Q2 Continuous Oxygen and Flue-Gas Trajectories Overlaid Across All 10 Heats", y=.985)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .958),
               ncols=6, frameon=False, fontsize=8.1, columnspacing=1.0, handlelength=1.8)
    fig.supxlabel("Physical time t_phys (s). Dashed tails show Att 05 / 07 post-break seg 1 offset by +8 s; pink shading marks Att 06 masked gap.",
                  fontsize=9.2)
    save(fig, OVERVIEWS[0])


def reconstruction_diagnostics(run, heats):
    fig, axes = plt.subplots(3, 3, figsize=(14.6, 9.8), layout="constrained")
    fig.suptitle("Q2 Step Fidelity, Burst Replay and Physical Clock Diagnostics")
    a, b, c, d, e, f, g, h, i = axes.flat
    s = heats[1][0]
    samples = plateau_samples(s.t_phys, s.co2)
    center = np.mean(s.t_phys[1401:1403])
    t = np.linspace(center - 9, center + 9, 501)
    panel(a, "Att 01 | CO2 step at rows 1401 | 1402", "Time from step midpoint (s)", "CO2 (m3/s)")
    use = abs(s.t_phys - center) <= 9
    a.step(s.t_phys[use] - center, s.co2[use], where="mid", color=COLORS["raw"], label="Raw")
    for refined, color, label in ((False, COLORS["baseline"], "Uniform"),
                                  (True, COLORS["main"], "Refined")):
        a.plot(t - center, gas_fit(s.t_phys, samples, refined)(t), color=color, label=label)
    a.axvline(0, color=COLORS["gap"], linestyle=":", lw=.8)
    a.legend(loc="lower right", frameon=False)

    s = heats[10][0]
    samples = plateau_samples(s.t_phys, s.co2)
    midpoint, values, starts, _ = samples
    case = next(r for r in run.reconstruction[10]["co2"]["bursts"]
                if r["length"] == 3 and r["kind"] == "spike")
    indices = (np.asarray(case["sites"])[:, None] + np.arange(3)).ravel()
    injured = values.copy()
    injured[indices] += 12
    injured_raw = injured[np.searchsorted(starts, s.t_phys, side="right") - 1]
    replay = plateau_samples(s.t_phys, injured_raw)
    damaged_r1 = gas_fit(s.t_phys, replay, run.reconstruction[10]["refinement"][1])
    damaged_r2 = R2_baseline(replace(s, co2=injured_raw))
    base_r2 = R2_baseline(s, damaged_r2["t"])
    local_error = abs(np.interp(midpoint[indices], damaged_r2["t"], damaged_r2["co2"] - base_r2["co2"]))
    strongest = case["sites"][np.argmax(local_error) // 3]
    center = midpoint[strongest + 1]
    t = np.linspace(center - 10, center + 10, 501)
    use = abs(s.t_phys - center) <= 10
    panel(b, "Att 10 | injected 3-update CO2 spike", "Time from burst center (s)", "CO2 (m3/s)")
    b.step(s.t_phys[use] - center, injured_raw[use], where="mid", color=COLORS["raw"], label="Injected")
    b.plot(t - center, run.fits[10, 0].co2(t), color="#333333", linestyle="--", label="Clean R1")
    b.plot(t - center, damaged_r1(t), color=COLORS["main"], label="Replay R1")
    b.plot(t - center, np.interp(t, damaged_r2["t"], damaged_r2["co2"]),
           color=COLORS["baseline"], label="Replay R2")
    b.legend(loc="upper left", frameon=False)

    panel(c, "CO2 spike replay by burst width", "Updates per burst", "Replay RMSE (m3/s)")
    for scope, linestyle, label in (("att10_bursts", "--", "Att 10"), ("all_heat_bursts", "-", "All 10")):
        records = [run.summary["reconstruction"][scope][f"co2_spike_{n}"] for n in (1, 2, 3)]
        for model, color in (("R1", COLORS["main"]), ("R2", COLORS["baseline"])):
            c.plot([1, 2, 3], [r[f"replay_rmse_{model}"] for r in records],
                   color=color, linestyle=linestyle, marker="o", ms=3, label=f"{label} {model}")
    c.set(xticks=[1, 2, 3])
    c.legend(loc="upper left", ncols=2, frameon=False)

    s = heats[5][0]
    idx = np.flatnonzero(s.clock.jump)
    rows = s.row_id[s.clock.updates[idx + 1]]
    panel(d, "Att 05 | 15 large oxygen updates", "Zero-based update-ending row", "Duration (s)")
    d.vlines(rows, s.clock.dt_lo[idx], s.clock.dt_hi[idx], color=COLORS["gap"], lw=1.1, label="Tick bounds")
    d.scatter(rows, s.clock.dt[idx], color=COLORS["main"], s=15, label="Clock estimate", zorder=3)
    d.legend(loc="upper right", frameon=False)

    deletion = run.summary["clock_deletion"]["by_run"]
    panel(e, "Blind clock deletion | 126 runs", "Attachment", "Correct rounded ticks (%)")
    for att in sorted({r["att"] for r in deletion}):
        val = [100 * r["tick_accuracy"] for r in deletion if r["att"] == att]
        e.scatter(att + np.linspace(-.14, .14, len(val)), val, s=12, alpha=.65, color=COLORS["main"])
    e.set(xticks=[1, 2, 3, 4, 6, 7, 8, 9, 10])
    e.set_ylim(top=100.4)

    panel(f, "Att 05 | integer gap sensitivity", "Zero-based update-ending row", "Lag change (s)")
    gap = run.summary["gap_sensitivity"]["cases"]
    for row in rows:
        matches = [r for r in gap if r["update_ending_row"] == row]
        f.vlines(row, min(r["lag_delta_min_s"] for r in matches),
                 max(r["lag_delta_max_s"] for r in matches), color=COLORS["gap"], lw=1.5)
    f.axhline(0, color=COLORS["raw"], lw=.8)

    panel(g, "CO leakage through last pre-onset row", "Attachment", "Peak CO (m3/s)")
    peaks = [run.reconstruction[att]["co"]["pre_onset_peak"] for att in heats]
    g.bar(list(heats), peaks, color=COLORS["main"], alpha=.85)
    g.axhline(.1, color=COLORS["gap"], linestyle="--", lw=1., label="Onset threshold")
    g.set(xticks=list(heats), ylim=(0, .128))
    g.legend(loc="upper center", frameon=False)

    s = heats[8][0]
    for ax, gas, color in ((h, "co2", COLORS["co2"]), (i, "co", COLORS["co"])):
        raw = getattr(s, gas)
        first = np.flatnonzero(raw > .01)[0]
        end = s.t_phys[first] + 2
        t = np.linspace(0, end, 401)
        use = s.t_phys <= end
        panel(ax, f"Att 08 | {gas.upper()} near-floor retention", TIME_LABEL, f"{gas.upper()} (m3/s)")
        ax.axvspan(0, s.t_phys[first - 1], color="#E5EDF4", alpha=.9, label="Initial floor rows")
        ax.scatter(s.t_phys[use], raw[use], s=9, color=COLORS["raw"], label="Raw")
        ax.plot(t, getattr(run.fits[8, 0], gas)(t), color=color, label="R1 continuous")
        ax.legend(loc="upper left", frameon=False)
    save(fig, OVERVIEWS[1])


def mechanism_plot(run, heats):
    fig = plt.figure(figsize=(15.8, 11.5), layout="constrained")
    spec = fig.add_gridspec(4, 4, height_ratios=[1,.66,1,1])
    axes = [fig.add_subplot(spec[j,k]) for j in (0,2) for k in range(4)]
    slope, pvalues = fig.add_subplot(spec[3, :2]), fig.add_subplot(spec[3, 2:])
    fig.suptitle("Oxygen-response curves across heats and source-time mechanisms")
    s, m, f = heats[1][0], run.mechanisms[0], run.fits[1, 0]
    v = m["V_src"]
    origin, end = f.o2.volume(s.t_phys[[0, -1]])
    boundaries = [origin + 450, origin + .85 * (end - origin)]
    stage = _stage(v, origin, end - origin)
    response = run.summary["relations"]
    for j, (ax, target) in enumerate(zip(axes, ("q_CO2","q_CO","Q_CO2","Q_CO"))):
        panel(ax, target, "Incremental oxygen (m³)", "m³/s" if j<2 else "m³")
        for i in heats:
            frame = run.trajectories[i,0]
            x = frame.V_O2-frame.V_O2.iloc[0]
            ax.plot(x, frame[target].where(frame.observed_mask), color=COLORS["raw"], alpha=.35, lw=.8)
        curve = [r for r in response["primary_curve"] if r["x"]<=3300]
        ax.plot([r["x"] for r in curve],[r[target] for r in curve],color=COLORS["main"],label="Heat median")
        ax.set_xlim(0,3300)
        ax.legend(frameon=False)
        bar = fig.add_subplot(spec[1,j])
        scores = {r["model"]:r["macro_mae"] for r in response["summary"] if r["target"]==target and r["dx"]==100}
        labels = ["Oxygen","Integral","Time","Affine"]
        bar.bar(labels,[scores[k] for k in ("oxygen_curve","integrated_oxygen_curve","time_curve","oxygen_affine")],
                color=[COLORS["main"],COLORS["teal"],COLORS["raw"],COLORS["baseline"]])
        panel(bar,"Held-out heat MAE",None,"m³/s" if j<2 else "m³")
    for ax, title, y, observed, fit in (
        (axes[4], "Source carbon flux", "q_C,gas x Jacobian (m3/s)", m["q_C_gas"] * m["jacobian"],
         m["decomposition"]["carbon_source_fit"]),
        (axes[5], "Post-combustion ratio", "PCR", m["PCR"], m["decomposition"]["PCR_fit"]),
        (axes[6], "Apparent conversion gain", "eta_O (m3/m3)", m["eta_instantaneous"], m["eta_fit"]),
    ):
        panel(ax, f"Att 01 | {title}", "V_src (m3)", y)
        ax.plot(v, observed, color=COLORS["raw"], alpha=.62, lw=.8, label="Aligned")
        ax.plot(v, fit, color=COLORS["main"], lw=1.5, label="Fitted")
        for boundary in boundaries:
            ax.axvline(boundary, color=COLORS["gap"], linestyle=":", lw=.8)
        for idx, label in enumerate(STAGES, 1):
            ax.text(np.mean(v[stage == idx]), .95, label, ha="center", va="top",
                    transform=ax.get_xaxis_transform(), color="#333333", fontsize=8)
        ax.set_ylim(top=ax.get_ylim()[1] * 1.18)
    axes[4].legend(loc="lower center", ncols=2, frameon=False)
    ax = axes[7]
    detail = run.calculus[1, 0]
    panel(ax, "Att 01 | dQ_C/dV identity", "V_src (m3)", "Absolute error (m3/m3)")
    error = abs(detail["numerical"] - detail["analytic"])
    positive = error > 0
    ax.semilogy(detail["V_src"][positive], error[positive], ".", ms=2, color=COLORS["main"])
    ax.axhline(m["calculus"]["p99"], color=COLORS["baseline"], ls="--", lw=1.1, label="99th percentile")
    ax.legend(loc="lower right", frameon=False)

    panel(slope, "Stage-detrended Newey-West slopes", "Attachment", "Slope and 95% HAC interval")
    panel(pvalues, "Stage-detrended inference", "Attachment", "p-value")
    for stage_index, color in enumerate((COLORS["o2"], COLORS["main"], COLORS["baseline"]), 1):
        valid = [(row["att"], row["stages"][stage_index]["hac"]) for row in run.mechanisms
                 if not row["segment_id"] and row["stages"][stage_index]["hac"]["status"] == "estimated"]
        x = np.asarray([att for att, _ in valid]) + (stage_index - 2) * .23
        slope.errorbar(x, [r["slope"] for _, r in valid], [1.96 * r["se"] for _, r in valid],
                       color=color, fmt="o", linewidth=.9, ms=3, capsize=2, label=f"Stage {STAGES[stage_index-1]}")
        for field, marker, filled in (("p_hac", "o", True), ("block_shift_p", "s", False)):
            pvalues.scatter(x, [r[field] for _, r in valid], marker=marker, s=19, color=color,
                            facecolors=color if filled else "none", linewidths=.8)
    slope.axhline(0, color=COLORS["raw"], lw=.8)
    y0, y1 = slope.get_ylim()
    slope.set_ylim(y0, y1 + (y1 - y0) * .17)
    slope.legend(loc="upper center", ncols=3, frameon=False)
    pvalues.axhline(.05, color=COLORS["gap"], linestyle="--", lw=.9)
    pvalues.set_ylim(-.035, 1.15)
    pvalues.legend(handles=[line("#444444", "HAC", marker="o", ls="", ms=4),
                            line("#444444", "Block shift", marker="s", ls="", ms=4,
                                 markerfacecolor="none")], loc="upper center", ncols=2, frameon=False)
    for ax in (slope, pvalues):
        ax.set(xticks=list(heats), xlim=(.52, 10.48))
    save(fig, OVERVIEWS[2])


def delay_plot(run):
    fig = plt.figure(figsize=(15.2, 12.8), layout="constrained")
    spec = fig.add_gridspec(4, 3)
    tau, dynamic = fig.add_subplot(spec[0, :2]), fig.add_subplot(spec[0, 2])
    matched, counts, v_eff = [fig.add_subplot(spec[1, j]) for j in range(3)]
    other_profiles = [fig.add_subplot(spec[2, j]) for j in range(3)]
    fig.suptitle("Q2 Dynamic Delay Laws, Clock Sensitivity and Identification Profiles")
    q = np.linspace(1.85, 5., 500)
    table = delay_lookup(q, run.delay_fit, run.bootstrap)
    panel(tau, "All-heat flow-to-delay lookup", "O2 flow (m3/s)", "Lag (s)")
    tau.axvspan(1.85, 4, color="#E6E9ED", label="Model-dependent extrapolation", zorder=0)
    tau.fill_between(q, table["D1_plug_bootstrap_95_low_s"], table["D1_plug_bootstrap_95_high_s"],
                     color="#6BAED6", alpha=.33, label="D1 bootstrap 95% (500)")
    tau.fill_between(q, table["quantile_PWL_p10_s"], table["quantile_PWL_p90_s"],
                     color=COLORS["purple"], alpha=.10, label="PWL p10-p90")
    for column, color, style, label in (
        ("D1_plug_tau_ss_s", COLORS["main"], "-", "D1 steady"),
        ("D1_plug_FOPDT_half_step_s", COLORS["main"], "--", "D1 FOPDT half-step"),
        ("D2_lin_s", COLORS["baseline"], "-", "D2 linear"),
        ("C2_exp_s", COLORS["o2"], "-.", "C2 exponential"),
        ("quantile_PWL_p50_s", COLORS["purple"], ":", "PWL median"),
    ):
        tau.plot(q, table[column], color=color, linestyle=style, lw=1.45, label=label)
    tau.set(xlim=(1.85, 5.))
    tau.legend(loc="upper right", ncols=2, frameon=False)

    p = Plug(**run.delay_fit["D1_plug"])
    t = run.trajectories[1, 0]["t_phys"].to_numpy()
    mapping = Transport(run.fits[1, 0].o2).table(t, p)
    panel(dynamic, "Att 01 | realized transport on a dynamic blow", "Detector time (s)", "Lag (s)")
    dynamic.plot(t, mapping["realized_lag"], label="Integral transport", color=COLORS["main"])
    dynamic.plot(t, mapping["tau_ss"], label="Steady lag at source flow",
                 color=COLORS["baseline"], linestyle="--")
    dynamic.plot(t, mapping["effective_half_response_lag"], label="With mixing half-time",
                 color=COLORS["o2"], linestyle=":")
    dynamic.set_xlim(max(0, t[mapping["valid"]][0] - 12), 330)
    dynamic.legend(loc="best", frameon=False)

    rows = run.summary["dual_clock_window_ncc"]["matched_and_unmatched_excluding_up1"]
    panel(matched, "Dual-clock event NCC | lag estimates", "Window width (s)", "Equal-heat mean lag (s)")
    panel(counts, "Dual-clock event NCC | resolved support", "Window width (s)", "Event pairs")
    for clock, color, sign in (("t_phys", COLORS["main"], 1), ("t_nominal", COLORS["baseline"], -1)):
        selected = [r for r in rows if r["clock"] == clock]
        width = np.asarray([r["window"] for r in selected])
        for field, ls, label in (("equal_heat_mean_s", "-", "matched"),
                                 ("unmatched_equal_heat_mean_s", "--", "unmatched")):
            matched.plot(width, [r[field] if r[field] is not None else np.nan for r in selected],
                         color=color, linestyle=ls, marker="o", ms=3, label=f"{clock} {label}")
        counts.bar(width + sign * 4, [r["matched_n"] for r in selected], width=7, color=color,
                   alpha=.8, label=clock)
        counts.bar(width + sign * 4, [r["unmatched_n"] for r in selected], width=7, color=color,
                   alpha=.3, bottom=[r["matched_n"] for r in selected])
    matched.legend(loc="best", frameon=False)
    counts.set(ylim=(0, max(r["resolved_n"] for r in rows) * 1.35))
    counts.legend(title="Light portion = unmatched", loc="upper center", ncols=2, frameon=False)
    for ax in (matched, counts):
        ax.set(xticks=[60, 90, 120, 150])

    def profile(ax, points, title, xlabel, x_zero=None):
        x, loss = np.asarray(points).T
        panel(ax, title, xlabel, "Profiled RMSE (m3/s)")
        ax.plot(x, loss, color=COLORS["main"], marker=".", ms=3, lw=.9)
        if x_zero is not None:
            ax.axvline(x_zero, color=COLORS["gap"], ls=":", lw=.9)

    profile(v_eff, run.delay_fit["D1_profile_V_eff"], "D1 effective-volume profile", "V_eff (m3)", 0)
    profiles = run.summary["bootstrap"]["profiles"]
    for ax, key, title, xlabel, zero in zip(
        other_profiles, profiles, ("D1 main-blow profile", "D1 flow-effect profile", "D1 low-flow profile"),
        ("tau(4.74) (s)", "tau(4.35) - tau(4.74) (s)", "tau(2.35) (s)"), (None, 0, None), strict=True,
    ):
        profile(ax, profiles[key], title, xlabel, zero)
    for j, gas in enumerate(("co2","co","combined")):
        ax = fig.add_subplot(spec[3,j])
        rows = [r for r in run.summary["unconstrained_lag"]["bins"] if r["width_s"]==150
                and r["subset"]=="all" and r["channel"]==gas and r["n_windows"]]
        for r in rows:
            x, y = r["typical_q"], r["lag_median"]
            ax.errorbar(x,y,yerr=[[y-r["lag_p25"]],[r["lag_p75"]-y]],fmt="o",color=COLORS["co"],capsize=4)
            ax.annotate(f'{r["n_windows"]} / {r["boundary_rate"]:.0%}',(x,y),xytext=(0,10),
                        textcoords="offset points",ha="center",fontsize=8)
        q_obs = np.linspace(3.4,4.85,100)
        ax.plot(q_obs,p.tau(q_obs),color=COLORS["main"],label="D1 steady")
        ax.legend(frameon=False)
        ax.set(xlim=(3.3,5.),ylim=(0,91))
        panel(ax,f"{gas.upper()} | windows / endpoint hits","Window mean oxygen (m³/s)","Lag and heat IQR (s)")
    save(fig, OVERVIEWS[3])


def validation_plot(run):
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), layout="constrained")
    fig.suptitle("Q2 Held-Out Delay Validation, Synthetic Recovery and Spectral Corroboration")
    a, b, c, d, e, f = axes.flat
    frame = run.loho
    panel(a, "Primary frozen-support LOHO", "Paired RMSE change vs D0 (m3/s)")
    data = [frame.loc[(frame.model == key) & (frame.scenario == "primary"), "delta_rmse_vs_D0"]
            for key in MODELS]
    for j, values in enumerate(data, 1):
        lo, mid, hi = np.quantile(values, [.25, .5, .75])
        a.hlines(j, lo, hi, color=COLORS["raw"], lw=2.5)
        a.plot(mid, j, marker="|", color=COLORS["main"], ms=10, mew=1.6)
        a.scatter(values, j + np.linspace(-.10, .10, len(values)), color=COLORS["main"], alpha=.65, s=10)
    a.set(yticks=range(1, len(MODELS) + 1), yticklabels=list(MODELS.values()))
    a.axvline(0, color=COLORS["gap"], linestyle="--", linewidth=.9)
    a.invert_yaxis()

    panel(b, "Mean paired RMSE across frozen supports", "Wash scenario")
    matrix = (frame.groupby(["model", "scenario"])["delta_rmse_vs_D0"].mean()
              .unstack().loc[list(MODELS), list(SCENARIOS)].to_numpy())
    vmax = np.max(abs(matrix))
    b.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    b.set(yticks=range(len(MODELS)), yticklabels=list(MODELS.values()), xticks=range(len(SCENARIOS)),
          xticklabels=["Primary", "Short wash", "Long wash", "Legacy t115"])
    b.grid(False)
    for j, k in np.ndindex(matrix.shape):
        value = matrix[j, k]
        b.text(k, j, f"{value:+.3f}", ha="center", va="center", fontsize=8,
               color="white" if abs(value) > .64 * vmax else "#252525")

    panel(c, "Synthetic steady-lag recovery", "O2 flow (m3/s)", "Estimated minus true delay (s)")
    synth = run.summary["synthetic_recovery"]
    for index, (truth, color, label) in enumerate(
        (("D1_plug", COLORS["main"], "D1 truth"), ("C2_exp", COLORS["o2"], "C2 truth"),
         ("D0_const", COLORS["baseline"], "D0 truth"))
    ):
        subset = [r for r in synth if r["truth_family"] == truth]
        for j, (flow, errors) in enumerate(zip([2.35, 4.35, 4.74], np.asarray([r["tau_errors"] for r in subset]).T)):
            x = flow + (index - 1) * .08 + np.linspace(-.02, .02, len(errors))
            c.scatter(x, errors, color=color, s=18, alpha=.75, label=label if j == 0 else None)
    c.axhline(0, color=COLORS["raw"], lw=.8)
    c.set(xticks=[2.35, 4.35, 4.74])
    c.legend(loc="best", frameon=False)

    panel(d, "Oxygen-anchored CO2 vs CO delay", "Attachment", "CO2 minus CO lag (s)")
    twin = d.twinx()
    twin.set_ylabel("Unresolved events", color=COLORS["raw"])
    unresolved = []
    for att, rows in run.summary["channel_delay"].items():
        weak = 0
        for j, row in enumerate(rows):
            if row["status"] == "resolved":
                d.scatter(att + (j - 1) * .15, row["relative_co2_minus_co_s"],
                          color=COLORS["main"], s=23, zorder=4)
            else:
                weak += 1
        unresolved.append(weak)
    twin.bar(range(1, 11), unresolved, width=.47, color=COLORS["raw"], alpha=.18)
    twin.set(ylim=(0, max(unresolved) + 1), yticks=range(max(unresolved) + 1))
    d.set_zorder(twin.get_zorder() + 1)
    d.patch.set_visible(False)
    d.axhline(0, color=COLORS["gap"], linestyle=":", linewidth=.9)
    d.set(xticks=range(1, 11), xlim=(.5, 10.5))

    panel(e, "Q1 600-800 nm vs oxygen-equivalent gas", "Gas lag after spectrum (s)", "Innovation cross-correlation")
    for att, ncc in run.spectral_curves.items():
        color = HEAT_COLORS[att - 1]
        peak = run.summary["spectral_corroboration"][att]
        e.plot(np.arange(len(ncc)), ncc, color=color, linewidth=.92, alpha=.82, label=f"{att:02d}")
        e.scatter(peak["lag_s"], peak["r"], color=color, s=15, zorder=3)
    e.legend(title="Attachment", ncols=5, frameon=False, loc="upper center",
             bbox_to_anchor=(.5, -.18))

    panel(f, "Spectral block-shift null", "Attachment", "Absolute peak correlation")
    spectral = run.summary["spectral_corroboration"]
    f.boxplot([r["null_peaks"] for r in spectral.values()], showfliers=False, widths=.60,
              boxprops={"color": COLORS["raw"]}, whiskerprops={"color": COLORS["raw"]},
              medianprops={"color": COLORS["raw"]})
    f.scatter(list(spectral), [abs(r["r"]) for r in spectral.values()],
              color=COLORS["main"], s=24, zorder=3, label="Observed peak")
    f.set_ylim(0, f.get_ylim()[1] * 1.22)
    f.legend(loc="upper right", frameon=False)
    save(fig, OVERVIEWS[4])


def onset_alignment_plot(run):
    fig, axes = plt.subplots(2,3,figsize=(15.8,8.8),layout="constrained")
    fig.suptitle("Startup response and held-out delay validation")
    for ax, gas in zip(axes[0,:2], ("CO2","CO")):
        rows = [r for r in run.summary["onset"]["folds"] if r["gas"]==gas and r["cohort"]=="all10"
                and r["threshold"]==1 and r["persistence"]==3]
        for j,clock in enumerate(("t_phys","t_nominal")):
            folds = sorted((r for r in rows if r["clock"]==clock),key=lambda r:r["att"])
            for k, key in enumerate(("dose_prediction","constant_prediction")):
                errors = [abs(r[key]-r["onset_s"]) for r in folds]
                x = 3*j+k
                ax.scatter(x+np.linspace(-.12,.12,10),errors,s=12,color=COLORS["raw"],alpha=.65)
                ax.scatter(x,np.mean(errors),marker="D",color=COLORS["main"],s=28)
                for idx, marker, color in ((4,"^",COLORS["co"]),(5,"s",COLORS["purple"])):
                    ax.scatter(x+(idx-4.5)*.0267,errors[idx],marker=marker,color=color,s=22)
        ax.set_xticks([0,1,3,4],["Dose","Time","Dose","Time"])
        panel(ax,f"{gas} | startup","Physical clock               Nominal clock","Absolute error (s)")
        ax.legend(handles=[line(COLORS["main"],"Mean",marker="D",ls=""),
                           line(COLORS["co"],"Att 5",marker="^",ls=""),
                           line(COLORS["purple"],"Att 6 (CO gap)",marker="s",ls="")],frameon=False)
    ax = axes[0,2]
    for gas,color in zip(("CO2","CO","Combined"),(COLORS["co2"],COLORS["co"],COLORS["teal"])):
        stats = {r["model"]:r["mean"] for r in run.summary["frozen_alignment"]["summary"] if r["channel"]==gas}
        ax.plot(["Unaligned","Fixed","Plug","PWL"],[stats[m] for m in ("Unaligned","D0_const","D1_plug","Quantile-PWL")],
                marker="o",label=gas,color=color)
    ax.axhline(0,lw=.7,color=COLORS["raw"])
    ax.legend(frameon=False)
    panel(ax,"Frozen detector support",None,"Mean detrended Pearson r")
    for ax,gas in zip(axes[1],("CO2","CO","Combined")):
        for j, cohort in enumerate(("all10","without_heat5")):
            rows = [r for r in run.summary["optical_delay"]["folds"] if r["arm"]=="strict"
                    and r["cohort"]==cohort and r["channel"]==gas]
            for i in sorted({r["att"] for r in rows}):
                by_model = {r["model"]:r["rmse"] for r in rows if r["att"]==i}
                ax.plot([3*j,3*j+1],[by_model["fixed"],by_model["dynamic"]],marker=".",lw=1,
                        color=HEAT_COLORS[i-1],alpha=.75)
        ax.set_xticks([0,1,3,4],["Fixed","Dynamic","Fixed","Dynamic"])
        panel(ax,f"{gas} | receipt-time spectra","All 10 heats                  Without Att 5","Held-out RMSE (m³/s)")
    save(fig, OVERVIEWS[5])


def render_figures(run):
    heats = {}
    for s in run.segments:
        heats.setdefault(s.att, []).append(s)
    all10_curves_overlay(run, heats)
    reconstruction_diagnostics(run, heats)
    mechanism_plot(run, heats)
    delay_plot(run)
    validation_plot(run)
    onset_alignment_plot(run)


if __name__ == "__main__":
    render_figures(run_validation())
