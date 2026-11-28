"""Publication-grade 300-DPI English-annotated figures for the fused Q2 pipeline."""
from dataclasses import replace
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from delay_q2 import Plug, Transport, LOOKUP_FLOWS
from mechanisms_q2 import blow_stage
from reconstruct_q2 import fit_segment_r2_baseline, gas_fit, plateau_samples


plt.rcParams.update({
    "font.family": "Times New Roman", "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman", "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold", "mathtext.default": "regular", "font.size": 9.5, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8.0, "figure.titlesize": 12.5,
    "figure.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.facecolor": "white", "figure.facecolor": "white",
    "axes.unicode_minus": False,
})

COLORS = dict(
    raw="#6E7B8B", main="#0B559F", baseline="#D95F02", gap="#B2182B",
    o2="#1B9E77", co2="#087D98", co="#BA4E25", purple="#8E44AD", teal="#16A085",
)
HEAT_COLORS = plt.get_cmap("tab10").colors
STAGES = ("I", "II", "III")


def _panel(ax, title, xlabel=None, ylabel=None):

    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y", color="#DDE2E8", linewidth=0.55, alpha=0.85)
    ax.set_axisbelow(True)


def _save(fig, path):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r"Glyph .* missing from font")
        fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def plot_all10_curves_2x3(curves, segments, path):
    """2x3 layout: top row instantaneous flows (q_O2, q_CO2, q_CO); bottom row cumulatives."""
    order = (
        ("q_O2", "Oxygen-lance flow (q_O2)", "m³/s"),
        ("q_CO2", "CO₂ flow (q_CO2)", "m³/s"),
        ("q_CO", "CO flow (q_CO)", "m³/s"),
        ("V_O2", "Cumulative oxygen (V_O2)", "m³"),
        ("Q_CO2", "Cumulative CO₂ (Q_CO2)", "m³"),
        ("Q_CO", "Cumulative CO (Q_CO)", "m³"),
    )
    fig, axes = plt.subplots(2, 3, sharex=True, figsize=(14.4, 7.6), layout="constrained")
    main_segs = {s.att: s for s in segments if s.segment_id == 0}
    common_end = min(curves.loc[curves.att.eq(att) & curves.segment_id.eq(0), "t_s"].max()
                     for att in main_segs)
    t_grid = np.arange(0.0, common_end + 1e-9, 0.5)
    att6 = main_segs[6]
    gap_spans = [(att6.t[i], att6.t[i + 1]) for i in np.flatnonzero(att6.gap_after)]

    for ax, (col, title, unit) in zip(axes.flat, order, strict=True):
        _panel(ax, title, ylabel=f"{title.split(chr(40))[0].strip()} ({unit})")
        ax.tick_params(axis="both", labelsize=12)
        ax.yaxis.label.set_size(14)
        for lo, hi in gap_spans:
            ax.axvspan(lo, hi, color=COLORS["gap"], alpha=0.14, linewidth=0, zorder=0)
        stacked = []
        for (att, seg_id), grp in curves.groupby(["att", "segment_id"]):
            color = HEAT_COLORS[int(att) - 1]
            t = grp.t_s.to_numpy()
            y = grp[col].to_numpy(dtype=float)
            if seg_id == 0:
                ax.plot(t, y, color=color, lw=1.1, alpha=0.82, zorder=2)
                stacked.append(np.interp(t_grid, t, y, left=np.nan, right=np.nan))
            else:
                offset = main_segs[int(att)].t[-1] + 8.0
                ax.plot(t + offset, y, color=color, ls="--", lw=1.2, alpha=0.9, zorder=3)
                ax.scatter(t[0] + offset, y[0], facecolors="white", edgecolors=color,
                           linewidths=1.3, s=28, zorder=4)
        mat = np.asarray(stacked, dtype=float)
        valid = np.sum(np.isfinite(mat), axis=0) >= 9
        med = np.full(len(t_grid), np.nan)
        med[valid] = np.nanmedian(mat[:, valid], axis=0)
        ax.plot(t_grid, med, color="#1E242B", lw=2.0, zorder=5)
        ax.margins(x=0.02)

    for ax in axes[-1]:
        ax.set_xlabel("Half-second calibrated time (s)", fontsize=14)

    handles = [Line2D([], [], color=HEAT_COLORS[att - 1], lw=1.6,
                      label=f"Att {att:02d} ({main_segs[att].heat_no})")
               for att in sorted(main_segs)]
    line_styles = [
        Line2D([], [], color="#1E242B", lw=2.2, label="10-heat median (seg 0)"),
        Line2D([], [], color="#444444", ls="--", lw=1.4, marker="o", markersize=4,
               markerfacecolor="white", label="Post-break seg 1 (+8 s offset)"),
    ]
    fig.get_layout_engine().set(rect=(0.01, 0.0, 0.98, 0.88))
    legend_style = dict(loc="upper left", frameon=True, fancybox=True, framealpha=1,
                        edgecolor="#bbbbbb", fontsize=12, handlelength=2, borderpad=.65)
    # Matplotlib fills legend columns first; read each row in attachment order.
    ordered = [handle for pair in zip(handles[:5], handles[5:]) for handle in pair]
    fig.legend(handles=ordered, bbox_to_anchor=(.025, .99, .70, 0), mode="expand",
               ncols=5, columnspacing=.8, **legend_style)
    fig.legend(handles=line_styles, bbox_to_anchor=(.738, .99), **legend_style)
    _save(fig, path)


def plot_reconstruction_diagnostics(segments, fits, recon_df, recon_detail, path):
    """2x3 diagnostic figure: sharp step, burst replay, holdouts, leakage & floor retention."""
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 7.6), layout="constrained")

    a, b, c, d, e, f_ax = axes.flat
    mains = {s.att: s for s in segments if s.segment_id == 0}

    # (a) Att 01 CO2 step at rows 1401 | 1402
    s1 = mains[1]
    samples = plateau_samples(s1.t, s1.co2)
    center = float(np.mean(s1.t[1401:1403]))
    t_dense = np.linspace(center - 9.0, center + 9.0, 401)
    use = np.abs(s1.t - center) <= 9.0
    _panel(a, "Att 01 | CO₂ step at rows 1401 | 1402", "Time from step midpoint (s)", "CO₂ (m³/s)")
    a.step(s1.t[use] - center, s1.co2[use], where="mid", color=COLORS["raw"], label="Raw")
    a.plot(t_dense - center, gas_fit(s1.t, samples, refine=False)(t_dense),
           color=COLORS["baseline"], label="Uniform R1")
    a.plot(t_dense - center, fits[1, 0].co2(t_dense), color=COLORS["main"], label="Refined R1")
    a.axvline(0.0, color=COLORS["gap"], ls=":", lw=0.9)
    a.legend(loc="lower right", frameon=False)

    # (b) Att 10 injected 3-update CO2 spike replay (R1 vs R2)
    s10 = mains[10]
    xm, ym, starts, _ = plateau_samples(s10.t, s10.co2)
    case = next(r for r in recon_detail["burst_cases"]
                if r["att"] == 10 and r["channel"] == "co2" and r["kind"] == "spike" and r["length"] == 3)
    sites = np.asarray(case["sites"])
    idx_all = (sites[:, None] + np.arange(3)).ravel()
    injured = ym.copy()
    injured[idx_all] += 12.0
    inj_raw = injured[np.searchsorted(starts, s10.t, side="right") - 1]
    dmg_r1 = gas_fit(s10.t, plateau_samples(s10.t, inj_raw), refine=True)
    dmg_r2 = fit_segment_r2_baseline(replace(s10, co2=inj_raw))
    center10 = float(xm[sites[2] + 1])
    t10 = np.linspace(center10 - 10.0, center10 + 10.0, 401)
    use10 = np.abs(s10.t - center10) <= 10.0
    _panel(b, "Att 10 | Injected 3-update CO₂ spike", "Time from burst center (s)", "CO₂ (m³/s)")
    b.step(s10.t[use10] - center10, inj_raw[use10], where="mid", color=COLORS["raw"], label="Injected")
    b.plot(t10 - center10, fits[10, 0].co2(t10), color="#222222", ls="--", label="Clean R1")
    b.plot(t10 - center10, dmg_r1(t10), color=COLORS["main"], label="Replay R1")
    b.plot(t10 - center10, np.interp(t10, dmg_r2["t"], dmg_r2["co2"]),
           color=COLORS["baseline"], label="Replay R2")
    b.legend(loc="upper left", frameon=False)

    # (c) All-10 burst replay RMSE by burst width (1, 2, 3)
    _panel(c, "All-10 burst replay RMSE (100% R1 detection)", "Updates per burst", "Replay RMSE (m³/s)")
    bs = recon_detail["burst_summary"]
    for ch, ls, lbl in (("co2", "-", "CO₂"), ("co", "--", "CO")):
        r1_vals = [bs[f"{ch}_spike_{w}"]["replay_rmse_R1"] for w in (1, 2, 3)]
        r2_vals = [bs[f"{ch}_spike_{w}"]["replay_rmse_R2"] for w in (1, 2, 3)]
        c.plot([1, 2, 3], r1_vals, color=COLORS["main"], ls=ls, marker="o", ms=4, label=f"{lbl} R1")
        c.plot([1, 2, 3], r2_vals, color=COLORS["baseline"], ls=ls, marker="s", ms=4, label=f"{lbl} R2")
    c.set(xticks=[1, 2, 3])
    c.legend(loc="upper left", ncols=2, frameon=False)

    # (d) Paired R1 vs R2 holdout RMSE across main segments
    main_df = recon_df.loc[recon_df.segment_id.eq(0)]
    x_pos = np.arange(3)
    r1_m = [main_df[f"{ch}_holdout_rmse_R1"].mean() for ch in ("o2", "co2", "co")]
    r2_m = [main_df[f"{ch}_holdout_rmse_R2"].mean() for ch in ("o2", "co2", "co")]
    _panel(d, "Mean paired holdout RMSE (10 main segments)", "Channel", "Holdout RMSE (m³/s)")
    d.bar(x_pos - 0.17, r1_m, width=0.32, color=COLORS["main"], label="R1 spline")
    d.bar(x_pos + 0.17, r2_m, width=0.32, color=COLORS["baseline"], label="R2 baseline")
    d.set(xticks=x_pos, xticklabels=["O₂ flow", "CO₂ flow", "CO flow"])
    d.legend(loc="upper left", frameon=False)

    # (e) CO pre-onset leakage
    _panel(e, "CO pre-onset peak leakage (< 0.1 m³/s bound)", "Attachment", "Peak CO (m³/s)")
    e.bar(main_df.att, main_df.co_pre_onset_peak, color=COLORS["main"], alpha=0.88)
    e.axhline(0.1, color=COLORS["gap"], ls="--", lw=1.0, label="0.1 m³/s bound")
    e.set(xticks=list(main_df.att), ylim=(0.0, 0.125))
    e.legend(loc="upper right", frameon=False)

    # (f) Att 08 near-floor retention
    s8 = mains[8]
    first = int(np.flatnonzero(s8.co > 0.01)[0])
    end = float(s8.t[first] + 4.0)
    t8 = np.linspace(0.0, end, 401)
    use8 = s8.t <= end
    _panel(f_ax, "Att 08 | CO near-floor retention", "Half-second calibrated time (s)", "CO (m³/s)")
    f_ax.axvspan(0.0, s8.t[first - 1], color="#E5EDF4", alpha=0.9, label="Initial floor rows")
    f_ax.scatter(s8.t[use8], s8.co[use8], s=9, color=COLORS["raw"], label="Raw")
    f_ax.plot(t8, fits[8, 0].co(t8), color=COLORS["co"], lw=1.5, label="R1 continuous")
    f_ax.legend(loc="upper left", frameon=False)

    _save(fig, path)


def plot_relations_and_mechanisms(curves, cross_heat_df, primary_curve, mech_details, path):
    """3x4 figure: 4 oxygen-response trajectories, 4 LOHO MAE comparisons, and Stage I/II/III decomposition."""
    fig = plt.figure(figsize=(15.4, 10.6), layout="constrained")
    spec = fig.add_gridspec(3, 4, height_ratios=[1.05, 0.72, 1.05])


    main = curves.loc[curves.segment_id.eq(0)]
    targets = (
        ("q_CO2", "CO₂ flow (q_CO2)", "m³/s"),
        ("q_CO", "CO flow (q_CO)", "m³/s"),
        ("Q_CO2", "Cumulative CO₂ (Q_CO2)", "m³"),
        ("Q_CO", "Cumulative CO (Q_CO)", "m³"),
    )
    for j, (col, title, unit) in enumerate(targets):
        ax = fig.add_subplot(spec[0, j])
        _panel(ax, title, "Incremental oxygen (m³)", unit)
        for att, grp in main.groupby("att"):
            ox = grp.V_O2 - grp.V_O2.iloc[0]
            ax.plot(ox, grp[col], color=HEAT_COLORS[int(att) - 1], lw=0.85, alpha=0.45)
            if col.startswith("q_"):
                pk = grp.loc[grp.observed, col].idxmax()
                ax.scatter(ox.at[pk], grp.at[pk, col], color=HEAT_COLORS[int(att) - 1], s=14, zorder=3)
        pc = primary_curve.loc[primary_curve.oxygen <= 3300.0]
        ax.plot(pc.oxygen, pc[col], color="#111111", lw=2.0, label="10-heat median")
        ax.set_xlim(0, 3350)
        if j == 0:
            ax.legend(loc="upper right", frameon=False)

        bar = fig.add_subplot(spec[1, j])
        sub = cross_heat_df.loc[(cross_heat_df.dx == 100) & (cross_heat_df.target == col)].set_index("model")
        labels = ["Oxygen", "Integral", "Time", "Affine"]
        keys = ["oxygen_curve", "integrated_oxygen_curve", "time_curve", "oxygen_affine"]
        vals = [float(sub.at[k, "macro_mae"]) for k in keys]
        bar.bar(labels, vals, color=[COLORS["main"], COLORS["teal"], COLORS["raw"], COLORS["baseline"]])
        _panel(bar, f"LOHO MAE · {col}", None, unit)

    # Row 2: Att 01 delay-aligned metallurgical decomposition & calculus identity
    m1 = mech_details[1]
    v = m1["V_src"]
    bounds = [m1["origin"] + 450.0, m1["origin"] + 0.85 * m1["span"]]
    st = m1["stage"]
    decomp_specs = (
        ("Att 01 | Source carbon flux", "q_C,gas × J (m³/s)", m1["q_C_source"], m1["c_fit"]),
        ("Att 01 | Post-combustion ratio", "PCR = q_CO2 / q_C,gas", m1["PCR"], m1["pcr_fit"]),
        ("Att 01 | Apparent conversion gain", "η_O (m³/m³)", m1["eta"], m1["eta_fit"]),
    )
    for j, (title, ylabel, obs_y, fit_y) in enumerate(decomp_specs):
        ax = fig.add_subplot(spec[2, j])
        _panel(ax, title, "Source cumulative oxygen V_src (m³)", ylabel)
        ax.plot(v, obs_y, color=COLORS["raw"], lw=0.85, alpha=0.65, label="Aligned")
        ax.plot(v, fit_y, color=COLORS["main"], lw=1.6, label="Smooth profile")
        for bnd in bounds:
            ax.axvline(bnd, color=COLORS["gap"], ls=":", lw=0.9)
        for s_idx, s_lbl in enumerate(STAGES, 1):
            if np.any(st == s_idx):
                ax.text(float(np.mean(v[st == s_idx])), 0.94, f"Stage {s_lbl}",
                        ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=8, color="#333333")
        ax.set_ylim(top=ax.get_ylim()[1] * 1.15)
        if j == 0:
            ax.legend(loc="lower right", frameon=False)

    ax_calc = fig.add_subplot(spec[2, 3])
    _panel(ax_calc, "Att 01 | dQ_C/dV calculus identity", "V_src (m³)", "Absolute error (m³/m³)")
    err = m1["calc_err"]
    pos = err > 0
    if pos.any():
        ax_calc.semilogy(m1["V_calc"][pos], err[pos], ".", ms=2.2, color=COLORS["main"])
    ax_calc.axhline(m1["calc_p99"], color=COLORS["baseline"], ls="--", lw=1.1,
                    label=f"99th pct = {m1['calc_p99']:.2e}")
    ax_calc.legend(loc="lower right", frameon=False)

    _save(fig, path)


def plot_dynamic_delay(delay_res, curves, fits, sliding_bins, events, doses, path):
    """3x3 figure: open-bound tau(q) lookup, Att 1 dynamic lag, RMSE profiles & sliding flow bins."""
    fig = plt.figure(figsize=(15.0, 10.8), layout="constrained")
    spec = fig.add_gridspec(3, 3)


    p = Plug(**delay_res["best_all"]["D1_plug"])
    boot = delay_res["boot_params"]
    q_grid = np.linspace(1.85, 5.50, 400)
    boot_taus = boot[:, 0, None] + np.divide(
        boot[:, 1, None], q_grid[None, :] + boot[:, 2, None],
        out=np.zeros((len(boot), len(q_grid))), where=(q_grid[None, :] + boot[:, 2, None]) > 0,
    )
    lo95, hi95 = np.percentile(boot_taus, [2.5, 97.5], axis=0)

    ax_tau = fig.add_subplot(spec[0, :2])
    _panel(ax_tau, "Open-bound flow-to-delay law (no 6-65 s restriction)", "Oxygen-lance flow q_O2 (m³/s)", "Delay τ (s)")
    ax_tau.axvspan(1.85, 2.30, color="#ECEFF2", zorder=0, label="Extrapolation zone")
    ax_tau.axvspan(4.90, 5.50, color="#ECEFF2", zorder=0)
    ax_tau.fill_between(q_grid, lo95, hi95, color="#6BAED6", alpha=0.33, label="D1 bootstrap 95% CI (500)")
    ax_tau.plot(q_grid, p.tau(q_grid), color=COLORS["main"], lw=2.0, label="D1_plug steady τ_ss(q)")
    ax_tau.plot(q_grid, p.tau(q_grid) + np.log(2.0) * p.T_lag, color=COLORS["main"], ls="--", lw=1.4,
                label="D1_plug FOPDT half-step")
    d0 = delay_res["best_all"]["D0_const"]
    d2 = delay_res["best_all"]["D2_lin"]
    c2 = delay_res["best_all"]["C2_exp"]
    ax_tau.axhline(d0[0], color=COLORS["raw"], ls=":", lw=1.3, label=f"D0_const ({d0[0]:.1f} s)")
    ax_tau.plot(q_grid, np.maximum(0.0, d2[0] - d2[1] * (q_grid - 4.74)), color=COLORS["baseline"], ls="-.", lw=1.3, label="D2_lin")
    ax_tau.plot(q_grid, np.maximum(0.0, c2[0] + c2[1] * np.exp(-c2[2] * q_grid)), color=COLORS["o2"], ls="-.", lw=1.3, label="C2_exp")
    # Overlay empirical startup CO2 anchor
    co2_doses = doses.loc[doses.gas.eq("CO2")]
    if len(co2_doses):
        ax_tau.scatter(co2_doses.mean_marker_flow_m3_s, co2_doses.observed_marker_lag_s,
                       color=COLORS["co2"], marker="^", s=34, zorder=5, label="Startup CO₂ onset (10 heats)")
    ax_tau.set(xlim=(1.85, 5.50), ylim=(0.0, max(95.0, float(np.nanmax(hi95)) * 1.12)))
    ax_tau.legend(loc="upper right", ncols=2, frameon=False, fontsize=7.6)

    # Att 01 realized dynamic lag
    ax_dyn = fig.add_subplot(spec[0, 2])
    t1 = curves.loc[curves.att.eq(1) & curves.segment_id.eq(0), "t_s"].to_numpy()
    mp = Transport(fits[1, 0].o2).table(t1, p)
    _panel(ax_dyn, "Att 01 | Realized transport lag", "Detector time (s)", "Lag (s)")
    ax_dyn.plot(t1, mp["realized_lag"], color=COLORS["main"], lw=1.5, label="Integral transport")
    ax_dyn.plot(t1, mp["tau_ss"], color=COLORS["baseline"], ls="--", lw=1.2, label="Steady lag at source q")
    ax_dyn.plot(t1, mp["effective_half_response_lag"], color=COLORS["o2"], ls=":", lw=1.3, label="With mixing half-time")
    first_ok = float(t1[mp["valid"]][0]) if np.any(mp["valid"]) else 0.0
    ax_dyn.set_xlim(max(0.0, first_ok - 10.0), 340.0)
    ax_dyn.legend(loc="best", frameon=False, fontsize=7.8)

    # Row 1: Identification profiles
    profs = delay_res["bootstrap"]["profiles"]
    for j, (key, title, xlabel, zero_line) in enumerate((
        ("V_eff", "D1 effective-volume profile", "V_eff (m³)", 0.0),
        ("tau_474", "D1 main-blow lag profile", "τ(4.74 m³/s) (s)", None),
        ("delta_435_474", "D1 flow-effect profile", "τ(4.35) - τ(4.74) (s)", 0.0),
    )):
        ax = fig.add_subplot(spec[1, j])
        pts = np.asarray(profs[key])
        _panel(ax, title, xlabel, "Profiled residual RMSE (m³/s)")
        ax.plot(pts[:, 0], pts[:, 1], color=COLORS["main"], marker=".", ms=3, lw=1.1)
        if zero_line is not None:
            ax.axvline(zero_line, color=COLORS["gap"], ls=":", lw=0.9)

    # Row 2: Unconstrained 150 s open-lag sliding-window flow bins
    q_obs = np.linspace(3.4, 4.95, 100)
    for j, gas in enumerate(("co2", "co", "combined")):
        ax = fig.add_subplot(spec[2, j])
        _panel(ax, f"Unconstrained 150 s bins | {gas.upper()}", "Window mean oxygen flow (m³/s)", "Lag & heat IQR (s)")
        sub = sliding_bins.loc[(sliding_bins.width_s == 150) & (sliding_bins.subset == "all")
                               & (sliding_bins.channel == gas) & (sliding_bins.n_windows > 0)]
        for r in sub.itertuples(index=False):
            ax.errorbar(r.typical_q, r.lag_median,
                        yerr=[[max(0.0, r.lag_median - r.lag_p25)], [max(0.0, r.lag_p75 - r.lag_median)]],
                        fmt="o", color=COLORS["co"], capsize=4, ms=5)
            ax.annotate(f"n={r.n_windows} ({r.boundary_rate:.0%})", (r.typical_q, r.lag_median),
                        xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.6)
        ax.plot(q_obs, p.tau(q_obs), color=COLORS["main"], lw=1.6, label="D1_plug steady")
        ax.set(xlim=(3.3, 5.05), ylim=(0.0, 115.0))
        ax.legend(loc="upper right", frameon=False, fontsize=7.8)

    _save(fig, path)


def plot_delay_validation_and_robustness(delay_res, nominal_res, synth_scores, events, cond_lookup, path):
    """2x2 validation figure: LOHO scores, calibrated vs nominal resilience, synthetic open-bound recovery, events."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), layout="constrained")

    a, b, c, d = axes.flat

    # (a) 10-fold LOHO RMSE and residualized r
    models = ["Unaligned", "D0_const", "D1_plug", "D2_lin", "C2_exp"]
    labels = ["Unaligned", "D0_const", "D1_plug", "D2_lin", "C2_exp"]
    summary = delay_res["model_summary"]
    x = np.arange(len(models))
    rmses = [summary[m]["loho_mean_rmse"] for m in models]
    rs = [summary[m]["loho_mean_r"] for m in models]
    _panel(a, "10-fold LOHO out-of-sample RMSE & correlation", None, "Residual RMSE (m³/s)")
    bars = a.bar(x - 0.17, rmses, width=0.34, color=[COLORS["raw"], COLORS["teal"], COLORS["main"], COLORS["baseline"], COLORS["o2"]],
                 label="Mean LOHO RMSE")
    a.set(xticks=x, xticklabels=labels, ylim=(0.0, max(rmses) * 1.22))
    ax2 = a.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x + 0.17, rs, color="#222222", marker="D", ms=5, lw=1.4, label="Mean residualized r")
    ax2.set_ylabel("Residualized correlation r")
    ax2.set_ylim(-0.30, 0.85)
    for xi, val in zip(x - 0.17, rmses):
        a.text(xi, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5)
    a.legend(loc="upper left", frameon=False, fontsize=7.8)
    ax2.legend(loc="upper right", frameon=False, fontsize=7.8)

    # (b) Calibrated vs Uncalibrated (nominal) clock resilience
    _panel(b, "Dual-clock resilience: no 0 s collapse on nominal data",
           "Oxygen-lance flow q_O2 (m³/s)", "Estimated steady delay τ_ss (s)")
    q_grid = np.linspace(2.2, 5.2, 200)
    p_cal = Plug(**delay_res["best_all"]["D1_plug"])
    p_nom = Plug(**nominal_res["best_all"]["D1_plug"])
    d0_cal = delay_res["best_all"]["D0_const"][0]
    d0_nom = nominal_res["best_all"]["D0_const"][0]
    b.plot(q_grid, p_cal.tau(q_grid), color=COLORS["main"], lw=2.0,
           label=f"Calibrated D1_plug (τ(4.74)={p_cal.tau(4.74):.1f} s)")
    b.plot(q_grid, p_nom.tau(q_grid), color=COLORS["baseline"], ls="--", lw=1.8,
           label=f"Uncalibrated nominal D1_plug (τ(4.74)={p_nom.tau(4.74):.1f} s)")
    b.axhline(d0_cal, color=COLORS["main"], ls=":", lw=1.1, alpha=0.7, label=f"Calibrated D0 ({d0_cal:.1f} s)")
    b.axhline(d0_nom, color=COLORS["baseline"], ls=":", lw=1.1, alpha=0.7, label=f"Nominal D0 ({d0_nom:.1f} s)")
    b.set_ylim(0.0, max(75.0, float(p_cal.tau(2.35)) * 1.25))
    b.legend(loc="upper right", frameon=False, fontsize=7.6)

    # (c) Open-bound synthetic recovery (including 0 s and >65 s!)
    _panel(c, "Open-bound synthetic recovery (includes 0 s & >65 s truths)",
           "True τ(4.74) (s)", "Estimated τ(4.74) (s)")
    case_colors = {
        "D1_plug_main": COLORS["main"],
        "D1_plug_long_gt65": COLORS["purple"],
        "C2_exp": COLORS["o2"],
        "D0_const_pos": COLORS["baseline"],
        "D0_const_zero": COLORS["gap"],
    }
    for case_name, col in case_colors.items():
        sub = [r for r in synth_scores if r["case"] == case_name]
        if sub:
            c.scatter([r["tau_474_true"] for r in sub], [r["tau_474_est"] for r in sub],
                      color=col, s=36, alpha=0.82, label=case_name.replace("_", " "))
    lim = max(85.0, max(r["tau_474_true"] for r in synth_scores) * 1.1)
    c.plot([0.0, lim], [0.0, lim], color="#555555", ls="--", lw=1.0, label="y = x (exact)")
    c.set(xlim=(-3.0, lim), ylim=(-3.0, lim))
    c.legend(loc="upper left", frameon=False, fontsize=7.5)

    # (d) Direct matched main-blow events + conditional startup dose curves
    _panel(d, "Direct matched events & conditional startup response",
           "Oxygen-lance flow (m³/s)", "Response delay (s)")
    qual = events.loc[events.event.eq("interior") & events.segment_id.eq(0)
                      & events.status.isin(["identified", "identified_zero"])]
    for gas, lbl, col, mk in (("CO2", "CO₂", COLORS["co2"], "o"), ("CO", "CO", COLORS["co"], "s")):
        sub_e = qual.loc[qual.gas.eq(gas)]
        if len(sub_e):
            yerr = np.vstack([sub_e.observed_lag_s - sub_e.lag_lo_s, sub_e.lag_hi_s - sub_e.observed_lag_s])
            d.errorbar(sub_e.flow_after_m3_s, sub_e.observed_lag_s, yerr=yerr, fmt=mk, color=col,
                       capsize=3, ms=5, label=f"{lbl} matched events")
        est = cond_lookup.loc[cond_lookup.gas.eq(gas)].sort_values("assumed_flow_m3_s")
        d.plot(est.assumed_flow_m3_s, est.conditional_delay_s, color=col, ls="--", lw=1.4,
               alpha=0.75, label=f"{lbl} startup-dose D/q")
    d.set_ylim(bottom=0.0)
    d.legend(loc="upper right", frameon=False, fontsize=7.6)

    _save(fig, path)
