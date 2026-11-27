"""Generate publication-grade Q1 3D spectral surfaces and diagnostic figures.

Outputs (all 300 DPI under paper/figures/q1-hyx/):
  - q1_3d_att01_6B03205.png .. q1_3d_att10_6C02108.png (10 continuous 3D surfaces)
  - q1_3d_all10_overview.png (2x5 comparative overview sheet)
  - q1_diag_pre_post_anomalies.png (hot pixel, cosmic spark, broadband saturation + true 3-prior spectra, duplicate edges)
  - q1_diag_wavelength_slices.png (6B & 6C time-instant spectra + Na/K doublet zoom insets)
  - q1_diag_time_slices.png (Na/K/continuum temporal slices, stop-blow breakpoints, Att 5 O2-clock)
  - q1_diag_residuals_and_masks.png (bitmask map, residual distribution, 10-heat Route B vs A bars)
"""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

PKG_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / ".cache" / "q1-hyx" / "raw"
MODEL_DIR = ROOT / ".cache" / "q1-hyx" / "models"
DOC_DIR = PKG_ROOT / "results"
FIG_DIR = PKG_ROOT / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.titlesize": 12.5,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})

PALETTE = {
    "raw": "#6E7B8B",
    "routeB": "#0B559F",
    "routeA": "#D95F02",
    "sat": "#C0392B",
    "prior_band": "#6BAED6",
    "break": "#B2182B",
    "o2": "#1B9E77",
    "na": "#E67E22",
    "k766": "#8E44AD",
    "cont": "#16A085",
}


def eval_persisted_surface(z_mod: np.lib.npyio.NpzFile, t_q: np.ndarray, wl_q: np.ndarray, seg_id: int) -> np.ndarray:
    """Evaluate persisted continuous surface (C1 Hermite-Bezier x C2 B-spline or C2 B-spline) without clamping."""
    bw = BSpline.design_matrix(np.atleast_1d(wl_q), z_mod["knots_w"], int(z_mod["degree"]), extrapolate=False)
    route = str(z_mod["route"])
    if route == "B" and "temporal_basis" in z_mod.files and str(z_mod["temporal_basis"]) == "hermite_bezier_c1":
        nodes = z_mod[f"t_nodes_{seg_id}"]
        values = z_mod[f"alpha_nodes_{seg_id}"]
        derivs = z_mod[f"alpha_derivs_{seg_id}"]
        t = np.atleast_1d(np.asarray(t_q, dtype=float))
        left = np.clip(np.searchsorted(nodes, t, side="right") - 1, 0, len(nodes) - 2)
        dt = (nodes[left + 1] - nodes[left])[:, None]
        u = (t - nodes[left])[:, None] / dt
        a = 1.0 - u
        scores = (
            a * a * (1.0 + 2.0 * u) * values[left]
            + u * u * (3.0 - 2.0 * u) * values[left + 1]
            + dt * u * a * (a * derivs[left] - u * derivs[left + 1])
        )
        return scores @ (bw @ z_mod["beta"]).T
    bt = BSpline.design_matrix(np.atleast_1d(t_q), z_mod[f"knots_t_{seg_id}"], int(z_mod["degree"]), extrapolate=False)
    if route == "B":
        return (bt @ z_mod[f"alpha_{seg_id}"]) @ (bw @ z_mod["beta"]).T
    return (bw @ (bt @ z_mod[f"C_2d_{seg_id}"]).T).T


def build_feature_preserving_wl_grid(wl: np.ndarray, n_base: int = 190) -> np.ndarray:
    """Build continuous wavelength grid retaining fine resolution around Na/K lines."""
    base = np.linspace(float(wl[0]), float(wl[-1]), n_base)
    na_band = np.linspace(583.5, 594.5, 36)
    k_band = np.linspace(761.0, 774.0, 44)
    grid = np.unique(np.concatenate([base, na_band, k_band]))
    return grid[(grid >= wl[0]) & (grid <= wl[-1])]


LONG_GAP_SECONDS = 2.5  # Unified with Q2 data_io_q2.LONG_GAP_SECONDS (dt > 2.5 s, i.e. >= 3.0 s)


def build_feature_preserving_time_grid(
    t_seg: np.ndarray, rec_seg: np.ndarray, n_target: int = 170, gap_thresh_s: float = LONG_GAP_SECONDS
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Sample continuous time coordinates inside one segment, preserving peak flashes and dt>gap_thresh_s boundaries."""
    dt = np.diff(t_seg)
    gap_idx = np.flatnonzero(dt > gap_thresh_s)
    gap_spans = [(float(t_seg[k]), float(t_seg[k + 1])) for k in gap_idx]
    gap_bounds = np.concatenate([t_seg[gap_idx], t_seg[gap_idx + 1]]) if len(gap_idx) else np.empty(0, dtype=float)
    n = len(t_seg)
    if n <= n_target:
        base = t_seg.astype(float)
    else:
        base = np.linspace(float(t_seg[0]), float(t_seg[-1]), n_target)
        row_max = np.max(rec_seg, axis=1)
        top_idx = np.argsort(row_max)[-14:]
        base = np.concatenate([base, t_seg[top_idx].astype(float)])
    grid = np.unique(np.concatenate([base, gap_bounds]))
    return grid[(grid >= t_seg[0]) & (grid <= t_seg[-1])], gap_spans


def make_gap_aware_facecolors(
    Z: np.ndarray, t_grid: np.ndarray, gap_spans: list[tuple[float, float]], cmap, norm, scale_div: float = 1e4
) -> np.ndarray:
    """Color observed-support faces with plasma and veil dt>2.5s unobserved gap spans in translucent amber."""
    z_cell = 0.25 * (Z[:-1, :-1] + Z[1:, :-1] + Z[:-1, 1:] + Z[1:, 1:])
    fc = cmap(norm(z_cell / scale_div))
    fc[..., 3] = 0.98
    if gap_spans:
        t_mid = 0.5 * (t_grid[:-1] + t_grid[1:])
        in_gap = np.zeros(len(t_mid), dtype=bool)
        for t0, t1 in gap_spans:
            in_gap |= (t_mid > t0 + 1e-9) & (t_mid < t1 - 1e-9)
        if in_gap.any():
            # Blend with pale amber-gray and lower opacity to signal unobserved interpolated span
            fc[in_gap, :, :3] = 0.30 * fc[in_gap, :, :3] + 0.70 * np.array([0.93, 0.74, 0.36])
            fc[in_gap, :, 3] = 0.42
    return fc


def build_combined_support_strip(z_sel: np.lib.npyio.NpzFile, segs: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Concatenate per-segment observed_mask arrays (True=observed Q0 tick, False=empty Q0 slot)."""
    parts = []
    n_obs = 0
    n_empty = 0
    for s in segs:
        key = f"observed_mask_{int(s)}"
        if key in z_sel.files:
            mask = np.asarray(z_sel[key], dtype=bool)
        else:
            rows = z_sel["segment_id"] == int(s)
            ticks = z_sel["q0_tick"][rows].astype(np.int64)
            mask = np.zeros(int(ticks[-1]) + 1, dtype=bool)
            mask[ticks] = True
        parts.append(mask)
        n_obs += int(mask.sum())
        n_empty += int((~mask).sum())
    return np.concatenate(parts), n_obs, n_empty


def load_heat_artifacts(att_idx: int, heat_no: str, selected_tag: str = "routeB"):
    tag = f"att{att_idx:02d}_{heat_no}"
    raw = np.load(RAW_DIR / f"{tag}.npz", allow_pickle=False)
    z_sel = np.load(MODEL_DIR / f"{tag}_{selected_tag}.npz", allow_pickle=False)
    zA = np.load(MODEL_DIR / f"{tag}_routeA.npz", allow_pickle=False)
    return raw, z_sel, zA


def display_time_offsets(t_phys: np.ndarray, seg: np.ndarray, gap_s: float = 0.0) -> tuple[np.ndarray, dict[int, float], float | None]:
    """Place independent post-stop seg 1 flush after seg 0 (piecewise model, visually abutted)."""
    t_disp = np.empty_like(t_phys, dtype=float)
    offsets: dict[int, float] = {}
    t_break = None
    cursor = 0.0
    for idx_s, s in enumerate(np.unique(seg)):
        rows = seg == s
        if idx_s == 0:
            offset = 0.0
        else:
            t_break = cursor + 0.5 * gap_s
            offset = cursor + gap_s
        offsets[int(s)] = offset
        t_disp[rows] = t_phys[rows] + offset
        cursor = float(t_disp[rows][-1])
    return t_disp, offsets, t_break


def plot_single_3d_heat(h_info: dict, summary_row: pd.Series, out_path: Path) -> None:
    att = int(h_info["att_idx"])
    hn = h_info["heat_no"]
    selected_tag = str(h_info["fallback"]["selected"])
    raw, z_sel, _ = load_heat_artifacts(att, hn, selected_tag)
    wl = z_sel["wavelengths"]
    t_phys = z_sel["t_phys"]
    t_nom = z_sel["t_nominal"]
    seg = z_sel["segment_id"]
    rec = z_sel["reconstructed"]
    raw_I = raw["intensity"]

    wl_grid = build_feature_preserving_wl_grid(wl)
    segs = np.unique(seg)
    t_disp, seg_offsets, t_break = display_time_offsets(t_phys, seg)

    # Evaluate true continuous surface per segment WITHOUT any silent clamping floor
    seg_meshes = []
    z_max = 0.0
    total_long_gaps = 0
    max_gap_s = 0.0
    for s in segs:
        rows = seg == s
        t_seg = t_phys[rows]
        t_grid, gap_spans = build_feature_preserving_time_grid(
            t_seg, rec[rows], n_target=175 if s == 0 else max(23, len(t_seg))
        )
        Z = eval_persisted_surface(z_sel, t_grid, wl_grid, int(s))
        if float(Z.min()) < -1e-9:
            raise ValueError(f"Negative continuous surface in Att {att:02d} seg {s}: {Z.min():.4f}")
        off = seg_offsets[int(s)]
        W_mesh, T_mesh = np.meshgrid(wl_grid, t_grid + off)
        seg_meshes.append((int(s), W_mesh, T_mesh, Z, t_grid, gap_spans, off))
        z_max = max(z_max, float(Z.max()))
        total_long_gaps += len(gap_spans)
        for t0, t1 in gap_spans:
            max_gap_s = max(max_gap_s, t1 - t0)

    scale_div = 1e4
    z_top = max(float(np.ceil((z_max / scale_div) * 1.06)), 4.0)
    norm = colors.Normalize(vmin=0.0, vmax=z_max / scale_div)
    cmap = plt.get_cmap("plasma")

    fig = plt.figure(figsize=(10.6, 7.2), dpi=300)
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.02, right=0.81, bottom=0.145, top=0.855)

    for _, W_m, T_m, Z, t_grid, gap_spans, off in seg_meshes:
        fc = make_gap_aware_facecolors(Z, t_grid, gap_spans, cmap, norm, scale_div=scale_div)
        ax.plot_surface(
            W_m,
            T_m,
            Z / scale_div,
            facecolors=fc,
            rstride=1,
            cstride=1,
            linewidth=0.0,
            antialiased=False,
            shade=False,
        )
        for t0, t1 in gap_spans:
            ax.plot([wl[0], wl[0]], [t0 + off, t1 + off], [0.0, 0.0], color="#D98200", lw=2.2, alpha=0.85, zorder=15)

    if len(segs) > 1 and t_break is not None:
        seg0_end = float(t_phys[seg == 0][-1])
        ax.plot([wl[0], wl[-1]], [t_break, t_break], [0.0, 0.0], color=PALETTE["break"], ls="--", lw=1.8, zorder=20)
        ax.plot([wl[-1], wl[-1]], [t_break, t_break], [0.0, z_top * 0.92], color=PALETTE["break"], ls="--", lw=1.5, zorder=20)
        ax.text(
            wl[-1] + 8.0,
            t_break,
            z_top * 0.80,
            f"Stop-blow break (piecewise)\nseg 0 end = {seg0_end:.1f} s\ngap duration unobserved",
            color=PALETTE["break"],
            fontsize=8.3,
            fontweight="bold",
            ha="left",
            va="center",
        )

    ax.view_init(elev=27, azim=-126)
    ax.set_xlim(float(wl[0]), float(wl[-1]))
    ax.set_ylim(float(t_disp[0]), float(t_disp[-1]))
    ax.set_zlim(0.0, z_top)
    ax.set_box_aspect((1.30, 1.15, 0.68))

    ax.set_xlabel("Wavelength λ (nm)", labelpad=9)
    ax.set_ylabel("Offline Physical Time t_phys (s)", labelpad=10)
    ax.set_zlabel(r"Intensity $\hat{I}$ ($\times 10^4$ ADC counts)", labelpad=8)
    ax.xaxis.pane.set_facecolor((0.97, 0.97, 0.985, 1.0))
    ax.yaxis.pane.set_facecolor((0.96, 0.965, 0.98, 1.0))
    ax.zaxis.pane.set_facecolor((0.98, 0.98, 0.99, 1.0))
    ax.grid(True, linestyle=":", linewidth=0.45, alpha=0.55)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([0.89, 0.17, 0.020, 0.58])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(r"Reconstructed $\hat{I}$ ($\times 10^4$ counts)", fontsize=9.0, labelpad=8)
    if z_max > 65535.0:
        adc_val = 65535.0 / scale_div
        cbar.ax.axhline(adc_val, color="white", linewidth=2.4)
        cbar.ax.axhline(adc_val, color="#111111", linewidth=1.1, linestyle="--")
        cbar.ax.text(
            -0.30,
            adc_val,
            "65,535\n(16-bit ADC)",
            transform=cbar.ax.get_yaxis_transform(),
            fontsize=7.3,
            va="center",
            ha="right",
            color="#222222",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CCCCCC", alpha=0.92),
        )

    n_sat = int(np.count_nonzero(raw_I == 65535))
    disc_peak = float(rec.max())
    sat_note = (
        f"Saturated px: {n_sat:,} | Tobit peak: {disc_peak:,.0f}"
        if n_sat > 0
        else f"Saturated px: 0 | Peak: {disc_peak:,.0f}"
    )
    seg_note = (
        f"2 segments (piecewise across row {h_info['breakpoints'][0]['row_before']}|{h_info['breakpoints'][0]['row_after']})"
        if len(segs) > 1
        else f"1 continuous segment ({len(t_phys)} frames)"
    )
    seg0_phys_end = float(t_phys[seg == 0][-1])
    seg0_nom_end = float(t_nom[seg == 0][-1])
    clock_extra = (
        f" | Q0 0.5 s grid seg 0 = {seg0_phys_end:.1f} s (vs nominal {seg0_nom_end:.1f} s)"
        if att == 5
        else f" | Q0 0.5 s grid seg 0 = {seg0_phys_end:.1f} s"
    )
    clean_rms = float(summary_row["routeB_blind_hold_rmse_over_sigma"])
    clean_medre = float(summary_row["routeB_blind_hold_medre_pct"])
    route_lbl = "Route B (C¹×C² Positivity-Certified)" if selected_tag == "routeB" else selected_tag

    fig.suptitle(
        f"Attachment {att:02d} — Heat {hn} ({hn[:2]} Group): Continuous 3D Spectral Surface ({route_lbl})",
        y=0.965,
        fontsize=11.6,
    )
    fig.text(
        0.50,
        0.910,
        f"Native λ: [{wl[0]:.1f}, {wl[-1]:.1f}] nm | {seg_note}{clock_extra}\n"
        f"{sat_note} | Blind clean RMSE/σ = {clean_rms:.2f}, MedRE = {clean_medre:.2f}% | "
        f"Raw header unit: W/cm² (16-bit ADC counts)",
        ha="center",
        va="top",
        fontsize=8.4,
        color="#333333",
    )

    # Compact Q0 0.5 s Observation-Support Strip along bottom
    support_mask, n_obs_ticks, n_empty_ticks = build_combined_support_strip(z_sel, segs)
    sax = fig.add_axes([0.11, 0.052, 0.72, 0.032])
    strip_rgb = np.zeros((1, len(support_mask), 3), dtype=float)
    strip_rgb[0, support_mask] = [0.22, 0.44, 0.57]      # blue-gray: observed Q0 0.5 s tick
    strip_rgb[0, ~support_mask] = [0.92, 0.64, 0.12]     # amber: Q0 inferred empty slot (interpolated)
    sax.imshow(strip_rgb, aspect="auto", interpolation="nearest", extent=[0.0, 0.5 * (len(support_mask) - 1), 0.0, 1.0])
    if len(segs) > 1 and t_break is not None:
        sax.axvline(t_break, color=PALETTE["break"], ls="--", lw=1.4)
    sax.set_yticks([])
    sax.set_xlabel("Q0 0.5 s Grid Observation Support (s)", fontsize=8.0, labelpad=2)
    sax.tick_params(axis="x", labelsize=7.5)
    gap_txt = f" | dt>2.5s gaps: {total_long_gaps} (max {max_gap_s:.1f}s, amber veil)" if total_long_gaps else " | dt>2.5s gaps: 0"
    sax.set_title(
        f"Blue-gray = observed Q0 ticks ({n_obs_ticks:,}) | Amber = Q0 empty slots ({n_empty_ticks:,}, model-interpolated){gap_txt}",
        fontsize=7.6,
        pad=3,
        color="#333333",
    )

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_all10_overview(metrics: dict, df: pd.DataFrame, out_path: Path) -> None:
    """Create a 300-DPI 2x5 comparative overview sheet of all 10 reconstructed 3D surfaces."""
    fig = plt.figure(figsize=(18.4, 7.8), dpi=300)
    fig.subplots_adjust(left=0.045, right=0.985, bottom=0.04, top=0.875, wspace=0.10, hspace=0.15)
    cmap = plt.get_cmap("plasma")

    for idx, h_info in enumerate(metrics["heats"]):
        att = int(h_info["att_idx"])
        hn = h_info["heat_no"]
        selected_tag = str(h_info["fallback"]["selected"])
        raw, z_sel, _ = load_heat_artifacts(att, hn, selected_tag)
        wl = z_sel["wavelengths"]
        t_phys = z_sel["t_phys"]
        seg = z_sel["segment_id"]
        rec = z_sel["reconstructed"]
        wl_grid = build_feature_preserving_wl_grid(wl, n_base=90)
        segs = np.unique(seg)
        _, seg_offsets, t_break = display_time_offsets(t_phys, seg)

        ax = fig.add_subplot(2, 5, idx + 1, projection="3d")
        z_max = float(max(rec.max(), 1.0))
        norm = colors.Normalize(vmin=0.0, vmax=z_max / 1e4)
        total_long_gaps = 0
        for s in segs:
            rows = seg == s
            t_seg = t_phys[rows]
            t_grid, gap_spans = build_feature_preserving_time_grid(t_seg, rec[rows], n_target=75 if s == 0 else 18)
            Z = eval_persisted_surface(z_sel, t_grid, wl_grid, int(s))
            if float(Z.min()) < -1e-9:
                raise ValueError(f"Overview negative surface in Att {att:02d} seg {s}: {Z.min():.4f}")
            off = seg_offsets[int(s)]
            W_m, T_m = np.meshgrid(wl_grid, t_grid + off)
            fc = make_gap_aware_facecolors(Z, t_grid, gap_spans, cmap, norm, scale_div=1e4)
            ax.plot_surface(
                W_m, T_m, Z / 1e4,
                facecolors=fc,
                rstride=1, cstride=1, linewidth=0.0, antialiased=False, shade=False,
            )
            total_long_gaps += len(gap_spans)
        if len(segs) > 1 and t_break is not None:
            ax.plot([wl[0], wl[-1]], [t_break, t_break], [0, 0], color=PALETTE["break"], ls="--", lw=1.2)
        ax.view_init(elev=27, azim=-126)
        ax.set_box_aspect((1.25, 1.10, 0.65))
        ax.set_xticks([400, 700, 1000])
        ax.tick_params(labelsize=6.5, pad=1)
        ax.set_xlabel("λ (nm)", fontsize=7.0, labelpad=1)
        ax.set_ylabel("t_phys (s)", fontsize=7.0, labelpad=1)
        ax.set_zlabel("Î (×10⁴)", fontsize=7.0, labelpad=1)
        n_sat = int(np.count_nonzero(raw["intensity"] == 65535))
        row_s = df.loc[df["attachment"] == att].iloc[0]
        _, _, n_emp = build_combined_support_strip(z_sel, segs)
        extra = " [2 segs]" if len(segs) > 1 else ""
        ax.set_title(
            f"Att {att:02d} · {hn}{extra}\n"
            f"RMSE/σ={row_s['routeB_blind_hold_rmse_over_sigma']:.2f} | sat={n_sat:,} | empty={n_emp} | dt>2.5s:{total_long_gaps}",
            fontsize=7.9,
            pad=2,
        )

    fig.suptitle(
        "Q1 Continuous 3D Spectral Surfaces Across All 10 BOF Heats (Route B on Q0 0.5 s Grid t_phys)",
        y=0.965,
        fontsize=13.0,
    )
    fig.text(
        0.5,
        0.915,
        "Top row: 6B (Att 01–04) + 6C Att 05 (seg 0 = 763.5 s, 776 empty ticks, piecewise at 751|752) | "
        "Bottom row: 6C (Att 06–10; Att 07 piecewise at 1434|1435). Amber veil marks dt > 2.5 s unobserved Q0 spans; zero clamping.",
        ha="center",
        fontsize=8.4,
        color="#333333",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_diag_pre_post_anomalies(metrics: dict, out_path: Path) -> None:
    """2x2 diagnostic figure comparing raw anomalies vs Route B and Route A reconstructions."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.075, top=0.89, wspace=0.22, hspace=0.31)

    # (a) Persistent CCD Hot Pixel col 118 (Att 6 6C02058) — all annotations derived dynamically
    ax = axes[0, 0]
    raw6, zB6, zA6 = load_heat_artifacts(6, "6C02058", str(metrics["heats"][5]["fallback"]["selected"]))
    wl6 = zB6["wavelengths"]
    mask_w = (wl6 >= 379.0) & (wl6 <= 388.0)
    med_raw = np.median(raw6["intensity"][:, mask_w], axis=0)
    med_B = np.median(zB6["reconstructed"][:, mask_w], axis=0)
    med_A = np.median(zA6["reconstructed"][:, mask_w], axis=0)
    w_sub = wl6[mask_w]
    red_B6 = float(metrics["heats"][5]["routeB"]["hot118"]["reduction_pct"])
    red_A6 = float(metrics["heats"][5]["routeA"]["hot118"]["reduction_pct"])
    exc_118 = float(metrics["heats"][5]["routeB"]["hot118"]["raw_exc"])
    spill_119 = float(metrics["heats"][5]["ablations"]["spill119_median_counts"])

    ax.axvspan(wl6[118] - 0.19, wl6[118] + 0.19, color="#FADBD8", alpha=0.85, label="Hot pixel col 118 (bit 4)")
    ax.plot(w_sub, med_raw, color=PALETTE["raw"], lw=1.6, marker="o", ms=3.0, label="Raw median spectrum")
    ax.plot(w_sub, med_B, color=PALETTE["routeB"], lw=2.0, label=f"Route B ({red_B6:.1f}% suppression)")
    ax.plot(w_sub, med_A, color=PALETTE["routeA"], lw=1.5, ls="--", label=f"Route A ({red_A6:.1f}% suppression)")
    ax.annotate(
        f"col 118 ({wl6[118]:.2f} nm)\n+{exc_118:,.0f} count hot pixel",
        xy=(wl6[118], float(np.median(raw6["intensity"][:, 118]))),
        xytext=(384.6, float(np.median(raw6["intensity"][:, 118])) * 0.90),
        arrowprops=dict(arrowstyle="->", color=PALETTE["sat"], lw=1.1),
        fontsize=8.0,
        color=PALETTE["sat"],
        fontweight="bold",
    )
    ax.annotate(
        f"col 119 bleed\n(+{spill_119:.0f} counts)",
        xy=(wl6[119], float(np.median(raw6["intensity"][:, 119]))),
        xytext=(384.6, float(np.median(raw6["intensity"][:, 119])) + 180),
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
        fontsize=7.6,
        color="#444444",
    )
    ax.set_title("(a) Persistent Hardware Hot Pixel — Att 06 (6C02058)")
    ax.set_xlabel("Wavelength λ (nm)")
    ax.set_ylabel("Temporal Median Intensity (ADC counts)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # (b) Multi-pixel cosmic spark (Att 7 frame 378, 457.42 nm)
    ax = axes[0, 1]
    raw7, zB7, zA7 = load_heat_artifacts(7, "6C02059", str(metrics["heats"][6]["fallback"]["selected"]))
    wl7 = zB7["wavelengths"]
    fr_sp = 378
    m_sp = (wl7 >= 452.0) & (wl7 <= 463.0)
    w_sp = wl7[m_sp]
    spark_peak = int(raw7["intensity"][fr_sp, 320])
    b_sp_val = float(zB7["reconstructed"][fr_sp, 320])
    a_sp_bump = float(np.max(zA7["reconstructed"][fr_sp, 319:322]) - b_sp_val)
    ax.axvspan(wl7[319] - 0.18, wl7[321] + 0.18, color="#FDEBD0", alpha=0.85, label="Route B Tier-2 flagged (3 px, bit 16)")
    ax.plot(w_sp, raw7["intensity"][fr_sp, m_sp], color=PALETTE["raw"], lw=1.5, marker="o", ms=3.2, label=f"Raw (frame {fr_sp}, t_phys = {zB7['t_phys'][fr_sp]:.1f} s)")
    ax.plot(w_sp, zB7["reconstructed"][fr_sp, m_sp], color=PALETTE["routeB"], lw=2.1, label=f"Route B (clean continuum ~{b_sp_val:.0f})")
    ax.plot(w_sp, zA7["reconstructed"][fr_sp, m_sp], color=PALETTE["routeA"], lw=1.5, ls="--", label=f"Route A (residual +{a_sp_bump:.0f} bump)")
    ax.annotate(
        f"3-px transient spark\npeak = {spark_peak:,} counts",
        xy=(wl7[320], spark_peak),
        xytext=(458.6, spark_peak * 0.82),
        arrowprops=dict(arrowstyle="->", color=PALETTE["sat"], lw=1.1),
        fontsize=8.0,
        color=PALETTE["sat"],
        fontweight="bold",
    )
    ax.set_title("(b) Transient Multi-Pixel Spark — Att 07 (6C02059)")
    ax.set_xlabel("Wavelength λ (nm)")
    ax.set_ylabel("Intensity (ADC counts)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # (c) Broadband 16-bit Saturation Recovery — TRUE 3 wavelength-wise prior spectra + per-run contiguous shading!
    ax = axes[1, 0]
    raw5, zB5, zA5 = load_heat_artifacts(5, "6C02057", str(metrics["heats"][4]["fallback"]["selected"]))
    wl5 = zB5["wavelengths"]
    fr_sat = int(zB5["worst_sat_frame_idx"])
    raw_row = raw5["intensity"][fr_sat].astype(float)
    recB_row = zB5["reconstructed"][fr_sat]
    recA_row = zA5["reconstructed"][fr_sat]
    sat_mask = raw_row >= 65535.0
    prior_spectra = zB5["worst_sat_prior_spectra"]  # exact shape (3, 2047) for [0.5, 1.0, 2.0]
    spec_lo = np.min(prior_spectra, axis=0)
    spec_hi = np.max(prior_spectra, axis=0)
    max_05, max_10, max_20 = [float(prior_spectra[k, sat_mask].max()) for k in range(3)]
    a_sat_max = float(recA_row[sat_mask].max())

    # Shade EACH contiguous clipped run separately (no bridging across unclipped gaps!)
    edges = np.flatnonzero(np.diff(np.r_[False, sat_mask, False]))
    runs = list(zip(edges[0::2], edges[1::2]))
    longest_run = max(b - a for a, b in runs)
    for r_i, (a, b) in enumerate(runs):
        ax.axvspan(
            float(wl5[a]),
            float(wl5[b - 1]),
            color="#EBDEF0",
            alpha=0.58,
            label=f"Clipped runs ({int(sat_mask.sum())} px, {len(runs)} runs, max {longest_run})" if r_i == 0 else None,
        )

    ax.axhline(65535.0 / 1e4, color="#222222", ls=":", lw=1.2, label="16-bit ADC ceiling (65,535)")
    ax.fill_between(
        wl5,
        spec_lo / 1e4,
        spec_hi / 1e4,
        color=PALETTE["prior_band"],
        alpha=0.50,
        label=f"True 0.5×–2.0× prior spectra ({min(max_05, max_20)/1e4:.1f}–{max(max_05, max_20)/1e4:.1f}×10⁴)",
    )
    ax.plot(wl5, raw_row / 1e4, color=PALETTE["raw"], lw=1.4, label="Raw clipped spectrum")
    ax.plot(wl5, recB_row / 1e4, color=PALETTE["routeB"], lw=2.0, label=f"Route B Exact Tobit (peak {max_10:,.0f})")
    ax.plot(wl5, recA_row / 1e4, color=PALETTE["routeA"], lw=1.5, ls="--", label=f"Route A (collapses to {a_sat_max/1e3:.1f}k < 65.5k)")
    ax.set_xlim(420, 1020)
    ax.set_ylim(0, 14.5)
    ax.set_title(f"(c) Broadband 16-bit Saturation — Att 05 (6C02057, frame {fr_sat})")
    ax.set_xlabel("Wavelength λ (nm)")
    ax.set_ylabel(r"Intensity ($\times 10^4$ ADC counts)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.92)

    # (d) Exact Duplicate Edge Columns (Att 6 cols 0..7 and cols 2039..2046)
    ax = axes[1, 1]
    fr_edge = 500
    cols_left = np.arange(0, 8)
    cols_right = np.arange(2039, 2047)
    x_left = np.arange(len(cols_left))
    x_right = np.arange(len(cols_right)) + 10.0

    ax.axvspan(-0.4, 1.4, color="#D6EAF8", alpha=0.75, label="Duplicate edge cols (0=1=2, 2046=2045; bit 2)")
    ax.axvspan(16.6, 17.4, color="#D6EAF8", alpha=0.75)
    ax.plot(x_left, raw6["intensity"][fr_edge, cols_left], "o-", color=PALETTE["raw"], lw=1.5, ms=4.0, label="Raw (exact flat copies at boundaries)")
    ax.plot(x_right, raw6["intensity"][fr_edge, cols_right], "o-", color=PALETTE["raw"], lw=1.5, ms=4.0)
    ax.plot(x_left, zB6["reconstructed"][fr_edge, cols_left], "s-", color=PALETTE["routeB"], lw=1.9, ms=3.8, label="Route B (unsupported edge tied to supported knots)")
    ax.plot(x_right, zB6["reconstructed"][fr_edge, cols_right], "s-", color=PALETTE["routeB"], lw=1.9, ms=3.8)
    ax.plot(x_left, zA6["reconstructed"][fr_edge, cols_left], "^--", color=PALETTE["routeA"], lw=1.4, ms=3.6, label="Route A (edge masked)")
    ax.plot(x_right, zA6["reconstructed"][fr_edge, cols_right], "^--", color=PALETTE["routeA"], lw=1.4, ms=3.6)

    ax.axvline(8.5, color="#888888", ls=":", lw=1.0)
    ax.set_ylim(80, 1860)
    ax.text(3.5, 1770, "Blue edge\n(339.4–342.1 nm)", ha="center", va="top", fontsize=7.8, color="#444444")
    ax.text(13.5, 1340, "NIR edge\n(1021.3–1023.3 nm)", ha="center", va="top", fontsize=7.8, color="#444444")
    ax.set_xticks([0.0, 2.0, 4.0, 6.0, 10.0, 12.0, 14.0, 17.0])
    ax.set_xticklabels(["0", "2", "4", "6", "2039", "2041", "2043", "2046"])
    ax.set_title("(d) Duplicate Boundary Columns — Att 06 (6C02058, frame 500)")
    ax.set_xlabel("Native Channel Index (0-based)")
    ax.set_ylabel("Intensity (ADC counts)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.50), fontsize=7.4, frameon=True, framealpha=0.93)

    fig.suptitle("Q1 Diagnostic I: Pre- vs. Post-Outlier Removal Across Hardware & Transient Defect Classes", y=0.965)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_diag_wavelength_slices(metrics: dict, out_path: Path) -> None:
    """2x3 wavelength cross-sections (6B Att 01 & 6C Att 07) with Na and K doublet insets."""
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.6), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.075, top=0.875, wspace=0.20, hspace=0.33)

    configs = [
        (1, "6B03205", [(200, "Early blow"), (700, "Mid blow"), (1250, "Late blow")], (584, 594), (762, 773)),
        (7, "6C02059", [(260, "Early blow"), (820, "Mid blow"), (1300, "Late blow")], (585, 595), (763, 774)),
    ]

    for row_i, (att, hn, frames, na_rng, k_rng) in enumerate(configs):
        sel = str(metrics["heats"][att - 1]["fallback"]["selected"])
        raw, zB, zA = load_heat_artifacts(att, hn, sel)
        wl = zB["wavelengths"]
        t_phys = zB["t_phys"]
        for col_i, (fr, stage) in enumerate(frames):
            ax = axes[row_i, col_i]
            y_raw = raw["intensity"][fr].astype(float)
            y_B = zB["reconstructed"][fr]
            y_A = zA["reconstructed"][fr]

            ax.plot(wl, y_raw / 1e3, color=PALETTE["raw"], lw=1.1, alpha=0.80, label="Raw")
            ax.plot(wl, y_B / 1e3, color=PALETTE["routeB"], lw=1.45, label="Route B")
            ax.plot(wl, y_A / 1e3, color=PALETTE["routeA"], lw=1.05, ls="--", alpha=0.85, label="Route A")
            ax.set_xlim(float(wl[0]), float(wl[-1]))
            ymax = float(max(y_raw.max(), y_B.max())) / 1e3
            ax.set_ylim(0, ymax * 1.24)
            ax.set_title(f"Att {att:02d} ({hn}) — {stage} (t_phys = {t_phys[fr]:.1f} s)", fontsize=9.8)
            ax.set_xlabel("Wavelength λ (nm)")
            if col_i == 0:
                ax.set_ylabel(r"Intensity ($\times 10^3$ ADC counts)")
            ax.grid(True, ls=":", alpha=0.45)

            if col_i == 0:
                ins = ax.inset_axes([0.11, 0.56, 0.35, 0.37])
                rng_w, lbl = na_rng, "Na 589 nm"
            else:
                ins = ax.inset_axes([0.10, 0.56, 0.37, 0.37])
                rng_w, lbl = (na_rng, "Na 589 nm") if col_i == 1 else (k_rng, "K 766.5/769.9 nm")

            m = (wl >= rng_w[0]) & (wl <= rng_w[1])
            ins.plot(wl[m], y_raw[m] / 1e3, color=PALETTE["raw"], lw=1.1, marker=".", ms=2.5)
            ins.plot(wl[m], y_B[m] / 1e3, color=PALETTE["routeB"], lw=1.5)
            ins.plot(wl[m], y_A[m] / 1e3, color=PALETTE["routeA"], lw=1.1, ls="--")
            ins.set_title(lbl, fontsize=7.6, pad=2)
            ins.tick_params(labelsize=6.7)
            ins.grid(True, ls=":", alpha=0.45)
            ins.patch.set_facecolor("#FAFBFC")
            ins.patch.set_alpha(0.96)
            if row_i == 0 and col_i == 0:
                ax.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.suptitle("Q1 Diagnostic II: Typical Time-Instant Wavelength Cross-Sections & Na / K Doublet Preservation", y=0.965)
    fig.text(
        0.5,
        0.916,
        "Top: 6B group (Att 01) | Bottom: 6C group (Att 07). Insets confirm Route B preserves Na 589 nm and K 766.5/769.9 nm doublet shapes and inter-peak saddles.",
        ha="center",
        fontsize=8.6,
        color="#333333",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_diag_time_slices(metrics: dict, out_path: Path) -> None:
    """3-row temporal cross-sections across 6B Att 4, 6C Att 5 (breakpoint + O2-clock), and 6C Att 7."""
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 10.2), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.06, top=0.90, hspace=0.36)

    def plot_heat_channels(ax, att, hn, title_prefix, show_o2_inset=False):
        sel = str(metrics["heats"][att - 1]["fallback"]["selected"])
        raw, zB, _ = load_heat_artifacts(att, hn, sel)
        wl = zB["wavelengths"]
        t_phys = zB["t_phys"]
        t_nom = zB["t_nominal"]
        seg = zB["segment_id"]
        raw_I = raw["intensity"].astype(float)
        recB = zB["reconstructed"]
        t_disp, _, t_b = display_time_offsets(t_phys, seg)

        na_idx = int(np.argmin(np.abs(wl - (588.6 if hn.startswith("6B") else 589.6))))
        k_idx = int(np.argmin(np.abs(wl - (765.9 if hn.startswith("6B") else 766.8))))
        c_idx = int(np.argmin(np.abs(wl - 700.0)))

        channels = [
            (na_idx, f"Na ({wl[na_idx]:.1f} nm)", PALETTE["na"]),
            (k_idx, f"K ({wl[k_idx]:.1f} nm)", PALETTE["k766"]),
            (c_idx, f"Continuum ({wl[c_idx]:.1f} nm)", PALETTE["cont"]),
        ]

        segs = np.unique(seg)
        for ch_idx, lbl, col in channels:
            for s in segs:
                rows = seg == s
                ax.plot(t_disp[rows], raw_I[rows, ch_idx] / 1e4, color=col, lw=0.75, alpha=0.35)
                ax.plot(
                    t_disp[rows],
                    recB[rows, ch_idx] / 1e4,
                    color=col,
                    lw=1.65,
                    label=lbl if s == 0 else None,
                )

        if len(segs) > 1 and t_b is not None:
            seg0_end = float(t_phys[seg == 0][-1])
            ax.axvline(t_b, color=PALETTE["break"], ls="--", lw=1.7)
            ax.axvspan(t_b, t_disp[-1], color="#FADBD8", alpha=0.25)
            ax.text(
                t_b - (t_disp[-1] - t_disp[0]) * 0.015,
                ax.get_ylim()[1] * 0.90,
                f"Stop-blow break\nseg 0 = {seg0_end:.1f} s\n(piecewise; gap unobserved)",
                color=PALETTE["break"],
                fontsize=7.9,
                fontweight="bold",
                ha="right",
                va="top",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#E6B0AA", alpha=0.90),
            )

        if raw_I.max() >= 65535.0:
            ax.axhline(6.5535, color="#333333", ls=":", lw=1.0, alpha=0.8)

        ax.set_xlim(float(t_disp[0]), float(t_disp[-1]))
        ax.set_ylabel(r"Intensity ($\times 10^4$ counts)")
        ax.set_title(title_prefix, fontsize=10.2)
        ax.grid(True, ls=":", alpha=0.45)
        ax.legend(loc="upper left", ncol=3, fontsize=8.0, frameon=True, framealpha=0.92)

        if show_o2_inset:
            ax.set_ylim(0, 16.2)
            t_lo = zB["t_phys_lo"]
            t_hi = zB["t_phys_hi"]
            rows0 = seg == 0
            ins = ax.inset_axes([0.39, 0.57, 0.25, 0.36])
            ins.fill_between(t_nom[rows0], t_lo[rows0], t_hi[rows0], color=PALETTE["prior_band"], alpha=0.35, label="Jump bracket")
            ins.plot(t_nom[rows0], t_phys[rows0], color=PALETTE["o2"], lw=1.7, label="Q0 0.5 s Grid")
            ins.plot([0, float(t_nom[rows0][-1])], [0, float(t_nom[rows0][-1])], color="#777777", ls="--", lw=1.0, label="Nominal 1:1")
            ins.set_title("Att 05 Q0 Clock (Offline Only)", fontsize=7.3, pad=2)
            ins.set_xlabel("t_nominal (s)", fontsize=6.5, labelpad=1)
            ins.set_ylabel("t_phys (s)", fontsize=6.5, labelpad=1)
            ins.tick_params(labelsize=6.3, pad=1)
            ins.grid(True, ls=":", alpha=0.45)
            ins.patch.set_facecolor("#FAFBFC")
            ins.patch.set_alpha(0.97)
            ins.legend(loc="upper left", fontsize=5.8, frameon=True, framealpha=0.92)
            clk = metrics["heats"][4]["ablations"]["clock"]
            ins.text(
                0.96, 0.08,
                f"{clk['nominal_seconds']:.1f} → {clk['phys_seconds']:.1f} s\n"
                f"[{clk['phys_lo_seconds']:.1f}, {clk['phys_hi_seconds']:.1f}] | Δ={clk['relative_l2']*100:.2f}%",
                transform=ins.transAxes, ha="right", va="bottom", fontsize=5.9,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CCCCCC", alpha=0.92),
            )

    plot_heat_channels(
        axes[0], 4, "6B03271",
        "(a) 6B Continuous Blow — Att 04 (6B03271): Raw (faint) vs. Route B Smooth Tracking (solid)",
    )
    plot_heat_channels(
        axes[1], 5, "6C02057",
        "(b) 6C Dropped-Row Blow + Stop-Blow Breakpoint (751|752) — Att 05 (6C02057): Q0 t_phys Expansion & Tobit Peaks > 65,535",
        show_o2_inset=True,
    )
    plot_heat_channels(
        axes[2], 7, "6C02059",
        "(c) 6C Extended Post-Stop Tail + Breakpoint (1434|1435) — Att 07 (6C02059): Clean Discontinuity Across Stop-Blow",
    )
    axes[2].set_xlabel("Offline Physical Time t_phys (s; seg 1 piecewise-abutted at break, gap duration unobserved)")

    fig.suptitle("Q1 Diagnostic III: Characteristic Wavelength Time-Series Cross-Sections & Breakpoint Behavior", y=0.965)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_diag_residuals_and_masks(metrics: dict, df: pd.DataFrame, out_path: Path) -> None:
    """2x2 summary: bitmask map, standardized residual distributions, and 10-heat Route B vs A metrics."""
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), dpi=300)
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.075, top=0.895, wspace=0.23, hspace=0.32)

    # (a) Spatial-Temporal Outlier Bitmask Map on Att 06 (6C02058)
    ax = axes[0, 0]
    _, zB6, _ = load_heat_artifacts(6, "6C02058", str(metrics["heats"][5]["fallback"]["selected"]))
    fl6 = zB6["flags"]
    wl6 = zB6["wavelengths"]
    t6 = zB6["t_phys"]
    cat = np.zeros_like(fl6, dtype=np.uint8)
    cat[(fl6 & 32) != 0] = 1
    cat[(fl6 & 8) != 0] = 2
    cat[(fl6 & 16) != 0] = 3
    cat[(fl6 & 4) != 0] = 4
    cat[(fl6 & 2) != 0] = 5
    cat[(fl6 & 1) != 0] = 6

    h_blk, w_blk = 4, 4
    nh, nw = cat.shape[0] // h_blk, cat.shape[1] // w_blk
    cat_vis = cat[:nh * h_blk, :nw * w_blk].reshape(nh, h_blk, nw, w_blk).max(axis=(1, 3))
    cmap_mask = colors.ListedColormap(["#F7F9FB", "#D6EAF8", "#AED6F1", "#F39C12", "#8E44AD", "#2C3E50", "#C0392B"])
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5]
    ax.imshow(
        cat_vis,
        aspect="auto",
        origin="lower",
        extent=[float(wl6[0]), float(wl6[-1]), float(t6[0]), float(t6[-1])],
        cmap=cmap_mask,
        norm=colors.BoundaryNorm(bounds, cmap_mask.N),
        interpolation="nearest",
    )
    b6 = metrics["heats"][5]["routeB"]["bit_counts"]
    n_adv6 = len(metrics["heats"][5]["routeB"]["advisory_events"])
    legend_handles = [
        Patch(facecolor="#C0392B", label=f"Bit 1 Sat ({b6['1']:,})"),
        Patch(facecolor="#2C3E50", label=f"Bit 2 DupEdge ({b6['2']:,})"),
        Patch(facecolor="#8E44AD", label=f"Bit 4 Hot118 ({b6['4']:,})"),
        Patch(facecolor="#AED6F1", label=f"Bit 8 Sec1150 ({b6['8']:,})"),
        Patch(facecolor="#F39C12", label=f"Bit 16 Tier2 ({b6['16']:,})"),
        Patch(facecolor="#D6EAF8", label=f"Bit 32 AdvFrame ({n_adv6} fr)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", ncol=2, fontsize=6.9, frameon=True, framealpha=0.93)
    ax.set_title("(a) Independent Outlier Bitmask Map — Att 06 (6C02058)")
    ax.set_xlabel("Wavelength λ (nm)")
    ax.set_ylabel("Offline Physical Time t_phys (s)")

    # (b) Standardized Residual Distribution on Unclipped Valid Pixels (Att 1 6B & Att 7 6C)
    ax = axes[0, 1]
    bins = np.linspace(-5.5, 5.5, 111)
    centers = 0.5 * (bins[:-1] + bins[1:])
    for att, hn, route_tag, col, ls, lbl_prefix in [
        (1, "6B03205", "B", PALETTE["routeB"], "-", "Route B · Att 01 (6B)"),
        (7, "6C02059", "B", PALETTE["o2"], "-", "Route B · Att 07 (6C)"),
        (7, "6C02059", "A", PALETTE["routeA"], "--", "Route A · Att 07 (6C)"),
    ]:
        sel = str(metrics["heats"][att - 1]["fallback"]["selected"])
        raw_h, zBh, zAh = load_heat_artifacts(att, hn, sel)
        zh = zBh if route_tag == "B" else zAh
        noise = metrics["heats"][att - 1]["routeB"]["noise"]
        s0, g = noise["sigma0"], noise["g"]
        I_f = raw_h["intensity"].astype(float)
        valid = (zh["flags"] & (1 | 2 | 4 | 16)) == 0
        z = (I_f[valid] - zh["reconstructed"][valid]) / np.sqrt(s0 * s0 + g * np.maximum(I_f[valid], 0.0))
        med = float(np.median(z))
        mad = float(1.5 * np.median(np.abs(z - med)))
        hist, _ = np.histogram(z, bins=bins, density=True)
        ax.plot(centers, hist, color=col, lw=1.75, ls=ls, label=f"{lbl_prefix} (1.5×MAD={mad:.2f})")

    ref_y = (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * centers ** 2)
    ax.plot(centers, ref_y, color="#333333", ls=":", lw=1.3, label="Unit-scale N(0,1) reference")
    ax.set_xlim(-5.2, 5.2)
    ax.set_title(r"(b) Standardized Residual Density $z = (I - \hat{I}) / \sigma(I)$")
    ax.set_xlabel("Standardized Residual z")
    ax.set_ylabel("Probability Density")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)

    # (c) 10-Heat Quantitative Comparison: Blind Clean & Injected Spikes RMSE/sigma
    ax = axes[1, 0]
    x = np.arange(len(df))
    w = 0.20
    ax.bar(x - 1.5 * w, df["routeB_blind_hold_rmse_over_sigma"], w, color=PALETTE["routeB"], label="Route B: Clean Holdout")
    ax.bar(x - 0.5 * w, df["routeA_blind_hold_rmse_over_sigma"], w, color=PALETTE["routeA"], alpha=0.85, label="Route A: Clean Holdout")
    ax.bar(x + 0.5 * w, df["routeB_blind_spikes_rmse_over_sigma"], w, color="#4292C6", hatch="//", edgecolor="white", lw=0.3, label="Route B: Blind Spikes")
    ax.bar(x + 1.5 * w, df["routeA_blind_spikes_rmse_over_sigma"], w, color="#FDAE6B", hatch="//", edgecolor="white", lw=0.3, label="Route A: Blind Spikes")
    ax.axhline(3.0, color=PALETTE["sat"], ls="--", lw=1.2, label="Clean gate (3.0σ)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"A{int(a):02d}\n{h[:2]}" for a, h in zip(df["attachment"], df["heat"])], fontsize=8.0)
    ax.set_ylabel("Normalized Error (RMSE / σ)")
    ax.set_ylim(0, 10.6)
    ax.set_title("(c) 10-Heat Paired Benchmark: Blind Clean & Spike Recovery")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper left", ncol=2, fontsize=7.3, frameon=True, framealpha=0.92)

    # (d) 10-Heat Artificial Saturation Plateau Recovery (rel_L2 %)
    ax = axes[1, 1]
    w2 = 0.34
    b_plat = df["routeB_blind_plateau_rel_l2"] * 100.0
    a_plat = df["routeA_blind_plateau_rel_l2"] * 100.0
    bars_b = ax.bar(x - w2 / 2, b_plat, w2, color=PALETTE["routeB"], label="Route B (Exact Tobit + SVD shrink)")
    ax.bar(x + w2 / 2, a_plat, w2, color=PALETTE["routeA"], alpha=0.88, label="Route A (2D Tensor B-Spline)")
    ax.axhline(8.0, color=PALETTE["sat"], ls="--", lw=1.3, label="Plateau acceptance gate (8.0%)")
    for bar, val in zip(bars_b, b_plat):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.45, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.7, color=PALETTE["routeB"], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"A{int(a):02d}\n{h[:2]}" for a, h in zip(df["attachment"], df["heat"])], fontsize=8.0)
    ax.set_ylabel("Plateau Relative L₂ Error (%)")
    ax.set_ylim(0, max(float(a_plat.max()) * 1.15, 65.0))
    ax.set_title("(d) 10-Heat Paired Benchmark: Blind Artificial Saturation Plateaus")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)

    fig.suptitle("Q1 Diagnostic IV: Bitmask Structure, Residual Scale & 10-Heat Route B vs. Route A Benchmarks", y=0.968)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    t0 = perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(DOC_DIR / "q1_validation_metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    df = pd.read_csv(DOC_DIR / "q1_summary_table.csv")

    generated = []
    for h_info in metrics["heats"]:
        att = int(h_info["att_idx"])
        hn = h_info["heat_no"]
        row_s = df.loc[df["attachment"] == att].iloc[0]
        out_3d = FIG_DIR / f"q1_3d_att{att:02d}_{hn}.png"
        plot_single_3d_heat(h_info, row_s, out_3d)
        generated.append(out_3d.name)
        print(f"Saved {out_3d.name}", flush=True)

    out_ov = FIG_DIR / "q1_3d_all10_overview.png"
    plot_all10_overview(metrics, df, out_ov)
    generated.append(out_ov.name)
    print(f"Saved {out_ov.name}", flush=True)

    diag_jobs = [
        ("q1_diag_pre_post_anomalies.png", lambda p: plot_diag_pre_post_anomalies(metrics, p)),
        ("q1_diag_wavelength_slices.png", lambda p: plot_diag_wavelength_slices(metrics, p)),
        ("q1_diag_time_slices.png", lambda p: plot_diag_time_slices(metrics, p)),
        ("q1_diag_residuals_and_masks.png", lambda p: plot_diag_residuals_and_masks(metrics, df, p)),
    ]
    for fname, fn in diag_jobs:
        out_p = FIG_DIR / fname
        fn(out_p)
        generated.append(fname)
        print(f"Saved {fname}", flush=True)

    elapsed = perf_counter() - t0
    print(f"Generated {len(generated)} figures under {FIG_DIR} in {elapsed:.2f} s", flush=True)


if __name__ == "__main__":
    main()
