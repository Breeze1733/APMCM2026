"""Render the six Q0 diagnostics from the read-only Wave 1 exports."""
import sys

sys.dont_write_bytecode = True

import csv
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import SimpleNamespace
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image

from features_q0 import BlindQueryInput, FullQueryInput, oxygen, transform
from templates_q0 import DENSE, build


PACKAGE = Path(__file__).resolve().parents[1]
RESULTS = PACKAGE / "results"
CACHE = PACKAGE.parents[2] / ".cache" / "q0-hyx"
FIGURES = PACKAGE / "figures"
NAMES = (
    "fig_q0_01_all10_missingness_and_templates.png",
    "fig_q0_02_att5_warping_paths_and_gap_heatmap.png",
    "fig_q0_03_blind_deletion_4mode_benchmark.png",
    "fig_q0_04_slope_distortion_and_p0_failure_boundary.png",
    "fig_q0_05_cross_modal_corroboration_and_landmarks.png",
    "fig_q0_06_att5_att6_zoomed_burst_diagnostics.png",
)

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
INK = "#283746"
GRID = "#DDE2E8"
P0, INV, DTW, P1, FULL = ("P0_IVS_Clock", "O2_Template_Inv", "O2_Only_DTW",
                          "P1_SC_WMDTW", "P2b_Full")
B0, PURE, COW, BLIND1, BLIND = ("B0_RowLinear", "P2a_COW_Pure", "P2a_COW_Anchored",
                               "P1_Blind", "P2b_Blind")
NOM = "Nominal"
ASSISTED = (P0, INV, DTW, P1, FULL)
OXYGEN_BLIND = (B0, PURE, COW, BLIND1, BLIND)
CLOCKS = (NOM, P0, INV, DTW, FULL, B0, COW, BLIND)
METHOD = {
    NOM: ("Nominal", COLORS["raw"], "--"), P0: ("P0 IVS", COLORS["main"], "-"),
    INV: ("O2 Inv", COLORS["o2"], "--"), DTW: ("O2 DTW", COLORS["teal"], ":"),
    P1: ("P1 SC-WMDTW", "#405E78", "-."), FULL: ("P2b full", COLORS["purple"], "-."),
    B0: ("B0 row-linear", COLORS["baseline"], "--"), PURE: ("COW pure", "#916230", ":"),
    COW: ("COW anchored", "#51436E", "-"), BLIND1: ("P1 blind", "#47687B", "--"),
    BLIND: ("P2b blind", COLORS["gap"], "-."),
}
CAMPAIGNS = {"6B": (1, 2, 3, 4), "6C": (6, 7, 8, 9, 10)}
CAMPAIGN_COLORS = {"6B": COLORS["main"], "6C": COLORS["teal"]}
PLATEAU_S = (310, 560)  # Wave 1 inventory audit interval on the P0 clock.
NOMINAL_STEP_S = .5


def read_csv(name):
    with (RESULTS / f"q0_{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_bytes())


class Artifacts:
    def __init__(self, arrays, manifest):
        self.arrays = arrays
        self.entries = manifest["entries"]
        self.summary = read_json(RESULTS / "q0_benchmark_summary.json")
        self.handoff = read_json(RESULTS / "q0_timebase_handoff.json")["heats"]
        self.cross = read_json(RESULTS / "q0_cross_modal_corroboration.json")["heats"]
        if (self.summary["config"], self.summary["source_hashes"]) != (
                manifest["config"], manifest["source_hashes"]):
            raise ValueError("Wave 1 summary and path archive identify different runs")
        self.benchmark = read_csv("blind_deletion_benchmark")
        self.means = {
            (int(r["suite"]), r["truth_kind"], r["pattern"], r["method"]): r
            for r in self.benchmark if r["row_kind"] == "heat_balanced_mean"
        }
        self.att5_gaps = read_csv("att5_gap_inventory")
        self.gaps = {(int(r["heat"]), int(r["row_edge_id"])): r
                     for r in read_csv("all10_gap_inventory")}
        self.heats = {}
        for att in range(1, 11):
            key = f"h{att}_observed"
            t = arrays[f"{key}_truth"]
            paths = self.paths(key)
            raw = arrays[f"{key}_raw_signals"]
            channels = dict(zip(self.entries[key]["signal_order"], raw.T, strict=True))
            gas_opt = BlindQueryInput(channels["co2"], channels["co"],
                                      channels["r_na_tot"], channels["r_k_tot"])
            meta = self.handoff[str(att)]
            if meta["seg0"] != [0, len(t) - 1] or not np.array_equal(t, paths[P0]):
                raise ValueError(f"Inconsistent segment-0 reference for Att {att}")
            nominal = NOMINAL_STEP_S * np.arange(len(t))
            self.heats[att] = SimpleNamespace(
                t_phys=t, t_nom=nominal, paths={NOM: nominal, **paths},
                raw=FullQueryInput(gas_opt, channels["cum_o2"]), name=meta["heat_no"],
            )

    def paths(self, key):
        return dict(zip(self.entries[key]["method_order"], self.arrays[f"{key}_paths"], strict=True))

    def score(self, case, method, metric):
        value = self.means[(*case, method)][metric]
        return float(value) if value else np.nan


def panel(ax, title="", x=None, y=None, grid="y"):
    ax.set_title(title, loc="left", pad=6)
    ax.set(xlabel=x, ylabel=y)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=.55, alpha=.85)


def header(fig, title, subtitle=None, handles=(), ncols=None):
    top = .925 if handles else .949
    fig.get_layout_engine().set(rect=(.008, .007, .984, top - .007))
    fig.suptitle(title, y=.99)
    if subtitle:
        fig.text(.5, .967, subtitle, ha="center", va="top", color=INK, fontsize=9)
    if handles:
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .947),
                   ncols=ncols or len(handles), frameon=False)


def method_line(method, **kwargs):
    label, color, style = METHOD[method]
    return Line2D([], [], **({"label": label, "color": color, "linestyle": style} | kwargs))


def draw_method(ax, x, y, method):
    _, color, style = METHOD[method]
    ax.plot(x, y, color=color, linestyle=style, lw=1.65 if method == P0 else 1.2,
            zorder=4 if method == P0 else 3)


def stage_edges(heat, axis):
    # Q2 BOF stages use 450 m3 and 85% of total segment-relative oxygen.
    volume = heat.raw.cum_o2 - heat.raw.cum_o2[0]
    return [axis[0], *axis[np.searchsorted(volume, [450, .85 * volume[-1]])], axis[-1]]


def mark_stages(ax, edges, label=True):
    for i, (left, right) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        if i == 1:
            ax.axvspan(left, right, color=COLORS["main"], alpha=.045, zorder=0)
        if i:
            ax.axvline(left, color=COLORS["raw"], linestyle=":", linewidth=.85, zorder=1)
        if label:
            ax.text((left + right) / 2, .97, ("I", "II", "III")[i],
                    transform=ax.get_xaxis_transform(), ha="center", va="top",
                    color=INK, fontsize=8, fontweight="bold")


def all_heats(data):
    fig = plt.figure(figsize=(12, 9.2), layout="constrained")
    grid = fig.add_gridspec(3, 1, height_ratios=(1.04, 1, 1))
    overview = grid[0].subgridspec(1, 3, width_ratios=(1, 1.25, 1))
    a, b, c = [fig.add_subplot(overview[i]) for i in range(3)]
    heats = list(data.heats.values())
    atts = np.arange(1, 11)
    counts = [len(h.t_phys) for h in heats]
    nominal = np.array([h.t_nom[-1] for h in heats])
    physical = np.array([h.t_phys[-1] for h in heats])
    compression = physical / nominal
    colors = [COLORS["gap"] if att == 5 else
              CAMPAIGN_COLORS["6B" if att in CAMPAIGNS["6B"] else "6C"] for att in atts]
    panel(a, "(a) Retained rows", "Attachment (ID)", "Segment 0 rows (count)")
    a.bar(atts, counts, color=colors, width=.71)
    dense_counts = [counts[i - 1] for i in DENSE]
    a.text(.98, .97, f"Dense range {min(dense_counts)}-{max(dense_counts)}",
           transform=a.transAxes, ha="right", va="top", color=INK, fontsize=8)
    a.bar_label(a.containers[0], labels=[str(n) if n == counts[4] else "" for n in counts],
                padding=3, color=COLORS["gap"])
    a.set_ylim(0, 1740)
    panel(b, "(b) Nominal and P0 durations", "Attachment (ID)", "Duration (s)")
    b.vlines(atts, nominal, physical, color=colors, lw=1.5, alpha=.8)
    b.plot(atts, nominal, "o", mfc="white", mec=COLORS["raw"], label="Nominal", ms=5)
    b.scatter(atts, physical, c=colors, marker="D", label="P0 physical", s=22, zorder=3)
    b.legend(frameon=False, loc="lower right")
    b.annotate(f"{nominal[4]:.1f} to {physical[4]:.2f} s", (5, nominal[4]),
               xytext=(8, 34), textcoords="offset points", fontsize=8, color=COLORS["gap"])
    panel(c, "(c) Clock compression", "Attachment (ID)", r"$t_{phys}/t_{nom}$ (ratio)")
    c.axhline(1, color=COLORS["raw"], linestyle=":", linewidth=.9)
    c.scatter(atts, compression, c=colors, s=34, zorder=3)
    dense_ratios = compression[atts != 5]
    c.text(.98, .97, f"Dense range {dense_ratios.min():.2f}-{dense_ratios.max():.2f}",
           transform=c.transAxes, ha="right", va="top", color=INK, fontsize=8)
    c.annotate(f"{compression[4]:.3f}x", (5, compression[4]), xytext=(0, -10),
               textcoords="offset points", ha="center", va="top", color=COLORS["gap"])
    c.set_ylim(.93, 2.34)
    for ax in (a, b, c):
        ax.set(xticks=atts, xlim=(.4, 10.6))

    signals = {}
    stages = {}
    for att, heat in data.heats.items():
        t = heat.t_phys / heat.t_phys[-1]
        stages[att] = stage_edges(heat, t)
        scaled, _ = transform(heat.raw.blind)
        signals[att] = (t, np.column_stack((oxygen(heat.raw), scaled[:, [0, 1, 3]])))
    cuts = np.median([stages[i] for i in DENSE], axis=0)
    template = build(data.heats, data.handoff["5"]["training_ids"])
    labels = ("Relative cumulative O2", "Normalized CO2", "Normalized CO", "Normalized K / total")
    signal_axes = [fig.add_subplot(slot) for row in (1, 2) for slot in grid[row].subgridspec(1, 2)]
    for i, (ax, ylabel) in enumerate(zip(signal_axes, labels, strict=True)):
        panel(ax, f"({chr(100+i)}) {ylabel}", "P0 blow progress (%)", "Scaled signal (1)")
        mark_stages(ax, 100 * cuts)
        for group, ids in CAMPAIGNS.items():
            for att in ids:
                t, y = signals[att]
                ax.plot(100 * t, y[:, i], color=CAMPAIGN_COLORS[group], lw=.8, alpha=.30)
        ax.plot(100 * template.t / template.t[-1], template.x[:, [0, 1, 2, 4][i]],
                color=INK, lw=1.55, linestyle="--", zorder=3)
        t, y = signals[5]
        ax.plot(100 * t, y[:, i], color=COLORS["gap"], lw=1.2, zorder=4)
        ax.set(xlim=(0, 100), ylim=(-.045, max(1.12, 1.13 * max(y[:, i].max()
                                                                  for _, y in signals.values()))))
    handles = [Line2D([], [], color=CAMPAIGN_COLORS[g], label=f"{g}  (Att {ids[0]}-{ids[-1]})")
               for g, ids in CAMPAIGNS.items()]
    handles += [Line2D([], [], color=COLORS["gap"], label="Att 5  (6C02057)"),
                Line2D([], [], color=INK, linestyle="--", label="All-9 median template")]
    header(fig, "Q0 | Segment-0 missingness and process templates",
           "BOF stages I-III use dense-median P0 progress at 450 m3 and 85% of cumulative oxygen.",
           handles)
    return fig


def att5_warping(data):
    heat = data.heats[5]
    meta = data.handoff["5"]
    t = heat.t_phys
    k = np.arange(len(t))
    stages = stage_edges(heat, k)
    plateau = np.interp(PLATEAU_S, t, k)
    bursts = {int(r["plc_update_id"]): (int(r["update_left"]), int(r["update_right"]))
              for r in data.att5_gaps if r["burst_gt15"] == "True"}
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(11.8, 8.9), layout="constrained",
                                  gridspec_kw={"height_ratios": (1, 1, .88)}, sharex=True)
    panel(a, "(a) Warping paths and P0 bracket", y="Estimated time (s)")
    panel(b, "(b) Deviation from intact P0 reference", y=r"$\hat t-t_{phys}$ (s, symlog)")
    panel(c, "(c) Local row-edge span and candidate PLC bursts",
          "Raw row index k (rows, zero based)", "Clock", grid=None)
    for ax in (a, b):
        mark_stages(ax, stages)
    for ax, offset in ((a, 0), (b, t)):
        ax.fill_between(k, np.asarray(meta["p0_lo"]) - offset,
                        np.asarray(meta["p0_hi"]) - offset, color=COLORS["main"], alpha=.13)
        for method in CLOCKS:
            draw_method(ax, k, heat.paths[method] - offset, method)
        ax.axvspan(*plateau, color=COLORS["baseline"], alpha=.09, linewidth=0)
    a.set_ylim(top=max(meta["p0_hi"]) * 1.16)
    b.set_yscale("symlog", linthresh=45)
    b.set(ylim=(-520, 150), yticks=[-400, -100, -40, 0, 40, 100],
          yticklabels=["-400", "-100", "-40", "0", "40", "100"])
    dt = np.stack([np.diff(heat.paths[m]) for m in CLOCKS])
    limit = 12
    hm = c.pcolormesh(k, np.arange(len(CLOCKS) + 1), dt, cmap="Blues",
                      norm=PowerNorm(.55, vmin=0, vmax=limit), shading="flat", rasterized=True)
    c.axvspan(*plateau, facecolor=COLORS["baseline"], alpha=.16, linewidth=0)
    for x in stages[1:-1]:
        c.axvline(x, color=INK, lw=.8, ls="--", alpha=.7)
    for left, right in bursts.values():
        x = (left + right) / 2
        c.axvline(x, color=COLORS["gap"], lw=.64, alpha=.68, zorder=4)
        c.plot(x, 1.0, "v", color=COLORS["gap"], ms=3.4, clip_on=False,
               transform=c.get_xaxis_transform(), zorder=5)
    c.set(yticks=np.arange(len(CLOCKS)) + .5, yticklabels=[METHOD[m][0] for m in CLOCKS],
          xlim=(0, k[-1]))
    c.invert_yaxis()
    # Reserve the same right margin above the colorbar to keep the three row axes aligned.
    fig.colorbar(hm, ax=[a, b, c], location="right", shrink=.31, anchor=(0, 0),
                 extend="max" if dt.max() > limit else "neither",
                 label=r"$\Delta t / \Delta k$ (s/row)", ticks=[0, .5, 1, 2, 5, 8, 12])
    handles = [method_line(m) for m in CLOCKS]
    handles += [Patch(facecolor=COLORS["main"], alpha=.13, label="P0 jump-envelope bracket"),
                Patch(facecolor=COLORS["baseline"], alpha=.20, label="Stage II blind-unresolved plateau"),
                Line2D([], [], color=COLORS["gap"], marker="v", lw=.8,
                       label=f"{len(bursts)} PLC intervals with dV > 15 m3")]
    header(fig, "Q0 | Att 5 warping paths and local missingness",
           f"Heat {heat.name}  |  {len(k)} segment-0 rows  |  Plateau audit window {PLATEAU_S[0]}-{PLATEAU_S[1]} s",
           handles, ncols=6)
    fig.get_layout_engine().set(rect=(.01, .007, .98, .894))
    return fig


RHYTHM = {
    "att5_rhythm_realistic": "Att 5 rhythm, realistic",
    "att5_rhythm_updates_only": "Att 5 rhythm, updates only",
}
BLACKOUTS = {
    "contiguous_blackout_plateau": "Blackout, plateau",
    "contiguous_blackout_transition_up": "Blackout, rising transition",
    "contiguous_blackout_transition_down": "Blackout, falling transition",
    "contiguous_blackout_near_boundary": "Blackout, near boundary",
}
SPARSE = {
    "stage_uneven_sparse_forward": "Stage-uneven, forward",
    "uniform_count_matched_forward": "Uniform matched, forward",
    "stage_uneven_sparse_reverse": "Stage-uneven, reverse",
    "uniform_count_matched_reverse": "Uniform matched, reverse",
}
SENSORS = {
    "sensor_clean": "Sensor, clean",
    "sensor_gain_constant": "Sensor, constant gain",
    "sensor_gain_varying": "Sensor, time-varying gain",
    "sensor_low_singles": "Sensor, low single ticks",
}
ANALYTIC = {
    "alias_2tick": "Analytic, 2-tick aliasing",
    "constant": "Analytic, constant signal",
}
DENSE_TRUTH, WALL_TRUTH = "dense_P0", "synthetic_wall"


def benchmark(data):
    groups = (
        (1, DENSE_TRUTH, "1", RHYTHM),
        (2, DENSE_TRUTH, "2", {**BLACKOUTS, "endpoint_loss_head": "Endpoint loss, head",
                               "endpoint_loss_tail": "Endpoint loss, tail"}),
        (3, DENSE_TRUTH, "3", SPARSE),
        (4, DENSE_TRUTH, "4 D", SENSORS),
        (4, WALL_TRUTH, "4 S", {**RHYTHM, **BLACKOUTS, **SENSORS, **ANALYTIC}),
    )
    cases, labels, dividers = [], [], []
    for suite, truth, tag, patterns in groups:
        dividers.append(len(cases) - .5)
        cases.extend((suite, truth, p) for p in patterns)
        labels.extend(f"{tag:<3}   {label}" for label in patterns.values())
    gain = data.summary["gates"]["blind"]["stage_uneven_sparse_forward"]
    forward = cases.index((3, DENSE_TRUTH, "stage_uneven_sparse_forward"))
    fig, axes = plt.subplots(2, 3, figsize=(13, 15.6), layout="constrained")
    fig.get_layout_engine().set(hspace=.025, wspace=.025)
    metrics = (("rmse_abs", "Absolute RMSE (s)"), ("rmse_rel", "Duration-scaled RMSE (s)"),
               ("inj4_f1", "Injected-event F1 (1)"))
    rows = ((ASSISTED, "(a) Regime I | Oxygen-assisted"),
            (OXYGEN_BLIND, "(b) Regime II | Oxygen-blind"))
    for i, (methods, label) in enumerate(rows):
        for j, (metric, title) in enumerate(metrics):
            ax = axes[i, j]
            if j == 0:
                ax.text(0, 1.053, label, transform=ax.transAxes, fontweight="bold", color=INK)
            panel(ax, title, y="Suite / benchmark pattern" if j == 0 else None, grid=None)
            values = np.array([[data.score(case, m, metric) for m in methods] for case in cases])
            rmse = metric != "inj4_f1"
            cmap = plt.get_cmap("Oranges" if rmse else "Blues").with_extremes(bad="#E8EBEE")
            norm = PowerNorm(.53, vmin=0, vmax=100) if rmse else PowerNorm(1, vmin=0, vmax=1)
            hm = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
            ax.set(xticks=np.arange(len(methods)), yticks=np.arange(len(cases)),
                   yticklabels=labels if j == 0 else [],
                   xticklabels=[METHOD[m][0].replace(" ", "\n", 1) for m in methods])
            ax.tick_params(axis="both", length=0)
            ax.spines[["left", "bottom"]].set_visible(False)
            for divider in dividers[1:]:
                ax.axhline(divider, color="white", lw=2.15)
            for y, row in enumerate(values):
                for x, value in enumerate(row):
                    rgba = cmap(norm(value))
                    luminance = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
                    ax.text(x, y, f"{value:.2f}" if np.isfinite(value) else "-",
                            ha="center", va="center", fontsize=8,
                            color=INK if luminance > .50 else "white")
            if i == 1 and j == 0:
                for method in (PURE, COW):
                    ax.add_patch(Rectangle((methods.index(method)-.48, forward-.46), .96, .92,
                                           fill=False, edgecolor=COLORS["main"], lw=1.4))
            if i == 1:
                fig.colorbar(hm, ax=ax, location="bottom", fraction=.025, pad=.065,
                             ticks=[0, 5, 20, 50, 100] if rmse else [0, .25, .5, .75, 1],
                             extend="max" if rmse else "neither")
    note = axes[1, 1].text(
        0, 1.053, f"Forward vs B0   |   COW pure {gain[PURE]['gain']:.1%} lower"
        f"   |   Anchored {gain[COW]['gain']:.1%} lower",
        transform=axes[1, 1].transAxes, color=COLORS["main"], fontsize=8,
    )
    note.set_in_layout(False)
    header(fig, "Q0 | Four-suite blind-deletion benchmark",
           "Heat-balanced means  |  Suites 1-3 and 4 D use dense P0 leave-one-out  |  "
           "4 S uses synthetic wall time\n"
           "F1 uses one-to-one matches at 4 s and assigns 1 to empty/empty cases  |  "
           "Dash = no numeric fit  |  Unresolved P0 paths are diagnostic")
    fig.get_layout_engine().set(rect=(.008, .007, .984, .923))
    return fig


def window_slopes(truth, path, width):
    """Wave 1's disjoint physical windows and interpolation support rule."""
    start = np.arange(truth[0], truth[-1] - width + 1e-8, width)
    left = np.searchsorted(truth, start, side="right") - 1
    right = np.minimum(len(truth) - 1, np.searchsorted(truth, start + width))
    supported = truth[right] - truth[left] <= 2 * width
    grid = np.r_[start, start[-1] + width]
    return (np.diff(np.interp(grid, truth, path)) / width)[supported]


def slope_and_failure(data):
    fig = plt.figure(figsize=(13.2, 9.3), layout="constrained")
    grid = fig.add_gridspec(2, 1)
    first = grid[0].subgridspec(1, 3)
    second = grid[1].subgridspec(1, 2, width_ratios=(1.18, 1))
    a, b, c = [fig.add_subplot(first[i]) for i in range(3)]
    d, e = [fig.add_subplot(second[i]) for i in range(2)]
    methods = (DTW, COW, FULL, BLIND)
    symbols = ("o", "s", "^", "D")
    panel(a, "(a) Supported 10 s windows", r"Slope $s_{ab}$ (ratio, symlog)",
          "Cumulative window share (%)")
    panel(b, "(b) Extreme 10 s slopes", "Alignment method", "Mean fraction of windows (%)")
    panel(c, "(c) 0.5 s minus 1.0 s grid", "Change in absolute RMSE (s)", "Change in 4 s F1 (1)",
          grid="both")
    a.axvspan(0, .25, color=COLORS["gap"], alpha=.07)
    a.axvspan(4, 15, color=COLORS["gap"], alpha=.07)
    a.axvline(1, color=COLORS["raw"], ls=":", lw=1)
    a.set_xscale("symlog", linthresh=.18)
    a.set(xlim=(0, 15), ylim=(0, 102), xticks=(0, .25, 1, 4, 10),
          xticklabels=("0", "0.25", "1", "4", "10"))
    reps = {(r["case_id"], r["method"]): r for r in data.benchmark
            if r["row_kind"] == "replicate" and r["truth_kind"] == DENSE_TRUTH
            and r["pattern"] == "att5_rhythm_realistic"}
    case_ids = sorted({case_id for case_id, _ in reps})
    per_grid = [{m: [] for m in methods} for _ in range(2)]
    for key in case_ids:
        truth = data.arrays[f"{key}_truth"]
        for i, path_key in enumerate((key, key + "_grid05")):
            paths = data.paths(path_key)
            for m in methods:
                slopes = window_slopes(truth, paths[m], 10)
                if i == 0:
                    wave1 = reps[key, m]
                    fractions = ((slopes < .25).mean(), (slopes > 4).mean())
                    if not np.allclose(fractions, [float(wave1["w10_under"]), float(wave1["w10_over"])]):
                        raise ValueError(f"Window scoring differs from Wave 1 for {key} / {m}")
                per_grid[i][m].append(slopes)
    for j, (m, symbol) in enumerate(zip(methods, symbols, strict=True)):
        _, color, style = METHOD[m]
        x = np.sort(np.concatenate(per_grid[0][m]))
        a.step(np.r_[0, x], 100 * np.arange(len(x) + 1) / len(x), where="post",
               color=color, linestyle=style, lw=1.55)
        for i, shift in enumerate((-.18, .18)):
            parts = per_grid[i][m]
            under = 100 * np.mean([(s < .25).mean() for s in parts])
            over = 100 * np.mean([(s > 4).mean() for s in parts])
            b.bar(j + shift, under, width=.31, color=color, alpha=.56 if i == 0 else 1)
            b.bar(j + shift, over, bottom=under, width=.31, facecolor="white", edgecolor=color,
                  hatch="///", lw=.7)
        pairs = [r for r in data.summary["grid_pairs"] if r["method"] == m and
                 r["pattern"] != "observed" and r["passed"] is not None]
        c.scatter([r["delta_rmse_s"] for r in pairs], [r["delta_f1"] for r in pairs],
                  s=17, color=color, marker=symbol, alpha=.54, lw=0,
                  label=f"{METHOD[m][0]}  {sum(r['passed'] for r in pairs)}/{len(pairs)}")
    a.text(.03, .96, "1.0 s template grid", transform=a.transAxes, va="top", fontsize=8, color=INK)
    b.set(xticks=np.arange(len(methods)),
          xticklabels=[METHOD[m][0].replace(" ", "\n", 1) for m in methods])
    b.legend(handles=[Patch(facecolor=COLORS["raw"], label="Below 0.25"),
                      Patch(facecolor="white", edgecolor=COLORS["raw"], hatch="///", label="Above 4")],
             loc="upper right", frameon=False)
    b.text(.02, .97, "Left bar 1.0 s\nRight bar 0.5 s", transform=b.transAxes, va="top",
           color=INK, fontsize=8)
    b.margins(y=.24)
    c.add_patch(Rectangle((-1, -.05), 2, .10, facecolor=COLORS["o2"], alpha=.15,
                          edgecolor="none", zorder=0))
    c.axvline(0, color=COLORS["raw"], lw=.7)
    c.axhline(0, color=COLORS["raw"], lw=.7)
    c.legend(title="Pairs within 1 s RMSE and 0.05 F1", title_fontsize=8, loc="upper left",
             frameon=True, edgecolor="white", facecolor="white")
    c.margins(x=.08, y=.24)

    panel(d, "(d) Sensor degradation and P0 audit", "Dense P0 leave-one-out control",
          "Absolute RMSE (s, log)")
    labels = ["Clean", "Constant gain", "Time-varying gain", "Low single ticks"]
    for shift, m, marker in zip((-.20, 0, .20), (P0, INV, FULL), ("o", "s", "^"), strict=True):
        means = [data.score((4, DENSE_TRUTH, p), m, "rmse_abs") for p in SENSORS]
        d.plot(np.arange(4) + shift, means, color=METHOD[m][1], alpha=.70, lw=1,
               marker=marker, ms=6, label=METHOD[m][0])
    audit = next(r for r in data.summary["gates"]["p0_audit_by_pattern"]
                 if (r["truth_kind"], r["pattern"]) == (DENSE_TRUTH, "sensor_low_singles"))
    d.annotate(f"{audit['mean_diagnostic_rmse_s']:.1f} s\n{audit['unresolved']}/{audit['queries']} unresolved",
               (2.80, audit["mean_diagnostic_rmse_s"]), xytext=(-11, 4),
               textcoords="offset points", ha="right", va="center", color=COLORS["gap"], fontsize=8)
    gate = data.summary["gates"]
    varying_gain = gate["full_fusion"]["sensor_gain_varying"][INV]["gain"]
    d.text(.03, .24, f"Constant gain: max P0 path change {gate['scale_invariance_max_path_delta_s']:.1e} s\n"
                     f"Varying gain: P2b full RMSE {varying_gain:.1%} below O2 Inv",
           transform=d.transAxes, color=INK, fontsize=8,
           bbox=dict(facecolor="white", edgecolor="none", alpha=.9, pad=3))
    d.set_yscale("log")
    d.set(xticks=np.arange(4), xticklabels=labels, ylim=(.28, 420))
    d.legend(loc="upper left", frameon=False)

    panel(e, "(e) Analytic non-identifiability", "Retained sample index (rows)",
          "Elapsed time (s)")
    for i, (pattern, label) in enumerate(ANALYTIC.items(), start=201):
        key = f"h{i}_{pattern}_0"
        path = data.paths(key)[P0]
        truth = data.arrays[f"{key}_truth"]
        k = np.arange(len(truth))
        if i == 201:
            e.plot(k, truth, color=INK, lw=1.5, label="Known time (both cases)")
        color = COLORS["main"] if i == 201 else COLORS["baseline"]
        e.plot(k, path, color=color, ls="--", lw=1.5, label=label)
        status = next(r["status"] for r in data.benchmark if r["case_id"] == key and
                      r["method"] == P0 and r["row_kind"] == "replicate")
        e.annotate(f"{path[-1]:.0f} / {truth[-1]:.0f} s  |  {status.split(':')[0]}",
                   (k[-1], path[-1]), xytext=(-3, 8), textcoords="offset points",
                   ha="right", color=color, fontsize=8)
    e.legend(loc="upper left", frameon=False)
    e.set_ylim(top=228)
    handles = [method_line(m, marker=symbol, markersize=4)
               for m, symbol in zip(methods, symbols, strict=True)]
    header(fig, "Q0 | Physical-window distortion and P0 failure boundaries",
           r"$s_{ab}=(\hat t_b-\hat t_a)/(t_b-t_a)$  |  (a-b) Dense Att 5-rhythm replay  |  "
           "(c) Paired DTW, COW and Multisynchro grids across all benchmark suites", handles)
    return fig


def landmark_values(data, ids):
    points = []
    for fit in ("Gas_DTW", "Opt_DTW"):
        errors = np.array([
            [data.cross[str(att)]["landmarks"][fit]["comparison"][m]["error_s"]
             for m in (fit, B0, fit + "_permuted")] for att in ids], dtype=float)
        points.extend(np.nanmean(errors, axis=0).T)
    return np.array(points)


def cross_modal(data):
    fig = plt.figure(figsize=(13.5, 8.4), layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=(1, 1.04))
    first = grid[0].subgridspec(1, 2)
    second = grid[1].subgridspec(1, 3, width_ratios=(1.03, 1.13, 1))
    a, b = [fig.add_subplot(first[i]) for i in range(2)]
    c, d, e = [fig.add_subplot(second[i]) for i in range(3)]
    for ax, ids, title in ((a, (5,), "(a) Att 5 held-out landmarks"),
                           (b, DENSE, "(b) Nine dense heats, held-out mean")):
        panel(ax, title, "Scored landmark", "Absolute timing error (s)")
        values = landmark_values(data, ids)
        x = np.arange(4)
        for j, (label, color) in enumerate((
                ("Cross-modal fitted path", COLORS["main"]),
                ("B0 row-linear", COLORS["baseline"]), ("Within-stage permutation", COLORS["raw"]))):
            ax.bar(x + (j - 1) * .23, values[:, j], width=.22, color=color, label=label)
        ax.set(xticks=x, xticklabels=["Na maximum", "K minimum", "CO2 maximum", "CO minimum"],
               xlim=(-.54, 3.54), ylim=(0, 208))
        ax.axvline(1.5, color=COLORS["raw"], lw=.7, ls=":")
        ax.text(.25, .965, "Gas fitted -> optics held out", transform=ax.transAxes,
                ha="center", va="top", fontsize=8, color=INK)
        ax.text(.75, .965, "Optics fitted -> gas held out", transform=ax.transAxes,
                ha="center", va="top", fontsize=8, color=INK)

    sensitivity = {(r["pool"], r["phase"], r["duration"]): r
                   for r in data.summary["template_sensitivity"] if r["heat"] == 5}
    methods = (B0, COW, BLIND)
    markers = ("o", "s", "D")
    panel(c, "(c) All-9 axis x duration factorial", "Duration source", "RMSE to Att 5 P0 (s)")
    phase_styles = (("t_phys", "-", "Physical training axis"), ("t_nom", "--", "Nominal training axis"))
    durations = ("t_phys", "t_nom")
    for method, marker in zip(methods, markers, strict=True):
        for phase, style, _ in phase_styles:
            values = [sensitivity["all", phase, dur]["rmse"][method] for dur in durations]
            c.plot([0, 1], values, color=METHOD[method][1], ls=style, marker=marker, lw=1.35,
                   markersize=5, mfc="white" if phase == "t_nom" else METHOD[method][1])
    c.set_xticks([0, 1], ["Physical", "Nominal"])
    c.set_xlim(-.17, 1.17)
    c.legend(handles=[Line2D([], [], color=INK, linestyle=style, label=label)
                      for _, style, label in phase_styles], loc="upper left", frameon=False)
    c.margins(y=.20)

    panel(d, "(d) Att 5 by training campaign", "Training pool", "RMSE to Att 5 P0 (s)")
    heat = data.heats[5]
    t = heat.t_phys
    phase, duration = "t_phys", "t_phys"
    rows = [sensitivity[pool, phase, duration]["rmse"] for pool in ("same", "size_matched", "all")]
    duration_6b = np.median([data.heats[i].t_phys[-1] for i in CAMPAIGNS["6B"]])
    rmse_6b = np.sqrt(np.mean((np.linspace(0, duration_6b, len(t)) - t) ** 2))
    for method, marker, shift in zip(methods, markers, (-.15, 0, .15), strict=True):
        vals = [rmse_6b if method == B0 else np.nan, *[r[method] for r in rows]]
        d.scatter(np.arange(4) + shift, vals, color=METHOD[method][1], marker=marker, s=37, zorder=3)
    d.set(xticks=np.arange(4), xticklabels=["6B (4)", "6C (5)", "Mixed (5)", "All (9)"],
          xlim=(-.55, 3.55))
    d.text(.02, .97, "6B: B0 from median duration\nElastic fits available for 6C, mixed and all-9",
           transform=d.transAxes, color=INK, va="top", fontsize=8)
    d.margins(y=.23)

    panel(e, "(e) Att 5 oxygen-ratio check", "Clock", r"$O_{ratio}$ (1)")
    methods_ratio = (NOM, P0, B0, COW, BLIND)
    comparison = data.cross["5"]["comparison"]
    dense_ratios = []
    for att in DENSE:
        h = data.heats[att]
        gas = h.raw.blind.co2 + .5 * h.raw.blind.co
        dense_ratios.append(np.trapezoid(gas, h.t_phys) / np.ptp(h.raw.cum_o2))
    lo, hi = min(dense_ratios), max(dense_ratios)
    e.axhspan(lo, hi, color=COLORS["o2"], alpha=.12)
    e.text(.02, .96, f"Nine-heat P0 range {lo:.3f}-{hi:.3f}",
           transform=e.transAxes, va="top", fontsize=8, color=INK)
    for i, method in enumerate(methods_ratio):
        ratio = comparison[method]["o_ratio"]
        e.scatter(i, ratio, s=40, color=METHOD[method][1], zorder=3)
        e.annotate(f"{ratio:.3f}", (i, ratio), xytext=(0, -9), textcoords="offset points",
                   ha="center", va="top", fontsize=8)
    e.set(xticks=np.arange(5), xticklabels=[METHOD[m][0].replace(" ", "\n", 1) for m in methods_ratio],
          xlim=(-.55, 4.55), ylim=(2.6, 7.65))
    handles = [*a.get_legend_handles_labels()[0],
               *[method_line(m, marker=marker, markersize=4, linestyle="None")
                 for m, marker in zip(methods, markers, strict=True)]]
    header(fig, "Q0 | Cross-modal landmarks and downstream oxygen ratio",
           "Landmarks are scored in the held-out modality against the template  |  "
           "Duration priors come from training heats  |  The integral uses measured target oxygen",
           handles)
    return fig


def burst_diagnostics(data):
    fig = plt.figure(figsize=(15.4, 8.9), layout="constrained")
    grid = fig.add_gridspec(4, 5, height_ratios=(1, .83, .83, 1.75))
    columns = (
        (5, 47, "(a) Att 5 | Early ramp"),
        (5, 260, "(b) Att 5 | Gas transition"),
        (5, 379, "(b) Att 5 | Flat plateau"),
        (5, 471, "(b) Att 5 | Flat plateau"),
        (6, 192, "(c) Att 6 | Held row 192"),
    )
    methods = (P0, INV, DTW, FULL, B0, COW, BLIND)
    for col, (att, edge, title) in enumerate(columns):
        heat = data.heats[att]
        r = data.gaps[att, edge]
        left, right = int(r["update_left"]), int(r["update_right"])
        index = np.arange(left - 4, right + 5)
        t0, t1 = heat.t_phys[[left, right]]
        signals = (heat.raw.cum_o2, heat.raw.blind.co2, heat.raw.blind.co)
        axes = [fig.add_subplot(grid[i, col]) for i in range(4)]
        axes[0].set_title(
            f"{title}\nPLC {r['plc_update_id']}  |  Rows {left}->{right}\n"
            f"dV {float(r['delta_volume_m3']):.2f} m3  |  P0 {t0:.1f}-{t1:.1f} s",
            loc="left", fontsize=9, linespacing=1.45, pad=8,
        )
        for i, (ax, y, ylabel, color) in enumerate(zip(
                axes[:3], signals, ("Cumulative O2 (m3)", "CO2 (m3/s)", "CO (m3/s)"),
                (COLORS["o2"], COLORS["co2"], COLORS["co"]), strict=True)):
            ax.set(ylabel=ylabel if col == 0 else None)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, linewidth=.55, alpha=.85)
            ax.axvspan(left, right, color=COLORS["gap"], alpha=.085, lw=0)
            if right - left > 1:
                ax.axvline(right - 1, color=COLORS["raw"], lw=.9, ls=":")
            ax.plot(index, y[index], "-o", color=color, lw=1.35, ms=3.2)
            ax.scatter([left, right], y[[left, right]], color=color, s=19, zorder=3)
            ax.set(xlim=(index[0] - .25, index[-1] + .25),
                   xticks=sorted({int(index[0]), left, right - 1, right, int(index[-1])}))
            ax.tick_params(axis="x", labelbottom=i == 2, labelsize=8)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            if col in (1, 2, 3) and i > 0:
                ax.set_ylim((10.5, 16.4) if i == 1 else (30, 44.5))
            if i == 2:
                ax.set_xlabel("Raw row index (rows)")
        a = axes[3]
        p0, lo, hi = [float(r[k]) for k in ("p0_update_s", "p0_update_lo_s", "p0_update_hi_s")]
        if right == left + 1:
            edges = f"Row edge {left}->{right}  |  ID {edge}"
        elif att == 6:
            edges = f"Row edge {edge}->{right}  |  ID {edge}"
        else:
            edges = f"Row-edge IDs {left}, {right-1}"
        precision = 3 if att == 6 else 2
        panel(a, x="Estimated span (s)")
        a.set_title(f"{edges}\nP0 update {p0:.{precision}f} s [{lo:g}, {hi:g}]",
                    loc="left", fontsize=8.5, pad=6)
        a.grid(axis="x", color=GRID, linewidth=.55)
        a.plot([lo, hi], [0, 0], color=COLORS["main"], lw=1.1, marker="|", ms=7)
        for i, m in enumerate(methods):
            path = heat.paths[m]
            update = path[right] - path[left]
            row_span = path[right] - path[right - 1]
            exported = "p0_update_s" if m == P0 else f"{m}_update_s"
            if exported in r and not np.isclose(float(r[exported]), update, rtol=0, atol=1e-7):
                raise ValueError(f"Inventory and path archive disagree for Att {att}, row {edge}, {m}")
            color = METHOD[m][1]
            label_offset = (5, 8) if m == P0 else (5, 0)
            if att == 6:
                a.plot([row_span, update], [i + .20, i], color=color, lw=1, alpha=.55)
                a.scatter(row_span, i + .20, s=23, edgecolor=color, facecolor="white", zorder=3)
                if i < 4:
                    a.annotate(f"{update:.3f} / {row_span:.3f}", (max(update, row_span), i),
                               xytext=label_offset, textcoords="offset points", va="center", fontsize=7.5)
            else:
                a.annotate(f"{update:.2f}", (update, i), xytext=label_offset,
                           textcoords="offset points", va="center", fontsize=7.5)
            a.scatter(update, i, s=24, color=color, marker="D", zorder=4)
        a.set(yticks=np.arange(len(methods)), yticklabels=[METHOD[m][0] for m in methods] if col == 0 else [],
              xlim=(-.25, 13.25), ylim=(len(methods) - .45, -.62), xticks=[0, 3, 6, 9, 12])
        if r["blind_resolution"] == "unresolved_plateau":
            a.text(.98, .055, "Blind location unresolved", transform=a.transAxes, ha="right",
                   va="bottom", fontsize=7.5, color=COLORS["gap"])

    handles = (Patch(facecolor=COLORS["gap"], alpha=.16, label="PLC update interval"),
               Line2D([], [], color=COLORS["raw"], ls=":", label="Held intermediate row"),
               Line2D([], [], color=INK, marker="D", markersize=4, lw=0, label="Full update span"),
               Line2D([], [], color=INK, marker="o", markerfacecolor="white", markersize=5,
                      lw=0, label="Att 6 right row edge"))
    header(fig, "Q0 | Field bursts on raw rows and PLC updates",
           "Att 5 transition and plateau panels share gas scales  |  Att 6 labels give update / right-edge spans"
           "  |  P0 splits the held interval by interpolation", handles)
    return fig


def save(fig, name):
    path = FIGURES / name
    size = tuple(round(x * 300) for x in fig.get_size_inches())
    with NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as stream:
        temp = Path(stream.name)
    try:
        fig.savefig(temp, dpi=300)
        with Image.open(temp) as img:
            metadata = img.info.get("dpi", ())
            if (img.format != "PNG" or img.size != size or len(metadata) != 2
                    or not np.allclose(metadata, (300, 300), rtol=0, atol=.001)
                    or temp.stat().st_size < 30_000):
                raise ValueError(f"Invalid rendered PNG {name}: {img.size}, DPI {metadata}")
            img.verify()
        with Image.open(temp) as img:
            img.load()
        temp.replace(path)
        return size, metadata
    finally:
        temp.unlink(missing_ok=True)
        plt.close(fig)


def main():
    start = perf_counter()
    manifest = read_json(CACHE / "q0_run_artifacts_manifest.json")
    archive = CACHE / "q0_run_artifacts.npz"
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["npz_sha256"]:
            raise ValueError("Wave 1 NPZ archive does not match its manifest")
    FIGURES.mkdir(parents=True, exist_ok=True)
    renderers = (all_heats, att5_warping, benchmark, slope_and_failure, cross_modal, burst_diagnostics)
    with np.load(archive, allow_pickle=False) as arrays, warnings.catch_warnings():
        warnings.filterwarnings("error", message=r"Glyph .* missing from font")
        warnings.filterwarnings("error", message=r"constrained_layout not applied.*")
        data = Artifacts(arrays, manifest)
        for render, name in zip(renderers, NAMES, strict=True):
            size, dpi = save(render(data), name)
            print(f"{FIGURES.joinpath(name).relative_to(PACKAGE.parents[2]).as_posix()}  "
                  f"{size[0]} x {size[1]} px  {dpi[0]:.4f} x {dpi[1]:.4f} DPI", flush=True)
    print(f"Rendered and verified {len(NAMES)} PNGs in {perf_counter() - start:.2f} s.")


if __name__ == "__main__":
    main()
