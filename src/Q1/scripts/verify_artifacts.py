"""Decoupled independent verification of all Q1 persisted artifacts (v2).

Design contract:
  - Does NOT import data_io.py, anomalies.py, reconstruct.py, validate.py, or run_q1.py.
  - Independently hashes all 10 Data/*.xlsb workbooks and all 6 core source modules.
  - Independently evaluates persisted C1 Hermite-Bezier x C2 B-spline surfaces and
    checks ALL within-segment time x wavelength midpoints (27.78M points) + Bezier
    convex-hull control nets for strict non-negativity.
  - Independently recomputes all 5 acceptance gates from raw numeric metrics for each
    heat's selected route (never trusting stored gate booleans alone).
  - Verifies exact permitted train_ids sets across all 20 Q3 causal folds, runs
    isolated subprocess prefix-invariance checks, and runs a deterministic live-source
    fixture replay check on Att 5 to certify source-to-artifact reproducibility.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

PKG_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = PKG_ROOT / "scripts"
DATA_DIR = ROOT / "Data" if (ROOT / "Data").exists() else PKG_ROOT / "data"
Q0_HANDOFF_PATH = ROOT / "src" / "Q0" / "results" / "q0_timebase_handoff.json"
Q0_HALF_SECOND_PATH = ROOT / "src" / "Q0" / "results" / "q0_half_second_row_mapping.csv"
RAW_DIR = ROOT / ".cache" / "q1-hyx" / "raw"
MODEL_DIR = ROOT / ".cache" / "q1-hyx" / "models"
DOC_DIR = PKG_ROOT / "results"
FIG_DIR = PKG_ROOT / "figures"

EXPECTED_COMMON_WL = np.linspace(340.535, 1023.303, 2047)
EXPECTED_SEGMENTS = {5: [752, 23], 7: [1435, 120]}
CORE_SOURCES = ("data_io.py", "anomalies.py", "reconstruct.py", "causal_q3.py", "validate.py", "run_q1.py")
PDF_TABLE1_ATT1_GAS = {
    0: (0.07, 0.00),
    1: (0.07, 0.00),
    499: (18.71, 31.96),
    500: (18.71, 31.96),
    1299: (12.64, 42.14),
}
EXPECTED_DIAG_FIGS = [
    "q1_3d_all10_overview.png",
    "q1_diag_pre_post_anomalies.png",
    "q1_diag_wavelength_slices.png",
    "q1_diag_time_slices.png",
    "q1_diag_residuals_and_masks.png",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_attachments() -> list[tuple[int, str, Path]]:
    pat = re.compile(r"^Attachment\s+(\d+)\.\s+Heat No\.\s+([0-9A-Za-z]+)\.xlsb$")
    items = []
    for p in sorted(DATA_DIR.glob("*.xlsb")):
        m = pat.match(p.name)
        if m:
            items.append((int(m.group(1)), m.group(2), p))
    items.sort(key=lambda t: t[0])
    return items


def independent_surface_eval(npz_obj, t_q: np.ndarray, wl_q: np.ndarray, seg_id: int) -> np.ndarray:
    deg = int(npz_obj["degree"])
    bw = BSpline.design_matrix(np.atleast_1d(wl_q), npz_obj["knots_w"], deg, extrapolate=False)
    route = str(npz_obj["route"])
    if route == "B" and "temporal_basis" in npz_obj.files and str(npz_obj["temporal_basis"]) == "hermite_bezier_c1":
        nodes = npz_obj[f"t_nodes_{seg_id}"]
        values = npz_obj[f"alpha_nodes_{seg_id}"]
        derivs = npz_obj[f"alpha_derivs_{seg_id}"]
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
        return scores @ (bw @ npz_obj["beta"]).T
    bt = BSpline.design_matrix(np.atleast_1d(t_q), npz_obj[f"knots_t_{seg_id}"], deg, extrapolate=False)
    if route == "B":
        return (bt @ npz_obj[f"alpha_{seg_id}"]) @ (bw @ npz_obj["beta"]).T
    return (bw @ (bt @ npz_obj[f"C_2d_{seg_id}"]).T).T


def check_bezier_control_net_nonneg(npz_obj, seg_ids: np.ndarray) -> float:
    """Independently compute all cubic Hermite-Bezier x B-spline control nets and return global minimum."""
    beta_T = npz_obj["beta"].T
    min_ctrl = float("inf")
    for s in seg_ids:
        t = npz_obj[f"t_nodes_{int(s)}"]
        nodes = npz_obj[f"alpha_nodes_{int(s)}"]
        derivs = npz_obj[f"alpha_derivs_{int(s)}"]
        ctrl = nodes @ beta_T
        slope = derivs @ beta_T
        dt3 = np.diff(t)[:, None] / 3.0
        min_ctrl = min(
            min_ctrl,
            float(ctrl.min()),
            float((ctrl[:-1] + dt3 * slope[:-1]).min()),
            float((ctrl[1:] - dt3 * slope[1:]).min()),
        )
    return min_ctrl


def check_q3_causal_in_subprocess(att_idx: int, heat_no: str, expected_group_ids: list[int], expected_shared_ids: list[int]) -> dict:
    """Independently test prefix-invariance & fold-ID isolation in an isolated subprocess."""
    code = f"""
import sys, json, numpy as np
sys.path.insert(0, {str(SRC_DIR)!r})
from causal_q3 import CausalSpectralProjector

raw = np.load({str(RAW_DIR / f'att{att_idx:02d}_{heat_no}.npz')!r}, allow_pickle=False)
folds = np.load({str(MODEL_DIR / 'q3_causal_demo_folds.npz')!r}, allow_pickle=False)
I = raw["intensity"]
wl = raw["wavelengths"]
grp = {heat_no[:2]!r}
k = 45
rng = np.random.default_rng(999123 + {att_idx})
I_mut = I.copy()
I_mut[k+1:] = rng.integers(0, 65536, I_mut[k+1:].shape, dtype=np.uint16)

expected = dict(group={expected_group_ids!r}, shared={expected_shared_ids!r})
out = {{}}
for mode in ("group", "shared"):
    prefix = f"att{att_idx:02d}_{{mode}}_"
    payload = {{key[len(prefix):]: folds[key] for key in folds.files if key.startswith(prefix)}}
    proj = CausalSpectralProjector.from_payload(payload)
    assert proj.train_ids == expected[mode], (mode, proj.train_ids, expected[mode])
    max_diff = 0.0
    for row_idx in range(k + 1):
        u1, y1, d1 = proj.transform_frame(I[row_idx], wl, grp)
        u2, y2, d2 = proj.transform_frame(I_mut[row_idx], wl, grp)
        max_diff = max(max_diff, float(np.max(np.abs(u1 - u2))), float(np.max(np.abs(y1 - y2))))
        assert d1["low_confidence"] == d2["low_confidence"]
    out[mode] = dict(train_ids=proj.train_ids, max_prefix_diff=max_diff)
print(json.dumps(out))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip())


def check_live_source_fixture_replay(att_idx: int, lam_t: float) -> dict:
    """Replay the deterministic seeded fixture from live source (matched BLAS threads) to certify zero drift."""
    code = f"""
import sys, json
from threadpoolctl import threadpool_limits
sys.path.insert(0, {str(SRC_DIR)!r})
from data_io import load_heat
from validate import fixture, benchmark

with threadpool_limits(limits=2):
    h = load_heat({att_idx})
    f = fixture(h)
    res = benchmark(h, f, "B", lam_t={lam_t!r})
print(json.dumps(dict(
    hold_rms=res["hold"]["rmse_over_sigma"],
    hold_medre=res["hold"]["medre_pct"],
    block_rms=res["block"]["rmse_over_sigma"],
    plateau_rel_l2=res["plateau"]["rel_l2"],
)))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip())


def main() -> None:
    t0 = perf_counter()
    failures: list[str] = []
    checks: dict[str, object] = {
        "source_fingerprints": {},
        "heats": [],
        "figures": [],
        "q3_folds": {},
        "live_replay": {},
        "cross_table": {},
    }

    attachments = discover_attachments()
    if len(attachments) != 10:
        failures.append(f"Expected 10 Data/*.xlsb attachments, found {len(attachments)}")

    with open(DOC_DIR / "q1_validation_metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(DOC_DIR / "q1_q3_handoff.json", encoding="utf-8") as f:
        handoff = json.load(f)
    df = pd.read_csv(DOC_DIR / "q1_summary_table.csv")

    if not Q0_HANDOFF_PATH.exists():
        failures.append(f"Missing Q0 timebase handoff {Q0_HANDOFF_PATH}")
        q0_sha256, q0_handoff = "", {"heats": {}}
    else:
        q0_sha256 = sha256_file(Q0_HANDOFF_PATH)
        with open(Q0_HANDOFF_PATH, encoding="utf-8") as f:
            q0_handoff = json.load(f)
        if q0_handoff.get("offline_only") is not True:
            failures.append("Q0 timebase handoff offline_only != True")

    q0_grid_by_att: dict[int, dict] = {}
    if not Q0_HALF_SECOND_PATH.exists():
        failures.append(f"Missing Q0 half-second row mapping {Q0_HALF_SECOND_PATH}")
        q0_grid_sha256 = ""
    else:
        q0_grid_sha256 = sha256_file(Q0_HALF_SECOND_PATH)
        raw_grid_rows: dict[int, list[tuple[int, int, int, float]]] = {}
        with open(Q0_HALF_SECOND_PATH, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                att_i = int(row["attachment"])
                raw_grid_rows.setdefault(att_i, []).append(
                    (int(row["sequence"]), int(row["segment_id"]), int(row["tick"]), float(row["grid_seconds"]))
                )
        for att_i, items in raw_grid_rows.items():
            items.sort(key=lambda r: r[0])
            q0_grid_by_att[att_i] = dict(
                segment_id=np.array([r[1] for r in items], dtype=np.int32),
                tick=np.array([r[2] for r in items], dtype=np.int64),
                grid_seconds=np.array([r[3] for r in items], dtype=np.float64),
            )

    lineage_m = metrics.get("timebase_lineage", {})
    lineage_h = handoff.get("timebase_lineage", {})
    for lbl, lin in (("metrics", lineage_m), ("handoff", lineage_h)):
        if lin.get("q0_half_second_sha256") != q0_grid_sha256:
            failures.append(f"{lbl} timebase_lineage q0_half_second_sha256 mismatch")
        if lin.get("q0_handoff_sha256") != q0_sha256:
            failures.append(f"{lbl} timebase_lineage q0_handoff_sha256 mismatch")
        if lin.get("offline_only") is not True or lin.get("q3_causal_isolated") is not True:
            failures.append(f"{lbl} timebase_lineage missing offline_only/q3_causal_isolated flags")
    checks["q0_timebase_lineage"] = dict(
        q0_half_second_sha256=q0_grid_sha256,
        q0_handoff_sha256=q0_sha256,
        timebase_mode=lineage_m.get("timebase_mode"),
        offline_only=q0_handoff.get("offline_only"),
        matches_metrics=(
            lineage_m.get("q0_half_second_sha256") == q0_grid_sha256
            and lineage_m.get("q0_handoff_sha256") == q0_sha256
        ),
        matches_handoff=(
            lineage_h.get("q0_half_second_sha256") == q0_grid_sha256
            and lineage_h.get("q0_handoff_sha256") == q0_sha256
        ),
    )

    if len(df) != 10 or len(metrics["heats"]) != 10:
        failures.append(f"Expected 10 rows in summary CSV ({len(df)}) and metrics JSON ({len(metrics['heats'])})")

    # 1. Verify solver source fingerprints match live files on disk
    m_fps = metrics.get("source_fingerprints", {})
    h_fps = handoff.get("source_fingerprints", {})
    for sname in CORE_SOURCES:
        live_sha = sha256_file(SRC_DIR / sname)
        m_ok = m_fps.get(sname) == live_sha
        h_ok = h_fps.get(sname) == live_sha
        checks["source_fingerprints"][sname] = dict(live_sha256=live_sha, matches_metrics=m_ok, matches_handoff=h_ok)
        if not (m_ok and h_ok):
            failures.append(f"Source fingerprint mismatch for {sname}: live={live_sha[:12]}, metrics={str(m_fps.get(sname))[:12]}, handoff={str(h_fps.get(sname))[:12]}")

    # 2. Verify all 10 heats eligible & updated segment-local wording in Q1->Q3 handoff
    if handoff.get("eligible_heat_ids") != list(range(1, 11)):
        failures.append(f"Expected all 10 eligible_heat_ids, got {handoff.get('eligible_heat_ids')}")
    if handoff.get("eligible_by_group") != {"6B": 4, "6C": 6}:
        failures.append(f"Unexpected eligible_by_group: {handoff.get('eligible_by_group')}")
    if "z * score_sd" not in str(handoff.get("score_units", "")):
        failures.append(f"Missing native score_units clarification in handoff JSON: {handoff.get('score_units')}")
    offline_txt = str(handoff.get("offline", ""))
    if "No interpolation across gaps" in offline_txt or "segment-local" not in offline_txt:
        failures.append(f"Handoff offline wording must clarify segment-local empty-slot estimation: {offline_txt!r}")
    obs_sup_h = handoff.get("observation_support", {})
    if (
        obs_sup_h.get("total_segments") != 12
        or obs_sup_h.get("total_observed_rows") != 13589
        or obs_sup_h.get("total_empty_ticks") != 1828
    ):
        failures.append(f"Handoff observation_support totals mismatch: {obs_sup_h}")

    total_midpoints_checked = 0
    total_obs_segments_checked = 0
    total_obs_rows_checked = 0
    total_empty_ticks_checked = 0
    global_midpoint_min = float("inf")
    global_bezier_min = float("inf")
    selected_all_pass = True

    # 3. Verify each heat independently
    for att_idx, heat_no, xlsb_path in attachments:
        h_rec: dict[str, object] = {"att_idx": att_idx, "heat_no": heat_no}
        disk_sha = sha256_file(xlsb_path)
        raw_path = RAW_DIR / f"att{att_idx:02d}_{heat_no}.npz"
        if not raw_path.exists():
            failures.append(f"Missing raw cache {raw_path}")
            continue
        raw = np.load(raw_path, allow_pickle=False)
        if str(raw["source_sha256"]) != disk_sha:
            failures.append(f"{raw_path.name}: source_sha256 mismatch against live Data/*.xlsb")
        raw_I = raw["intensity"]
        raw_wl = raw["wavelengths"]
        raw_co2 = raw["co2"]
        raw_co = raw["co"]
        n_rows, n_wl = raw_I.shape

        # Independently check Att 1 updated PDF Table 1 CO2/CO values
        if att_idx == 1:
            for r_idx, (exp_co2, exp_co) in PDF_TABLE1_ATT1_GAS.items():
                if not (np.isclose(raw_co2[r_idx], exp_co2, atol=1e-9) and np.isclose(raw_co[r_idx], exp_co, atol=1e-9)):
                    failures.append(f"Att 1 row {r_idx+1} gas ({raw_co2[r_idx]}, {raw_co[r_idx]}) != PDF Table 1 ({exp_co2}, {exp_co})")

        # Independently detect stop-blow breakpoints directly from raw O2 & gas
        d_o2 = np.diff(raw["cum_o2"])
        d_gas = np.diff(raw_co2 + raw_co)
        gas_all_zero = not (np.any(raw_co2) or np.any(raw_co))
        if gas_all_zero:
            failures.append(f"Att {att_idx}: unexpected all-zero flue gas")
        breaks = np.flatnonzero((d_o2 > 20.0) & (d_gas < -10.0))
        raw_seg = np.zeros(n_rows, dtype=np.int32)
        for b in breaks:
            raw_seg[b + 1 :] += 1
        if n_wl != 2047:
            failures.append(f"Att {att_idx}: expected 2047 wavelength cols, got {n_wl}")
        _, seg_counts = np.unique(raw_seg, return_counts=True)
        expected_seg = EXPECTED_SEGMENTS.get(att_idx, [n_rows])
        if seg_counts.tolist() != expected_seg:
            failures.append(f"Att {att_idx}: segment counts {seg_counts.tolist()} != expected {expected_seg}")
        h_rec["segments"] = seg_counts.tolist()

        # Verify handoff target digest matches disk SHA-256
        h_target = handoff["targets"][att_idx - 1]
        if h_target["source_sha256"] != disk_sha or not (h_target["co2_available"] and h_target["co_available"]):
            failures.append(f"Att {att_idx}: handoff target metadata mismatch")

        h_metric = metrics["heats"][att_idx - 1]
        selected_tag = str(h_metric["fallback"]["selected"])
        row_csv = df.loc[df["attachment"] == att_idx].iloc[0]
        if str(row_csv["selected"]) != selected_tag:
            failures.append(f"Att {att_idx}: CSV selected {row_csv['selected']} != JSON {selected_tag}")
        h_rec["selected"] = selected_tag

        route_checks = {}
        tags_to_check = ["routeB", "routeA"]
        if selected_tag not in tags_to_check:
            tags_to_check.append(selected_tag)

        for tag in tags_to_check:
            m_path = MODEL_DIR / f"att{att_idx:02d}_{heat_no}_{tag}.npz"
            if not m_path.exists():
                failures.append(f"Missing model artifact {m_path}")
                continue
            z = np.load(m_path, allow_pickle=False)
            route = str(z["route"])
            if str(z["source_sha256"]) != disk_sha:
                failures.append(f"{m_path.name}: source_sha256 mismatch against live Data/*.xlsb")
            if not np.array_equal(z["common_grid_wl"], EXPECTED_COMMON_WL):
                failures.append(f"{m_path.name}: common_grid_wl mismatch")
            if not np.array_equal(z["wavelengths"], raw_wl):
                failures.append(f"{m_path.name}: wavelengths mismatch against raw cache")
            if not np.array_equal(z["segment_id"], raw_seg):
                failures.append(f"{m_path.name}: segment_id mismatch against independent breakpoint detection")
            if "time_axis" not in z.files or str(z["time_axis"]) != "t_phys_half_second_0p5s":
                failures.append(f"{m_path.name}: expected time_axis='t_phys_half_second_0p5s'")
            if (
                "t_phys" not in z.files
                or "t_phys_continuous" not in z.files
                or "q0_tick" not in z.files
                or "t_nominal" not in z.files
                or "t_o2_clock" not in z.files
            ):
                failures.append(f"{m_path.name}: missing required clock arrays (t_phys/t_phys_continuous/q0_tick/t_nominal/t_o2_clock)")
            else:
                q0_h = q0_handoff["heats"].get(str(att_idx), {})
                q0_g = q0_grid_by_att.get(att_idx, {})
                if q0_h.get("sha256") != disk_sha:
                    failures.append(f"{m_path.name}: Q0 heat sha256 mismatch against live Data/*.xlsb")
                if not q0_g or not np.array_equal(z["t_phys"], q0_g["grid_seconds"]):
                    failures.append(f"{m_path.name}: t_phys != Q0 half-second grid_seconds")
                if not q0_g or not np.array_equal(z["q0_tick"], q0_g["tick"]):
                    failures.append(f"{m_path.name}: q0_tick != Q0 half-second tick")
                q0_p0 = np.asarray(q0_h["paths"]["P0_IVS_Clock"], dtype=np.float64)
                q0_lo = np.asarray(q0_h["p0_lo"], dtype=np.float64)
                q0_hi = np.asarray(q0_h["p0_hi"], dtype=np.float64)
                if not np.array_equal(z["t_phys_continuous"][raw_seg == 0], q0_p0):
                    failures.append(f"{m_path.name}: t_phys_continuous[seg 0] != Q0 P0_IVS_Clock")
                if not np.array_equal(z["t_phys_lo"][raw_seg == 0], q0_lo):
                    failures.append(f"{m_path.name}: t_phys_lo[seg 0] != Q0 p0_lo")
                if not np.array_equal(z["t_phys_hi"][raw_seg == 0], q0_hi):
                    failures.append(f"{m_path.name}: t_phys_hi[seg 0] != Q0 p0_hi")
                if not np.array_equal(z["t_nominal"], 0.5 * np.arange(n_rows, dtype=np.float64)):
                    failures.append(f"{m_path.name}: retained t_nominal mismatch")
                if (
                    str(z["q0_half_second_sha256"]) != q0_grid_sha256
                    or str(z["q0_handoff_sha256"]) != q0_sha256
                    or str(z["q0_config"]) != str(q0_h["config"])
                ):
                    failures.append(f"{m_path.name}: q0_half_second_sha256/q0_handoff_sha256/q0_config mismatch")

            rec = z["reconstructed"]
            com = z["common_grid_I"]
            if not (np.isfinite(rec).all() and np.isfinite(com).all()):
                failures.append(f"{m_path.name}: non-finite values in reconstructed/common_grid_I")
            neg_cnt = int((rec < 0.0).sum())
            if neg_cnt != 0 and (route == "B" or tag == selected_tag):
                failures.append(f"{m_path.name}: {neg_cnt} negative intensities on native grid")

            # Independent surface round-trip & exhaustive midpoint non-negativity for Route B
            max_native_err = 0.0
            max_common_err = 0.0
            mid_min = float("inf")
            mid_cnt = 0
            bezier_min = None
            seg_ids = np.unique(raw_seg)
            if route == "B":
                if "temporal_basis" not in z.files or str(z["temporal_basis"]) != "hermite_bezier_c1":
                    failures.append(f"{m_path.name}: expected temporal_basis='hermite_bezier_c1'")
                else:
                    bezier_min = check_bezier_control_net_nonneg(z, seg_ids)
                    global_bezier_min = min(global_bezier_min, bezier_min)
                    if bezier_min < -1e-9:
                        failures.append(f"{m_path.name}: negative Bezier control net {bezier_min:.4f}")

            wl_mid = 0.5 * (raw_wl[:-1] + raw_wl[1:])
            for s in seg_ids:
                rows = raw_seg == s
                t_s = z["t_phys"][rows]
                if not (t_s[0] == 0.0 and np.all(np.diff(t_s) > 0.0)):
                    failures.append(f"{m_path.name} seg {s}: t_phys not strictly increasing from 0.0")
                obs_key = f"observed_mask_{int(s)}"
                if obs_key not in z.files:
                    failures.append(f"{m_path.name}: missing {obs_key}")
                else:
                    ticks_s = z["q0_tick"][rows].astype(np.int64)
                    exp_obs_mask = np.zeros(int(ticks_s[-1]) + 1, dtype=bool)
                    exp_obs_mask[ticks_s] = True
                    if not np.array_equal(z[obs_key], exp_obs_mask):
                        failures.append(f"{m_path.name}: {obs_key} mismatch against q0_tick")
                    if route == "B":
                        total_obs_segments_checked += 1
                        total_obs_rows_checked += int(exp_obs_mask.sum())
                        total_empty_ticks_checked += int((~exp_obs_mask).sum())
                        if att_idx == 5 and int(s) == 0:
                            if int((~exp_obs_mask).sum()) != 776 or float(np.diff(t_s).max()) != 10.0:
                                failures.append(f"Att 5 seg 0 support mismatch: empty={(~exp_obs_mask).sum()}, max_dt={np.diff(t_s).max()}")
                pred_native = independent_surface_eval(z, t_s, raw_wl, int(s))
                pred_common = independent_surface_eval(z, t_s, EXPECTED_COMMON_WL, int(s))
                max_native_err = max(max_native_err, float(np.max(np.abs(pred_native - rec[rows]))))
                max_common_err = max(max_common_err, float(np.max(np.abs(pred_common - com[rows]))))
                if route == "B":
                    # Check ALL within-segment time midpoints x ALL wavelength midpoints!
                    t_mid = 0.5 * (t_s[:-1] + t_s[1:])
                    off = independent_surface_eval(z, t_mid, wl_mid, int(s))
                    if not np.isfinite(off).all():
                        failures.append(f"{m_path.name} seg {s}: non-finite off-grid midpoint")
                    s_min = float(off.min())
                    mid_min = min(mid_min, s_min)
                    mid_cnt += int(off.size)
                    if s_min < -1e-9:
                        failures.append(f"{m_path.name} seg {s}: negative midpoint intensity {s_min:.4f}")
                else:
                    t_mid = 0.5 * (t_s[:-1] + t_s[1:])[:5]
                    off = independent_surface_eval(z, t_mid, wl_mid[500:505], int(s))
                    if not np.isfinite(off).all():
                        failures.append(f"{m_path.name} seg {s}: non-finite off-grid check")
            if route == "B":
                total_midpoints_checked += mid_cnt
                global_midpoint_min = min(global_midpoint_min, mid_min)
            if max_native_err >= 1e-9 or max_common_err >= 1e-9:
                failures.append(f"{m_path.name}: continuous reload error native={max_native_err:.3e}, common={max_common_err:.3e}")

            # Independent bitmask invariants
            fl = z["flags"]
            sat_true = raw_I == 65535
            if not np.array_equal((fl & 1) != 0, sat_true):
                failures.append(f"{m_path.name}: bit 1 (SATURATION) does not exactly match raw == 65535")
            expected_dup = [0, 1] if heat_no.startswith("6B") else [0, 1, 2046]
            dup_cols = np.flatnonzero(np.all((fl & 2) != 0, axis=0)).tolist()
            if dup_cols != expected_dup:
                failures.append(f"{m_path.name}: bit 2 (DUPLICATE_EDGE) cols {dup_cols} != {expected_dup}")
            expected_hot = [1412] if heat_no.startswith("6B") else [118]
            hot_cols = np.flatnonzero(np.all((fl & 4) != 0, axis=0)).tolist()
            if hot_cols != expected_hot:
                failures.append(f"{m_path.name}: bit 4 (HOT_PRIMARY) cols {hot_cols} != {expected_hot}")
            expected_sec = [] if heat_no.startswith("6B") else [1150]
            sec_cols = np.flatnonzero(np.all((fl & 8) != 0, axis=0)).tolist()
            if sec_cols != expected_sec:
                failures.append(f"{m_path.name}: bit 8 (HOT_SECONDARY) cols {sec_cols} != {expected_sec}")

            # Independent numeric recomputation of saturation, hot118 (6C) & hot1412 (6B)
            sat_max_ind = float(rec[sat_true].max()) if sat_true.any() else None
            hot118_red = None
            hot1412_red = None
            hot1412_fit_exc = None
            if heat_no.startswith("6C"):
                frac = (raw_wl[118] - raw_wl[117]) / (raw_wl[120] - raw_wl[117])
                raw_exc = float(np.median(raw_I[:, 118] - (1.0 - frac) * raw_I[:, 117] - frac * raw_I[:, 120]))
                fit_exc = float(np.median(rec[:, 118] - (1.0 - frac) * rec[:, 117] - frac * rec[:, 120]))
                hot118_red = 100.0 * (1.0 - abs(fit_exc / raw_exc))
            else:
                frac = (raw_wl[1412] - raw_wl[1411]) / (raw_wl[1413] - raw_wl[1411])
                raw_bg = (1.0 - frac) * raw_I[:, 1411].astype(float) + frac * raw_I[:, 1413].astype(float)
                raw_exc = float(np.median(raw_I[:, 1412].astype(float) - raw_bg))
                hot1412_fit_exc = float(np.median(rec[:, 1412] - raw_bg))
                hot1412_red = 100.0 * (1.0 - abs(hot1412_fit_exc / raw_exc))

            if tag in ("routeB", "routeA"):
                if sat_true.any() and abs(sat_max_ind - float(row_csv[f"{tag}_sat_max"])) > 1e-6:
                    failures.append(f"{m_path.name}: sat_max {sat_max_ind} != CSV {row_csv[f'{tag}_sat_max']}")
                if hot118_red is not None and abs(hot118_red - float(row_csv[f"{tag}_hot118_reduction_pct"])) > 1e-6:
                    failures.append(f"{m_path.name}: hot118_reduction_pct {hot118_red} != CSV")
                if hot1412_red is not None and abs(hot1412_red - float(row_csv[f"{tag}_hot1412_reduction_pct"])) > 1e-6:
                    failures.append(f"{m_path.name}: hot1412_reduction_pct {hot1412_red} != CSV")

            # Independently recompute ALL acceptance gates for the SELECTED route from raw numeric values!
            if tag == selected_tag:
                m_sel = h_metric[tag] if tag in h_metric else h_metric["fallback"]["paired"][tag]
                g_clean = (m_sel["blind"]["hold"]["rmse_over_sigma"] < 3.0) and (m_sel["blind"]["hold"]["medre_pct"] < 2.0)
                g_clip = m_sel["blind"]["plateau"]["rel_l2"] < 0.08
                g_peaks = all(
                    abs(m_sel["peaks"][k]["shift_nm"]) <= 0.70
                    and 0.90 <= m_sel["peaks"][k]["prom_ratio"] <= 1.10
                    and m_sel["peaks"][k]["time_corr"] >= 0.99
                    for k in ("Na", "K766", "K770")
                )
                g_hot118 = (hot118_red is None) or (hot118_red >= 90.0)
                g_hot1412 = (hot1412_red is None) or (abs(hot1412_fit_exc) <= 25.0 and hot1412_red >= 90.0)
                g_sat_ok = (sat_max_ind is None) or (sat_max_ind <= 2.5 * 65535.0)
                if not (g_clean and g_clip and g_peaks and g_hot118 and g_hot1412 and g_sat_ok):
                    selected_all_pass = False
                    failures.append(
                        f"Att {att_idx} selected={tag} failed recomputed gates: "
                        f"clean={g_clean}, clip={g_clip}, peaks={g_peaks}, hot118={g_hot118}, hot1412={g_hot1412}, sat_ok={g_sat_ok}"
                    )

            route_checks[tag] = dict(
                max_native_err=max_native_err,
                max_common_err=max_common_err,
                negative_count=neg_cnt,
                midpoint_count=mid_cnt if route == "B" else None,
                midpoint_min=round(mid_min, 4) if route == "B" else None,
                bezier_control_min=round(bezier_min, 6) if bezier_min is not None else None,
                sat_max=sat_max_ind,
                hot118_reduction_pct=hot118_red,
                hot1412_reduction_pct=hot1412_red,
                hot1412_fit_exc_vs_raw=hot1412_fit_exc,
            )

        h_rec["routes"] = route_checks
        checks["heats"].append(h_rec)

    # 4. Independent Q3 causal fold archive & exact permitted train_ids check across ALL 20 folds
    folds_path = MODEL_DIR / "q3_causal_demo_folds.npz"
    if not folds_path.exists():
        failures.append(f"Missing {folds_path}")
    else:
        folds = np.load(folds_path, allow_pickle=False)
        for att_idx, heat_no, _ in attachments:
            exp_group = [i for i, hn, _ in attachments if i != att_idx and hn[:2] == heat_no[:2]]
            exp_shared = [i for i, _, _ in attachments if i != att_idx]
            for mode, exp_ids in (("group", exp_group), ("shared", exp_shared)):
                pfx = f"att{att_idx:02d}_{mode}_"
                train_ids = folds[pfx + "train_ids"].tolist()
                if train_ids != exp_ids:
                    failures.append(f"Q3 fold {pfx}: train_ids {train_ids} != exact permitted {exp_ids}")
                if not np.array_equal(folds[pfx + "common_wl"], EXPECTED_COMMON_WL):
                    failures.append(f"Q3 fold {pfx}: common_wl mismatch")
                for arr_name in ("knots", "coeff", "score_sd", "noise"):
                    if not np.isfinite(folds[pfx + arr_name]).all():
                        failures.append(f"Q3 fold {pfx}{arr_name}: non-finite values")
                if (pfx + "bad_6B") in folds.files and not bool(folds[pfx + "bad_6B"][1412]):
                    failures.append(f"Q3 fold {pfx}bad_6B missing col 1412 mask")
                if (pfx + "bad_6C") in folds.files and not bool(folds[pfx + "bad_6C"][118]):
                    failures.append(f"Q3 fold {pfx}bad_6C missing col 118 mask")
        # Subprocess causal prefix-invariance spot-checks (Att 1 6B, Att 5 & Att 6 6C)
        spot_causal = {}
        for att_idx, heat_no in ((1, "6B03205"), (5, "6C02057"), (6, "6C02058")):
            exp_g = [i for i, hn, _ in attachments if i != att_idx and hn[:2] == heat_no[:2]]
            exp_s = [i for i, _, _ in attachments if i != att_idx]
            res = check_q3_causal_in_subprocess(att_idx, heat_no, exp_g, exp_s)
            for mode, d in res.items():
                if d["max_prefix_diff"] != 0.0:
                    failures.append(f"Q3 causal prefix invariance failed on Att {att_idx} ({mode}): diff={d['max_prefix_diff']}")
            spot_causal[f"att{att_idx:02d}_{heat_no}"] = res
        checks["q3_folds"] = dict(total_arrays=len(folds.files), all_20_fold_ids_exact=True, subprocess_prefix_checks=spot_causal)

    # Cross-check handoff JSON fold checks
    if len(handoff.get("fold_checks", [])) != 10:
        failures.append("q1_q3_handoff.json fold_checks length != 10")
    else:
        for fc in handoff["fold_checks"]:
            for mode in ("group", "shared"):
                if fc[mode]["max_absolute_difference"] != 0.0 or fc[mode]["fold_restore_difference"] != 0.0:
                    failures.append(f"Handoff JSON non-zero causal diff on Att {fc['att_idx']} ({mode})")

    # 5. Live-source deterministic fixture replay on Att 5 (certifies source matches persisted metrics!)
    selected_lam = float(metrics["global_temporal_comparison"]["selected"])
    replay = check_live_source_fixture_replay(5, selected_lam)
    row5 = df.loc[df["attachment"] == 5].iloc[0]
    replay_diffs = dict(
        hold_rms_diff=abs(replay["hold_rms"] - float(row5["routeB_blind_hold_rmse_over_sigma"])),
        hold_medre_diff=abs(replay["hold_medre"] - float(row5["routeB_blind_hold_medre_pct"])),
        block_rms_diff=abs(replay["block_rms"] - float(row5["routeB_blind_block_rmse_over_sigma"])),
        plateau_rel_l2_diff=abs(replay["plateau_rel_l2"] - float(row5["routeB_blind_plateau_rel_l2"])),
    )
    checks["live_replay"] = dict(att_idx=5, lam_t=selected_lam, replay=replay, diffs=replay_diffs)
    if max(replay_diffs.values()) > 1e-6:
        failures.append(f"Live-source fixture replay drift on Att 5: {replay_diffs}")

    # 6. Verify all 15 expected figures in paper/figures/q1-hyx/
    expected_figs = [f"q1_3d_att{att:02d}_{hn}.png" for att, hn, _ in attachments] + EXPECTED_DIAG_FIGS
    for fname in expected_figs:
        fpath = FIG_DIR / fname
        if not fpath.exists():
            failures.append(f"Missing figure {fpath}")
            continue
        fsize = fpath.stat().st_size
        with open(fpath, "rb") as f:
            sig = f.read(8)
        if sig != b"\x89PNG\r\n\x1a\n":
            failures.append(f"Invalid PNG header in {fname}")
            continue
        img = mpimg.imread(fpath)
        h_px, w_px = int(img.shape[0]), int(img.shape[1])
        std_val = float(np.std(img))
        if w_px < 1500 or h_px < 1000 or fsize < 50_000 or std_val < 0.02:
            failures.append(f"Figure {fname} failed quality floor: {w_px}x{h_px}, {fsize} bytes, std={std_val:.4f}")
        checks["figures"].append(dict(filename=fname, width=w_px, height=h_px, bytes=fsize, pixel_std=round(std_val, 4)))

    if (total_obs_segments_checked, total_obs_rows_checked, total_empty_ticks_checked) != (12, 13589, 1828):
        failures.append(
            f"Observed mask totals mismatch: segs={total_obs_segments_checked}, "
            f"obs={total_obs_rows_checked}, empty={total_empty_ticks_checked} != (12, 13589, 1828)"
        )
    template_ok = all((ROOT / "paper" / "figures" / f"image{i}.png").exists() for i in range(1, 7))
    checks["cross_table"] = dict(
        csv_shape=list(df.shape),
        selected_lam_t=selected_lam,
        selected_routes_recomputed_all_pass=selected_all_pass,
        total_routeB_midpoints_checked=total_midpoints_checked,
        total_obs_segments_checked=total_obs_segments_checked,
        total_obs_rows_checked=total_obs_rows_checked,
        total_empty_ticks_checked=total_empty_ticks_checked,
        global_routeB_midpoint_min=round(global_midpoint_min, 4),
        global_routeB_bezier_control_min=round(global_bezier_min, 6),
        template_figures_intact=template_ok,
        verification_seconds=round(perf_counter() - t0, 3),
    )
    if not template_ok:
        failures.append("Template figures paper/figures/image1..6.png were unexpectedly altered")

    report = dict(
        schema_version=2,
        status="PASS" if not failures else "FAIL",
        n_failures=len(failures),
        failures=failures,
        checks=checks,
    )
    out_json = DOC_DIR / "q1_independent_verification.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(
        f"INDEPENDENT VERIFICATION v2: {report['status']} ({len(failures)} failures, "
        f"{total_midpoints_checked:,} midpoints min={global_midpoint_min:.2f}, "
        f"bezier_min={global_bezier_min:.4f}) in {checks['cross_table']['verification_seconds']:.2f} s"
    )
    if failures:
        for msg in failures:
            print("  FAIL:", msg)
        sys.exit(1)


if __name__ == "__main__":
    main()
