# Q3 Method Card

> **Decision Attribution**: All selections below follow **`AI 在用户预授权范围内按 AGY 与 Codex (gpt-6.2-astra) 联合讨论结果决定`** (`DEC-Q3-01`–`DEC-Q3-06` in `methods/Q3/q3_decisions.jsonl`).

## Goal and success criteria
- **Q3.1 Complementarity**: Quantify real-time flame spectrum vs delayed flue-gas (`CO₂`, `CO`, $\text{m}^3/\text{s}$) temporal complementarity on a common detector-time axis (levels, O₂-detrended & local-increment correlations, Mutual Information, turning-point lead times, and paired out-of-heat incremental prediction gains).
- **Q3.2 Real-Time Prediction & Ablation**: Predict real-time furnace gas output $y_{\text{CO}_2}(d(s)),\, y_{\text{CO}}(d(s))$ under strict causality across Mode A (pure flame spectrum), Mode B (spectrum + causal cumulative O₂/flow), and Mode C (dual-modal delayed-residual bias observer + intermittent probe downsampling simulation).
- **Q3.3 Generalization & Combination (Important Note)**: Evaluate all 10 heats under strict 10-fold LOHO-CV on exact fold-frozen integral plug-flow arrival $d(s)=\tau_0+F^{-1}(F(s)+V_{\text{eff}})$ with Q2 `<= 2.5 s` observation support; compare 10×10 Single-Heat Transfer vs Global Pooled vs Administrative Grouped (`6B`/`6C`) + Cross-Group (`6B↔6C`) vs Hierarchical Online Similarity-Weighted Expert Ensemble.
- **Success Gate**: Zero future/channel/fold leakage (`max_abs_diff == 0.0` under physically disconnected mutation replay), single-frame latency `< 10 ms`, transparent `seg 0 / seg 1` and coverage reporting, and reproducible 300-DPI English figures + Chinese `paper-out` handoff report.

## Human constraints (from prompt & pre-authorization)
- **Output form**: Modular Python pipeline in `src/Q3/hyxQ3/scripts/`, CSV/JSON tables in `results/`, 300-DPI English figures in `figures/`, decoupled verifier `verify_q3.py`, and Chinese handoff report `q3_handoff_report.md`.
- **Priority**: Strict out-of-heat generalization (10-fold LOHO), zero leakage, physical honesty on domain shifts (`6B/6C`, Att 6 optical mismatch, Att 5 50.8% sparsity, Att 1 dimness), and clear quantification of intermittent probe read-frequency reduction.
- **Unacceptable failure**: Any future/Q0/stop-boundary leakage into online inference; intra-heat random splitting; unverified claims hiding low coverage (`Att 5 seg 0 = 618/752`, `seg 1` tails); modifying read-only upstream directories (`Data/`, `src/Q0/`, `src/Q1/`, `src/Q2/`, `src/backup/`).
- **Experiment budget**: Full 10-fold pipeline runtime `<= 300 s` on CPU; online inference `< 10 ms/frame`; peak memory `<= 2048 MB`; existing Python 3.13 environment without installing packages.

## Shortlist

| ID | Role | Mode | Mathematical idea | Why eligible | Main risk | Implementation cost |
|---|---|---|---|---|---|---|
| `Q3-A-Base-Ridge` | `usable_baseline` | Mode A | Equal-heat weighted pooled multi-output Ridge regression on dark-subtracted invariant + bounded `logE` causal spectral features (inner-8-heat LOHO $\alpha$). | Fast (`1.7 s`), smooth, closed-form, completes real task on all 10 heats. | Linear structure underfits non-monotonic `CO₂` hump (`R² ≈ 0.013`). | Low |
| `Q3-A-Main-HGB` | `main_candidate` | Mode A | Equal-heat weighted pooled strongly regularized `HistGradientBoostingRegressor` (shallow depth 3–4, high `min_samples_leaf`, L2 reg) on dark-subtracted causal spectral features. | Best pure-spectrum LOHO accuracy (`CO₂ RMSE 2.766 / R² +0.432`, `CO 7.791 / +0.740`), immune to Att 6 administrative grouping collapse (`7.20 vs 31.04`). | Axis-aligned tree leaf clamping on out-of-envelope dim heat Att 1 (`worst2 CO = 16.64`). | Low–Med |
| `Q3-A-Fallback-RidgeHGBBlend` | `conditional_fallback` | Mode A | Convex smooth/tree blend $w\hat{y}_{\text{HGB}}+(1-w)\hat{y}_{\text{Ridge}}$ with $w$ chosen strictly on inner 8-heat LOHO under predeclared macro + worst-2-heat tail loss. | Probe cut `worst2 CO RMSE` from `16.637 → 15.863` while improving macro `CO₂/CO` (`2.747 / 7.533`, `R² +0.449 / +0.769`) at negligible compute (`+1.7 s`). | Slight extra tuning variance if $w$ overfits inner 8 heats. | Low |
| `Q3-B-Diag-O2Only` | `diagnostic_reference` | Mode B | Causal 12-RBF Ridge on drop-invariant cumulative `cum_o2` ($\text{m}^3$) and backward flow rate $q_{\text{back}}$. | Isolates pure metallurgical progress baseline (`CO₂ 2.015 / +0.700`, `CO 5.751 / +0.883`). | Does not use flame spectrum (cannot satisfy Mode B baseline role). | Low |
| `Q3-B-Base-AdditiveRidge` | `usable_baseline` | Mode B | Single-stage pooled additive Ridge on concatenated causal O₂ basis + spectral features. | Tests directly whether staging adds value over naive joint linear fusion. | Spectral variance & collinearity drown O₂ basis (`CO₂ RMSE 2.726`). | Low |
| `Q3-B-Main-TwoStageOOF` | `main_candidate` | Mode B | Heat-out-of-fold two-stage physics-anchored residual model: Stage 1 fits causal O₂-RBF curve; Stage 2 fits inner-8-heat-LOHO-shrunk Ridge on compact spectral features against Stage-1 OOF residuals (explicitly including exact-zero spectral correction endpoint $\alpha=\infty$). | Prevents spectral domain shift from corrupting metallurgical baseline; honestly measures incremental flame signal on top of exact integral O₂. | Incremental gain over O₂-only may be modest on integral target; requires honest paired reporting. | Low–Med |
| `Q3-C-Main-DelayedResidualObserver` | `main_candidate` | Mode C (`A+C` & `B+C`) | Causal delayed-residual bias observer updating $\hat{b}$ on arrived probe readings against buffered uncorrected soft prediction at exact Q2-ordered causal backward source (`r - tau0` then `F_causal - V_eff` for `B+C`; frozen $\tau_{\text{ss}}(4.74)$ for `A+C`), with continuous-time gain $1-e^{-\Delta t/T_{\text{obs}}}$ and stale-bias decay $e^{-\Delta t/T_{\text{decay}}}$. | Monotonically beats 100%-read Persistence and no-probe soft models on both gases & both metrics through `P = 120 s` (`0.5%` realized reads: `CO₂ 1.916 / +0.732`, `CO 5.095 / +0.910`). | Nominal clock compression on sparse Att 5 (`375.5` nom s vs `763.5` phys s) affects `A+C` lookback and `tau0` term. | Low–Med |
| `Q3-A-Dormant-CausalTCN` | `dormant_screened_alternative` | Mode A | Lightweight PyTorch dilated causal 1D-TCN (screened on 3 representative folds: Att 1, Att 5, Att 7). | Strong smoothing on Att 1 (`CO 13.39`) and Att 5 (`CO₂ 1.91`). | **FAILS budget gate**: `~13.5 s/fold` → `~1,170 s` for 90 nested inner fits (`> 300 s` cap) and underperforms HGB on clean Att 7 (`CO 6.14 vs 2.96`). Kept dormant. | High |

## Baseline validity
- **Real task completed**: Yes — `Q3-A-Base-Ridge` (Mode A), `Q3-B-Base-AdditiveRidge` (Mode B), and Frozen Soft Model (zero bias) + Full-Obs & Same-Cadence Persistence (Mode C) all emit real-time `CO₂` and `CO` flow predictions ($\text{m}^3/\text{s}$) on every observed source row with zero future leakage.
- **Comparable output/metric**: Yes — identical fold-frozen integral arrival targets, Q2 `<= 2.5 s` observation-support mask, and per-heat/macro/worst-2 RMSE, MAE, signed bias, and $R^2$.
- **Diagnostic reference classification**: `Q3-B-Diag-O2Only` is explicitly classified as `diagnostic_reference` (not `usable_baseline`) because it omits flame spectral input.

## Risk-probe summary
(Full machine-readable record: [probes/risk_probe_summary.json](probes/risk_probe_summary.json))

| ID | Executability | Data/assumptions | Degeneracy | Sensitivity | Scale | Verdict |
|---|---|---|---|---|---|---|
| `Q3-A-Base-Ridge` | PASS (`1.7 s`) | CONDITIONAL (linear `CO₂ R²=0.013`) | PASS | PASS | PASS | **PASS** |
| `Q3-A-Main-HGB` | PASS (`13.5 s`) | CONDITIONAL (Att 1 leaf tail `16.64`) | PASS | PASS | PASS | **PASS** |
| `Q3-A-Fallback-RidgeHGBBlend` | PASS (`15.2 s`) | PASS (`worst2 CO 15.863`) | PASS | PASS | PASS | **CONDITIONAL** |
| `Q3-B-Diag-O2Only` | PASS (`0.3 s`) | PASS (`CO₂ 2.015, CO 5.751`) | PASS | PASS | PASS | **PASS (diag)** |
| `Q3-B-Main-TwoStageOOF` | PASS (`2.5 s`) | CONDITIONAL (needs inner-LOHO $\alpha$ incl. $\alpha=\infty$) | PASS | PASS | PASS | **PASS** |
| `Q3-C-Main-DelayedResidualObserver` | PASS (`0.8 s`) | PASS (beats Persistence thru `120 s`) | PASS | PASS | PASS | **PASS** |
| `Q3-A-Dormant-CausalTCN` | PASS (3 folds `40.7 s`) | FAIL (90 inner fits `~1,170 s > 300 s`) | PASS | CONDITIONAL (Att 5 row drop) | FAIL | **FAIL (dormant)** |

## Fallback trigger (predeclared before Phase C)
- **Trigger (`Q3-A-Fallback-RidgeHGBBlend`)**: Evaluate candidate blend weights $w \in \{1.0, 0.85, 0.75, 0.65, 0.50\}$ strictly inside each outer fold's 8-heat inner LOHO using the normalized equal-heat composite loss $L_{\text{macro}} = \frac{1}{2}(\text{RMSE}_{\text{CO}_2}/\sigma_{\text{CO}_2} + \text{RMSE}_{\text{CO}}/\sigma_{\text{CO}})$ and worst-2-heat tail loss $L_{\text{tail},2}$. Activate $w < 1.0$ **only if** $L_{\text{tail},2}$ improves by `>= 2%` while neither gas's macro RMSE degrades by more than `+1.0%` (tie-break: prefer higher $w$, i.e. simpler pure pooled HGB).
- **Evidence to evaluate**: Outer 10-fold LOHO comparison table contrasting pure `Pooled HGB` (`w=1.0`) vs inner-selected `Ridge–HGB Blend` on identical supported rows.

## Compact history
- `2026-11-27` (`DEC-Q3-01`..`DEC-Q3-06`): Initial Q3 v1 shortlist formed from 10-fold risk probes (`task-56`, `task-62`, `task-73`, `task-88`, `task-109`) and two-round adversarial Codex (`gpt-6.2-astra`) review; locked exact integral + Q2 support target, pooled HGB (A), heat-OOF two-stage residual Ridge (B), delayed-residual observer (C), and 4-way matched-family combination evaluation.
- `2026-11-27` (`DEC-Q3-07`..`DEC-Q3-09`): Q3 v2 benchmark upgrade formed from three leak-free 10-fold upgrade probes (`task-264`, `task-277`, `task-289`) and Codex (`gpt-6.2-astra`, `08235751-243a-4b72-9a78-4ac4b799d2ef`) review: (1) added 8 causal flame-flicker EWMA-std features (10 & 40 received frames) and per-gas `Hierarchical` MoE gating (`GATES = {0.5,1,2} × {0,0.2,0.35,0.5}`), plus `MoE+C`; (2) upgraded Mode B Stage 1 to vessel-agnostic 14 cubic B-spline (`[0, 3700] m³`) + causal `q6` + drop-rate-invariant `q_ratio` (dropping `t_blow`, `q20/q60`, and vessel ID per probe evidence) with per-gas inner-LOHO Ridge and Stage-2 19-feature compact+flicker Ridge (`α=∞` retained); (3) expanded per-gas exponential observer grid `T ∈ {0.5,1,2.5,6,12} × D ∈ {35,60,100,150,240}` (OU-Kalman retained as sensitivity); (4) added refitted `lag=0` ablation, contiguous-block grouped permutation importance (`q3_feature_importance.csv`), fixed cumulative-O₂ phase diagnostics (`q3_phase_diagnostics.csv`), 9-heat Att 2–10 subtotal comparator, and `fig_q3_07_importance_and_phases.png`.
