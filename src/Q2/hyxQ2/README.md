# Problem B, Question 2 | HYX reconstruction, mechanisms, and delay

| Teammate task | Open |
|---|---|
| Review final Chinese handoff report & modeling caveats (for paper writing / Q3 handoff) | [Chinese handoff report](q2_handoff_report.md), [validation summary](results/q2_validation_summary.json), [independent verification report](results/q2_independent_verification.json) |
| Compare R1 and R2 on measured oxygen and flue-gas data | [Reconstruction metrics](results/q2_reconstruction_metrics.csv), [step and clock diagnostics](figures/fig_q2_02_outlier_step_and_clock_diagnostics.png) |
| Use the reconstructed trajectories in analysis or figures | [0.5 s table](results/q2_continuous_curves_all_heats.csv), [all-10-heat 6-curve overlay](figures/fig_q2_01_all10_6curves_overlay.png) |
| Report oxygen-to-gas cross-heat generalization, classic stats, and stage mechanisms | [Relations LOHO table](results/q2_relations_loho_summary.csv), [mechanism CSV](results/q2_mechanisms_summary.csv), [mechanism JSON](results/q2_mechanisms_summary.json), [mechanism figure](figures/fig_q2_03_vo2_gas_relationships.png) |
| Cite a delay at a specific oxygen flow, unconstrained bin lags, or compare models | [Delay lookup](results/q2_delay_table.csv), [unconstrained lag bins](results/q2_delay_unconstrained_bins.csv), [delay curves](figures/fig_q2_04_dynamic_delay_tau_q.png), [nested LOHO scores](results/q2_delay_models_loho.csv) |
| Inspect startup oxygen-dose onset, detrended alignment gain, optical delay, and Q3 replay | [Startup onset table](results/q2_onset_response.csv), [onset & alignment figure](figures/fig_q2_06_onset_and_alignment_validation.png), [LOHO, synthetic, and spectral figure](figures/fig_q2_05_validation_loho_synthetic_spectral.png), [Q2-to-Q3 contract](results/q2_q3_handoff.json) |

## Reproduce from the repository root

Use Python 3.13.2 or a compatible Python with the packages in [requirements.txt](requirements.txt). Q2 fits its curves and delays from the [Q0 preprocessed segment bundle](../../Q0/hyxQ0/results/q0_preprocessed_segments.npz), including both reblow tails. To rebuild the bundle, run `python -B src/Q0/hyxQ0/scripts/timebase_q0.py` from the repository root. Workbook measurements also supply the spectral and online replay checks. The run reads all ten approved XLSB attachments under the repository's `Data/`, verifies and consumes the Q0 unified offline timebase [Q0 timebase handoff](../../Q0/hyxQ0/results/q0_timebase_handoff.json) (`P0_IVS_Clock`, `offline_only: true`) for all ten `seg 0` main-blow segments while keeping post-break `seg 1` tails on segment-local physical clocks and strictly isolating Q3 online causal replay from offline paths. It also verifies and reads the refreshed Q1 handoff [Q1 README](../../Q1/hyxQ1/README.md) and `.cache/q1-hyx/models/` archives (`attNN_<heat_no>_routeA.npz`, `attNN_<heat_no>_routeB.npz`, and `q3_causal_demo_folds.npz`) for the spectral corroboration and optical-delay audits.

```powershell
python -B src/Q2/hyxQ2/scripts/run_q2.py
python -B src/Q2/hyxQ2/scripts/verify_q2.py
```

The runner recalculates the C1 validation and recreates the 11 CSV/JSON result files, 6 300-DPI PNG figures, and Q2 cache outputs. The bootstrap uses seed `2026` and samples ten heats with replacement in each of 500 draws. The four synthetic replicates use seeds `17, 31, 53, 79`. Failed assertions or upstream Q0/Q1 hash mismatches stop the run with a nonzero exit code. Run `python -B src/Q2/hyxQ2/scripts/validate_q2.py` for results alone. Running `plotting_q2.py` directly recomputes validation before rendering.

## Directory and file index

```text
src/Q2/hyxQ2/
  README.md
  q2_handoff_report.md               Team modeling handoff report (Chinese, paper-out format)
  requirements.txt
  q2_data_audit.md
  planning/                          Problem parse, assumptions, symbol table
  methods/Q2/                        Method card, decision log, risk probes
  scripts/
    data_io_q2.py                    Workbook verification, Q0 segment loading and Q0/Q1 lineage
    reconstruct_q2.py                R1/R2 fits, holdouts, and reconstruction checks
    mechanisms_q2.py                 Alignment, cross-heat LOHO, classic stats, onset, HAC
    delay_q2.py                      Transport, unconstrained bins, optical delay, bootstrap
    causal_q3_contract.py            Causal stream and all-prefix replay
    validate_q2.py                   C2 aggregation, paired R2 checks, and exports
    plotting_q2.py                    Q1-styled 300-DPI PNGs (6 figures)
    run_q2.py                         End-to-end entry point and output checks
    verify_q2.py                     Decoupled read-only independent audit (71/71 checks)
  results/
    q2_reconstruction_metrics.csv
    q2_continuous_curves_all_heats.csv
    q2_mechanisms_summary.csv
    q2_mechanisms_summary.json
    q2_relations_loho_summary.csv
    q2_delay_table.csv
    q2_delay_models_loho.csv
    q2_delay_unconstrained_bins.csv
    q2_onset_response.csv
    q2_validation_summary.json
    q2_q3_handoff.json
    q2_independent_verification.json
  figures/
    fig_q2_01_all10_6curves_overlay.png
    fig_q2_02_outlier_step_and_clock_diagnostics.png
    fig_q2_03_vo2_gas_relationships.png
    fig_q2_04_dynamic_delay_tau_q.png
    fig_q2_05_validation_loho_synthetic_spectral.png
    fig_q2_06_onset_and_alignment_validation.png
```

The repository-level `.cache/q2-hyx/` holds the bootstrap NPZ, detailed sliding-window clock diagnostics, and content-addressed offline Q3 handoff arrays. The existing `c1_*.json` snapshots are reference evidence. The runner calculates fresh results from the C1 source.

## Reading the exports

- **Upstream lineage.** `q2_validation_summary.json["upstream_lineage"]` records the SHA-256 of `q0_preprocessed_segments.npz`, `q0_timebase_handoff.json`, `q1_q3_handoff.json`, and all 21 `.cache/q1-hyx/models/` archives, confirming 10/10 exact `seg 0` clock identity with Q0 `P0_IVS_Clock` and `offline_only: true` isolation from Q3 causal features.
- **Reconstruction.** The metrics CSV has one line per segment. The main segments use the C1 contiguous oxygen interval and every-seventh gas plateau holdouts. The two tails use a central 12 s oxygen holdout and the same plateau rule. R2 uses the same scoring observations and training-only clock as R1.
- **Time and masks.** `t_phys` is in seconds and starts at zero within each segment (`seg 0` matches Q0 `P0_IVS_Clock`). CSV rows are on the strict 0.5 s lattice through the last in-domain tick. `observed_mask=false` marks the interiors of Att 6's two masked intervals even where the spline has a numerical value. `pcr_valid` requires total carbon gas flow above 0.5 m3/s.
- **Mechanisms & cross-heat relations.** `q2_relations_loho_summary.csv` reports 10-fold LOHO macro/median/worst MAE, macro RMSE, and macro/pooled $R^2$ across four baselines (`oxygen_curve`, `integrated_oxygen_curve`, `time_curve`, `oxygen_affine`), four targets (`q_CO2`, `q_CO`, `Q_CO2`, `Q_CO`), and three grid pairs (`50/10`, `100/20`, `200/40`) on the 14,835 observed 0.5 s rows (`0 <= x <= 3300 m³`). `q2_mechanisms_summary.csv/.json` adds level and 20 s-increment Spearman $\rho$, cumulative OLS slope/$R^2$, and peak-order ratios $V_{\text{peak}}/V_{\text{tot}}$ (`10/10` CO₂ before CO), alongside aligned stage-I/II/III decomposition, Jacobian checks, and HAC regressions.
- **Delay, unconstrained bins, optical audit, and onset.** `q2_delay_table.csv` gives the 9-flow `D1_plug` lookup (with `q < 4.0 m³/s` explicitly labeled `model_dependent_extrapolation`), while `q2_delay_unconstrained_bins.csv` reports signed unconstrained sliding-window lags across 90/120/150 s widths and five flow bins (`<4.0`, `4.0-4.5`, `4.5-5.0`, `5.0-5.5`, `>=5.5`, with `>=5.0` transparently empty on `t_phys`). `q2_validation_summary.json` records the 2,894-row frozen-support detrended correlation gains (`Unaligned` vs `D0_const`/`D1_plug`/`Quantile-PWL`) and the nested 10-fold LOHO optical-delay audit (strict receipt-time zero-leakage and offline Route B arms; constant optical delay retained as comparator). `q2_onset_response.csv` reports dual-clock (`t_phys` and `t_nominal`) startup cumulative-oxygen onset across thresholds (`0.5/1.0/2.0 m³/s`), persistence windows (`1/3/5 s`), and four cohorts (`all10`, `without_heat5`, `without_heat6`, `without_heat5_6`), flagging Att 6's physical CO crossing inside the `114.684–120.224 s` masked gap.
- **Q3 boundary.** The handoff contains offline trace assets, training-only fold parameters, and the receipt-time predictor contract. The pipeline verifies all 13,589 cutoffs across 21 output fields with zero bit mismatches.

The verified export contains 15,411 trajectory rows, 11 result files (+ verification receipt), and 6 300-DPI figures (`71/71` independent checks in `verify_q2.py`, `0 failures`). In primary LOHO, D1's equal-heat mean RMSE is about 0.0013 m³/s higher than D0's, while alignment itself raises frozen combined-gas detrended correlation from `0.2237` to `0.5744` (`p = 0.00195`).
