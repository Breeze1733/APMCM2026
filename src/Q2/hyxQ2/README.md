# Problem B, Question 2 | HYX reconstruction, mechanisms, and delay

| Teammate task | Open |
|---|---|
| Review final Chinese handoff report & modeling caveats (for paper writing / Q3 handoff) | [Chinese handoff report](q2_handoff_report.md), [validation summary](results/q2_validation_summary.json), [independent verification report](results/q2_independent_verification.json) |
| Compare R1 and R2 on measured oxygen and flue-gas data | [Reconstruction metrics](results/q2_reconstruction_metrics.csv), [step and clock diagnostics](figures/fig_q2_03_outlier_step_and_clock_diagnostics.png) |
| Use the reconstructed trajectories in analysis or figures | [0.5 s table](results/q2_continuous_curves_all_heats.csv), [per-heat figures](figures/heats/), [oxygen overview](figures/fig_q2_01_all10_oxygen_curves.png), [gas overview](figures/fig_q2_02_all10_flue_gas_curves.png) |
| Report oxygen-to-gas relationships and stage-dependent gain | [Mechanism CSV](results/q2_mechanisms_summary.csv), [mechanism JSON](results/q2_mechanisms_summary.json), [mechanism figure](figures/fig_q2_04_vo2_gas_relationships.png) |
| Cite a delay at a specific oxygen flow or compare models | [Delay lookup](results/q2_delay_table.csv), [delay curves](figures/fig_q2_05_dynamic_delay_tau_q.png), [nested LOHO scores](results/q2_delay_models_loho.csv) |
| Check support, robustness, uncertainty, and causal replay | [Validation summary](results/q2_validation_summary.json), [LOHO, synthetic, and spectral figure](figures/fig_q2_06_validation_loho_synthetic_spectral.png), [Q2-to-Q3 contract](results/q2_q3_handoff.json) |

## Reproduce from the repository root

Use Python 3.13.2 or a compatible Python with the packages in [requirements.txt](requirements.txt). The run reads all ten approved XLSB attachments under the repository's `Data/` and checks their hashes against the Q1 handoff. It also reads the verified Q1 causal fold archive `.cache/q1-hyx/models/q3_causal_demo_folds.npz` and the ten `attNN_<heat_no>_routeA.npz` files in that directory for the spectral audit. These are outputs of the Q1 runner documented in the [Q1 README](../../Q1/hyxQ1/README.md).

```powershell
python src/Q2/hyxQ2/scripts/run_q2.py
python src/Q2/hyxQ2/scripts/verify_q2.py
```

The runner recalculates the C1 validation and recreates the CSV, JSON, PNG, and Q2 cache outputs. The bootstrap uses seed `2026` and samples ten heats with replacement in each of 500 draws. The four synthetic replicates use seeds `17, 31, 53, 79`. Failed assertions and missing Q1 source assets stop the run with a nonzero exit code. Run `python src/Q2/hyxQ2/scripts/validate_q2.py` for results alone. Running `plotting_q2.py` directly recomputes validation before rendering.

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
    data_io_q2.py                    Workbook verification, segments, physical clock
    reconstruct_q2.py                R1/R2 fits, holdouts, and reconstruction checks
    mechanisms_q2.py                 Alignment, stage models, calculus, and HAC
    delay_q2.py                      Transport, nested LOHO, bootstrap, and diagnostics
    causal_q3_contract.py            Causal stream and all-prefix replay
    validate_q2.py                   C2 aggregation, paired R2 checks, and exports
    plotting_q2.py                    Q1-styled 300-DPI PNGs
    run_q2.py                         End-to-end entry point and output checks
    verify_q2.py                     Decoupled read-only independent audit (65/65 checks)
  results/
    q2_reconstruction_metrics.csv
    q2_continuous_curves_all_heats.csv
    q2_mechanisms_summary.csv
    q2_mechanisms_summary.json
    q2_delay_table.csv
    q2_delay_models_loho.csv
    q2_validation_summary.json
    q2_q3_handoff.json
    q2_independent_verification.json
  figures/
    fig_q2_01_all10_oxygen_curves.png
    fig_q2_02_all10_flue_gas_curves.png
    fig_q2_03_outlier_step_and_clock_diagnostics.png
    fig_q2_04_vo2_gas_relationships.png
    fig_q2_05_dynamic_delay_tau_q.png
    fig_q2_06_validation_loho_synthetic_spectral.png
    heats/fig_q2_heat_{01..10}_6curves.png
```

The repository-level `.cache/q2-hyx/` holds the bootstrap NPZ, detailed sliding-window clock diagnostics, and content-addressed offline Q3 handoff arrays. The existing `c1_*.json` snapshots are reference evidence. The runner calculates fresh results from the C1 source.

## Reading the exports

- **Reconstruction.** The metrics CSV has one line per segment. The main segments use the C1 contiguous oxygen interval and every-seventh gas plateau holdouts. The two tails use a central 12 s oxygen holdout and the same plateau rule. R2 uses the same scoring observations and training-only clock as R1. For oxygen, its cumulative knots are bridged across hidden blocks with interpolated surviving interval rates. For gas, its inputs preserve retained plateau endpoints. Burst RMSE compares each damaged replay to its own method's clean fit on the same injected updates. The per-heat runtime sums measured C2 reconstruction/export diagnostics over its segments. The summary records cross-heat C1 checking, delay, and replay in the stage runtimes.
- **Time and masks.** `t_phys` is in seconds and starts at zero within each segment. CSV rows are on the strict 0.5 s lattice through the last in-domain tick. O2 cumulative volume retains its segment-start offset. CO2 and CO cumulative volumes reset to zero at each segment start. `observed_mask=false` marks the interiors of Att 6's two masked intervals even where the spline has a numerical value. `pcr_valid` requires total carbon gas flow above 0.5 m3/s. Post-break segments are separated and offset for display in the time plots. Raw integrated gas overlays use trapezoidal integration of the measurements.
- **Mechanisms.** The CSV gives whole-segment and stage I/II/III rows. JSON preserves coefficients, correlations, and block-shift nulls. Aligned and unaligned correlations compare the same source rows, with each heat's transport law calibrated on the other nine. Stage boundaries use 450 m3 and 85% of segment-relative oxygen volume. HAC uses 5 s increments and Bartlett bandwidth 12 s. Stages with insufficient support have a status and missing statistics. The Jacobian check uses a centered 0.05 s stencil on the forward transport map. The gain is apparent and on the measured gas-volume basis.
- **Delay and uncertainty.** The lookup uses all ten heats on the primary frozen-support objective for D1, D2, and C2. The Quantile-PWL curves use all resolved oxygen event windows with the modal primary-fold penalty. At 1.85 m3/s the PWL lookup holds the lowest knot value. D1 steady dead time and FOPDT half-step lag have separate columns. The bootstrap interval is pointwise for steady dead time. Flow below 4.0 m3/s is labeled `model_dependent_extrapolation`. Use the held-out scores for model comparison and the zero-volume profile to see how well the data distinguish flow-dependent delay from constant delay.
- **Validation.** The LOHO CSV has 320 rows covering ten held-out heats, eight candidates, and four wash scenarios. Each scenario and heat shares one frozen detector support, with exact indices in the JSON summary. Paired differences are model minus D0 on that support. All delay families share a common `tau(4.74)` anchor, an explicit zero-slope submodel, and bounded continuous local refinement. D3 group timing remains dormant under the C1 activation criterion. The clock-deletion reference is the inferred dense-update clock, and short post-break tails include a tick-calibration guard verified at 35%, 50%, and 65% block centers. Spectral corroboration uses the Q1 600-800 nm reconstructions with whitened innovations and a block-shift null, alongside causal multiband sensitivity. Synthetic recovery measures whether the locally refined search recovers specified synthetic delays. Additional anti-overfitting sensitivities (`gas_lambda`, `mixing_ceiling`, `centering`, `stage_II_HAC`, `spectral`, `tail_blocks`) are archived under `optimization_sensitivities` in `q2_validation_summary.json`.
- **Q3 boundary.** The handoff contains the offline trace assets, the training-only fold parameters, and the receipt-time predictor contract. Use the online allowlist and frozen fold coefficients when issuing predictions. The pipeline tests all 13,589 cutoffs by comparing each true prefix and each mutated-suffix prefix to the full-run bit patterns.

The runner checks all ten heats and twelve segments, 0.5 s grid spacing, nonnegative flows, monotone cumulative volumes, relative quadrature closure below 0.001, PCR masks, frozen LOHO sample counts, 500 bootstrap draws, 126 clock-deletion cases, 15 Att 5 jumps, and zero causal replay mismatches. It also opens and verifies every expected PNG and its 300-DPI metadata. CSV blanks and JSON `null` represent unavailable values.

The verified export contains 15,411 trajectory rows. Both post-break tails have insufficient forward transport history for the aligned mechanism estimates. In primary LOHO, D1's equal-heat mean RMSE is about 0.0013 m3/s higher than D0's. The bootstrap pointwise contrast for D1's steady lag at 4.35 versus 4.74 m3/s spans 0 to 4.16 s.
