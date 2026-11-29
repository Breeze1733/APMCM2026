# 2026 APMCM Problem B supporting materials

`Bapmcm26301827fj.rar` is the optional supporting archive for Team
`apmcm26301827`. It contains the programs, derived data and results cited in
the paper.

## Directory Layout

Create a working directory (called `work` below) with a subdirectory named
`src`. Extract the **contents** of the RAR directly into `work/src/` so that
this file is at `work/src/README.md`. The scripts use this layout to locate
inputs across modules. Run all commands below from `work/`.

```text
work/
  Data/                    Contest data files
  src/
    README.md
    requirements.txt
    Q0/                    Clock calibration and half-second grid
    Q1/                    Spectral repair, reconstruction, and validation
    Q2/                    Oxygen and gas curves, relationships, and delay
    Q3/                    Prediction, frozen frames, and causal validation
    Sensitivity_Analysis/
      Q2/                  Mixing-time experiment
      Q3/                  Spectral ablation, probe replay, arrival-time shifts
```

The `scripts/` directories contain executable code and `results/` contains the reported numerical evidence. The manuscript carries the presentation figures. The supporting archive retains the Q2 six-curve PDF used by `verify_q2.py`. The AI Tool Use Report accompanies the manuscript separately.

## Data and Environment

Place the contest data files in `work/Data/`.

Use Python 3.13 and install the CPU environment from the archive.

```powershell
python -m pip install -r src/requirements.txt
```

All stages run on the CPU. The ablation and nested refits use the specified scikit-learn version for the historical histogram bins. Set `NUMBA_NUM_THREADS` before launching the probe replay to control parallel observer trajectories.

## Reproduction Commands

For a full reproduction, run the following commands in order.

```powershell
python -B src/Q0/scripts/run_q0.py
python -B src/Q0/scripts/run_q0.py
python -B src/Q0/scripts/report_half_second.py
python -B src/Q0/scripts/plotting_q0.py

python -B src/Q1/scripts/run_q1.py
python -B src/Q1/scripts/plotting.py
python -B src/Q1/scripts/verify_q1.py

python -B src/Q2/scripts/run_q2.py
python -B src/Q2/scripts/verify_q2.py

python -B src/Q3/scripts/run_q3.py --workers 4
```

The two Q0 runs record cold and warm timings. Q0 uses the supplied Q1 handoff to check workbook hashes. Q1 then uses the Q0 row mapping and refreshes its handoff for Q3. Q3 fitting uses the new Q1 raw cache and the Q2 contracts, with offline alignment confined to label construction and scoring.

### Sensitivity experiments

Run these experiments after the model pipeline. The ablation entry point prepares inputs and refits the fused predictor for parity before fitting the control. When running the probe experiment alone, run `sensitivity_ablation/prepare.py` before the first `build.py` command. Complete every heat at each stage before advancing.

```powershell
$sa = 'src/Sensitivity_Analysis'
$q3 = "$sa/Q3/scripts"

python -B "$q3/arrival_shift.py"
python -B "$sa/Q2/scripts/delay_sensitivity.py"
python -B "$q3/sensitivity_ablation/run_ablation.py"
python -B "$q3/sensitivity_oof/build.py" outer-project
python -B "$q3/sensitivity_oof/build.py" baseline
python -B "$q3/sensitivity_oof/build.py" inner-project
python -B "$q3/sensitivity_oof/build.py" inner
python -B "$q3/sensitivity_probe/run_probe.py" --baseline
python -B "$q3/sensitivity_probe/run_probe.py" --stage initial
python -B "$q3/sensitivity_probe/run_probe.py" --stage expanded
```

Sensitivity reruns write under `.cache/sensitivity/`. Compare the regenerated results with the supplied CSV and JSON files before interpreting differences across environments. Table 6 uses a nominal row-based probe schedule. Fig. 15 uses the calibrated clock and retuned feedback.

## Paper Output Map

Paths are relative to the archive root. The map identifies the numerical evidence for the manuscript figures and tables. Fig. 10 illustrates the Q3 pipeline.

| Paper location | Entry point | Outputs and evidence |
| --- | --- | --- |
| §5, Table 1 and Figs. 1–3 | `Q0/scripts/report_half_second.py` | `Q0/results/q0_half_second_calibration_summary.csv` and `Q0/results/q0_half_second_row_mapping.csv`. |
| §6, Tables 2–3 and Figs. 4–6 | `Q1/scripts/run_q1.py`, `Q1/scripts/plotting.py` | `Q1/results/q1_validation_metrics.json` and `Q1/results/q1_summary_table.csv`. Table 2 adds the duplicate- and bad-channel counts to confirmed block exclusions, then reports saturation separately. |
| §7, Tables 4–5 and Figs. 7–8 | `Q2/scripts/run_q2.py` | `Q2/results/curves.csv`, `Q2/results/oxygen_relations_cross_heat.csv`, `Q2/results/oxygen_relations_peak_increment.csv`, and `Q2/results/delay_table.csv`. For Table 4 use `dx=100, dt=20`. Fig. 7 is `Q2/figures/fig_q2_01_all10_6curves_2x3.pdf`. |
| §8, Table 6 and Fig. 11 | `Q3/scripts/run_q3.py --evaluate-only` | `Q3/results/q3_cadence.csv` and `Q3/results/q3_final_by_heat.csv`. |
| §9.1, Fig. 12 | `Q3/scripts/run_q3.py --evaluate-only` | `Q3/results/q3_final_by_heat.csv`. |
| §9.1 and §9.4, Fig. 13 and Table 8 | `Sensitivity_Analysis/Q3/scripts/arrival_shift.py` | `Sensitivity_Analysis/Q3/results/arrival_shift/summary.csv` and `Sensitivity_Analysis/Q3/results/arrival_shift/by_heat.csv`. |
| §9.1, Table 7 | `Sensitivity_Analysis/Q3/scripts/sensitivity_ablation/run_ablation.py` | `Sensitivity_Analysis/Q3/results/sensitivity_ablation/summary.csv` and `Sensitivity_Analysis/Q3/results/sensitivity_ablation/effects.csv`. |
| §9.2, Fig. 14 | `Sensitivity_Analysis/Q2/scripts/delay_sensitivity.py` | In `Sensitivity_Analysis/Q2/results/sensitivity/`, see `profiles_mean.csv`, `delay_band.csv` and `free_fits.csv`. |
| §9.3, Fig. 15 | `Sensitivity_Analysis/Q3/scripts/sensitivity_probe/run_probe.py` | In `Sensitivity_Analysis/Q3/results/sensitivity_probe/`, see `expanded_table.csv`, `expanded_by_heat.csv`, and `expanded_parameters.csv`. `Sensitivity_Analysis/Q3/scripts/sensitivity_probe/cpu_replay.py` evaluates fitted observer trajectories. |
