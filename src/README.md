# APMCM Problem B supporting materials

## Directory Layout

Keep the top-level directory named `src` when extracting the archive.
Run the commands below from its parent directory.

```text
work/
  Data/                    Official workbooks, supplied separately
  src/
    README.md
    requirements.txt
    Q0/                    Clock calibration and half-second grid
    Q1/                    Spectral repair, reconstruction, and validation
    Q2/                    Oxygen and gas curves, relationships, and delay
    Q3/                    Prediction, frozen frames, and causal validation
    Sensitivity_Analysis/
      Answer-Q2/           Mixing-time experiment
      Answer-Q3/           Spectral ablation, probe replay, arrival-time shifts
```

The `scripts/` directories contain executable code and `results/` contains the reported numerical evidence. The manuscript carries the presentation figures. The supporting archive retains the Q2 six-curve PDF used by `verify_q2.py`. The AI Tool Use Report accompanies the manuscript separately.

## Data and Environment

Place the ten official `Attachment N. Heat No. ….xlsb` workbooks in `work/Data/`, using the updated Attachment 1 with its gas measurements. The filenames must match the contest release. The scripts verify workbook fingerprints against the supplied Q1 handoff. The supporting archive contains derived outputs and frozen predictions. The raw workbooks are supplied separately.

Use Python 3.13 and install the CPU environment from the archive.

```powershell
python -m pip install -r src/requirements.txt
```

All stages run on the CPU. The ablation and nested refits use the specified scikit-learn version for the historical histogram bins. Set `NUMBA_NUM_THREADS` before launching the probe replay to control parallel observer trajectories.

## Reproduction Commands

### Frozen replay and full model pipeline

Replay the archived Q3 predictions and the arrival-time experiment directly from the package. These commands can run before acquiring the workbooks. They write diagnostic outputs, so use a working copy of the extracted archive.

```powershell
python -B src/Q3/scripts/run_q3.py --evaluate-only
python -B src/Sensitivity_Analysis/Answer-Q3/scripts/arrival_shift.py
```

The arrival-time replay writes `summary.csv`, `by_heat.csv`, and a regenerated Fig. 10 to `.cache/sensitivity/arrival_shift/`.

To recompute from the workbooks, run the stages in order.

```powershell
python -B src/Q0/scripts/run_q0.py
python -B src/Q0/scripts/run_q0.py
python -B src/Q0/scripts/report_half_second.py
python -B src/Q0/scripts/plotting_q0.py
python -B src/Q0/scripts/verify_q0.py

python -B src/Q1/scripts/run_q1.py
python -B src/Q1/scripts/plotting.py
python -B src/Q1/scripts/verify_artifacts.py

python -B src/Q2/scripts/run_q2.py
python -B src/Q2/scripts/verify_q2.py

python -B src/Q3/scripts/run_q3.py --workers 4
```

The two Q0 runs record cold and warm timings. Q0 uses the supplied Q1 handoff to check workbook hashes. Q1 then uses the Q0 row mapping and refreshes its handoff for Q3. The Q0 verifier records four known failures in stress tests concerning literal finiteness, monotonicity before projection, and grid invariance. These give exit status 1. Compare the failed check names with the supplied Q0 verification report before proceeding. Q3 fitting uses the new Q1 raw cache and the Q2 contracts, with offline alignment confined to label construction and scoring. Its full fitting and validation stages may take substantially longer than replay.

### Sensitivity experiments

Run after the model pipeline or against the supplied Q3 predictions and verified upstream data. The `--baseline` probe command can also be run independently for a fast check of the archived nominal schedules. The ablation entry point prepares inputs and refits the complete Model B for parity before fitting the control. When running the probe experiment alone, run `sensitivity_ablation/prepare.py` before the first `build.py` command. Complete every heat at each stage before advancing.

```powershell
$sa = 'src/Sensitivity_Analysis'
$q3 = "$sa/Answer-Q3/scripts"

python -B "$sa/Answer-Q2/scripts/delay_sensitivity.py"
python -B "$q3/sensitivity_ablation/run_ablation.py"
python -B "$q3/sensitivity_oof/build.py" outer-project
python -B "$q3/sensitivity_oof/build.py" baseline
python -B "$q3/sensitivity_oof/build.py" inner-project
python -B "$q3/sensitivity_oof/build.py" inner
python -B "$q3/sensitivity_probe/run_probe.py" --baseline
python -B "$q3/sensitivity_probe/run_probe.py" --stage initial
python -B "$q3/sensitivity_probe/run_probe.py" --stage expanded
```

Sensitivity reruns write under `.cache/sensitivity/`. Compare the regenerated results with the supplied CSV and JSON files before interpreting differences across environments. Table 6 uses a nominal row-based probe schedule. Table 8 uses the calibrated clock and retuned feedback.

## Paper Output Map

Paths are relative to `src/`. The map identifies the numerical evidence for the manuscript figures and tables. Fig. 7 illustrates the Q3 pipeline.

| Paper location | Entry point | Outputs and evidence |
| --- | --- | --- |
| §5, Table 1 and Figs. 1–2 | `Q0/scripts/report_half_second.py` | `Q0/results/q0_half_second_calibration_summary.csv` and `Q0/results/q0_half_second_row_mapping.csv`. |
| §6, Tables 2–3 and Figs. 3–4 | `Q1/scripts/run_q1.py`, `Q1/scripts/plotting.py` | `Q1/results/q1_validation_metrics.json` and `Q1/results/q1_summary_table.csv`. Table 2 adds the duplicate- and bad-channel counts to confirmed block exclusions, then reports saturation separately. |
| §7, Tables 4–5 and Figs. 5–6 | `Q2/scripts/run_q2.py` | `Q2/results/curves.csv`, `Q2/results/oxygen_relations_cross_heat.csv`, `Q2/results/oxygen_relations_peak_increment.csv`, and `Q2/results/delay_table.csv`. For Table 4 use `dx=100, dt=20`. Fig. 5 is `Q2/figures/fig_q2_01_all10_6curves_2x3.pdf`. |
| §8, Table 6 and Figs. 7–8 | `Q3/scripts/run_q3.py --evaluate-only` | `Q3/results/q3_cadence.csv` and `Q3/results/q3_final_by_heat.csv`. |
| §9.1, Fig. 9 | `Q3/scripts/run_q3.py --evaluate-only` | `Q3/results/q3_final_by_heat.csv`. |
| §9.1 and §9.4, Fig. 10 and Table 9 | `Sensitivity_Analysis/Answer-Q3/scripts/arrival_shift.py` | `Sensitivity_Analysis/Answer-Q3/results/arrival_shift/summary.csv` and `Sensitivity_Analysis/Answer-Q3/results/arrival_shift/by_heat.csv`. |
| §9.1, Table 7 | `Sensitivity_Analysis/Answer-Q3/scripts/sensitivity_ablation/run_ablation.py` | `Sensitivity_Analysis/Answer-Q3/results/sensitivity_ablation/summary.csv` and `Sensitivity_Analysis/Answer-Q3/results/sensitivity_ablation/effects.csv`. |
| §9.2, Fig. 11 | `Sensitivity_Analysis/Answer-Q2/scripts/delay_sensitivity.py` | In `Sensitivity_Analysis/Answer-Q2/results/sensitivity/`, see `profiles_mean.csv`, `delay_band.csv` and `free_fits.csv`. |
| §9.3, Table 8 | `Sensitivity_Analysis/Answer-Q3/scripts/sensitivity_probe/run_probe.py` | In `Sensitivity_Analysis/Answer-Q3/results/sensitivity_probe/`, see `expanded_table.csv`, `expanded_by_heat.csv`, and `expanded_parameters.csv`. `Sensitivity_Analysis/Answer-Q3/scripts/sensitivity_probe/cpu_replay.py` evaluates fitted observer trajectories. |
