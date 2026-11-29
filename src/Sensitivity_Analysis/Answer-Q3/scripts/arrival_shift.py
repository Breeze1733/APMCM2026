"""Replay Table 9 and redraw Figure 10 from frozen Q3 predictions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


SRC = Path(__file__).resolve().parents[3]
Q3_RESULTS = SRC / "Q3/results"
DEFAULT_OUTPUT = SRC.parent / ".cache/sensitivity/arrival_shift"
SHIFTS = (-5.0, -2.5, 0.0, 2.5, 5.0)
METRICS = ("spectrum_co2_mae", "spectrum_co_mae", "fused_co2_mae", "fused_co_mae")


def nearest_row(times, query):
    right = np.searchsorted(times, query).clip(0, len(times) - 1)
    left = (right - 1).clip(0, len(times) - 1)
    nearest = np.where(
        np.abs(times[left] - query) <= np.abs(times[right] - query), left, right
    )
    valid = (
        np.isfinite(query) & (query >= times[0]) & (query <= times[-1])
        & (np.abs(times[nearest] - query) <= 0.5)
    )
    return np.where(valid, nearest, -1)


def draw_heat_one(times, arrivals, observations, predictions, dose, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    support = (arrivals >= times[0]) & (arrivals <= times[-1])
    middle = support & (dose >= 600) & (dose < 2400)
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    ax.axvspan(arrivals[middle].min(), arrivals[middle].max(), color="#f2e4bc", alpha=0.55)
    ax.plot(times, observations[:, 1], color="#303841", lw=1.2, label="Measured CO")
    ax.plot(arrivals[support], predictions[0, support, 1], color="#9b5137",
            lw=1.2, label="Spectrum only")
    ax.plot(arrivals[support], predictions[1, support, 1], color="#16658a",
            lw=1.2, label="Spectrum + oxygen")
    ax.set(xlabel="Time at gas analyzer (s)", ylabel="CO flow (m³/s)", ylim=(0, None))
    ax.text(arrivals[middle].mean(), 0.96, "Middle blow", ha="center", va="top",
            transform=ax.get_xaxis_transform())
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3, frameon=False)
    fig.savefig(output)
    plt.close(fig)


def replay(output):
    rows = []
    heat_one = None
    with (
        np.load(Q3_RESULTS / "models/frames_mode_a.npz", allow_pickle=False) as mode_a,
        np.load(Q3_RESULTS / "models/frames_mode_b.npz", allow_pickle=False) as mode_b,
    ):
        for heat in range(1, 11):
            tag = f"h{heat:02d}"
            path = Q3_RESULTS / f"reference/frames/heat_{heat:02d}.npz"
            with np.load(path, allow_pickle=False) as reference:
                main = reference["segment"] == 0
                times = reference["t"][main]
                arrival = reference["dest"][main]
                gas = reference["gas"][main]
                predictions = np.stack((
                    mode_a[f"{tag}_stage4_mode_a_soft"][main],
                    mode_b[f"{tag}_stage4_final_b_soft"][main],
                ))
                matches = np.stack([nearest_row(times, arrival + shift) for shift in SHIFTS])
                np.testing.assert_array_equal(
                    np.flatnonzero(main)[matches[2].clip(0)][matches[2] >= 0],
                    reference["match"][main][reference["match"][main] >= 0],
                )
                np.testing.assert_array_equal(matches[2] >= 0, reference["match"][main] >= 0)
                common = np.all(matches >= 0, axis=0)
                if not common.any():
                    raise ValueError(f"No common matched issue times for heat {heat}.")
                for shift, match in zip(SHIFTS, matches, strict=True):
                    errors = np.abs(predictions[:, common] - gas[match[common]])
                    rows.append((shift, heat, int(common.sum()), *errors.mean(axis=1).ravel()))
                if heat == 1:
                    heat_one = times, arrival, gas, predictions, reference["volume"][main]

    by_heat = pd.DataFrame(rows, columns=("shift_s", "heat", "matched_issue_times", *METRICS))
    by_heat = by_heat.sort_values(["shift_s", "heat"])
    summary = by_heat.groupby("shift_s", as_index=False).agg(
        matched_issue_times=("matched_issue_times", "sum"),
        **{metric: (metric, "mean") for metric in METRICS},
    )
    output.mkdir(parents=True, exist_ok=True)
    by_heat.to_csv(output / "by_heat.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    draw_heat_one(*heat_one, output / "q3_heat1_co_arrival.pdf")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Directory for the replay tables and regenerated figure.")
    print(replay(parser.parse_args().output).round(3).to_string(index=False))
