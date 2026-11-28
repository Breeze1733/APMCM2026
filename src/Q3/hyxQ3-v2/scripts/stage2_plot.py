"""Plot the registered sampling-period comparison from the ten-heat score table."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    out = Path(__file__).resolve().parents[1] / "results/stage2"
    result = pd.read_csv(out / "period_recommendation.csv")
    periods = [.5, 15, 30, 60, 120, np.inf]
    colors = {"B+C": "#21658a", "O2Only+C": "#a04d32"}
    labels = {"B+C": "Spectrum + oxygen + probe", "O2Only+C": "Oxygen + probe"}
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.7), layout="constrained")
    for ax, gas, title in zip(axes, ["CO2", "CO"], ["CO₂", "CO"]):
        for model, style, marker in [("B+C", "-", "o"), ("O2Only+C", "--", "s")]:
            series = result.loc[(result.model == model) & (result.gas == gas)].set_index("period")
            ax.plot(range(6), series.loc[periods].measured_mae, marker=marker, ms=4,
                    ls=style, color=colors[model], label=labels[model], lw=1.7)
        ax.set(title=title, xlabel="Nominal probe interval (s)", ylabel="Measured MAE (m³/s)")
        ax.set_xticks(range(6), ["0.5", "15", "30", "60", "120", "Off"])
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "sampling_period.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
