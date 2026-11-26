"""Draw heat-equal window lag medians and the full-sample inverse-flow fit."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent


def main():
    bins = pd.read_csv(ROOT / "window_bins.csv")
    models = pd.read_csv(ROOT / "shared_parameters.csv")
    bins = bins.query("width_s == 150 and cohort == 'all' and heats > 0 and max_q <= 5.9")
    k = models.query("width_s == 150 and cohort == 'all' and model == 'shared_inverse'").coefficient.item()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.0, 2.35))
    fig.subplots_adjust(left=.077, right=.987, bottom=.27, top=.80, wspace=.14)
    for ax, (name, title) in zip(axes, [("co2", "CO₂"), ("co", "CO")]):
        group = bins[bins.species == name].sort_values("typical_q")
        q = group.typical_q.to_numpy()
        lag = group.heat_median_lag_s.to_numpy()
        low = group.heat_medians_p25_s.to_numpy()
        high = group.heat_medians_p75_s.to_numpy()
        v = np.linspace(group.min_q.min(), group.max_q.max(), 150)
        curve, = ax.plot(v, k/v, color="#ac5027", linestyle="--", linewidth=1.4,
                         label="Shared conditional fit K/q")
        obs = ax.errorbar(q, lag, yerr=np.stack([lag-low, high-lag]), fmt="o",
                          color="#125a68", linewidth=1.2, capsize=3, markersize=4.6,
                          label="Across-heat median and IQR")
        ax.set_title(title, loc="left", y=1.01, pad=0, fontsize=10)
        ax.grid(axis="y", alpha=.17)
        ax.set(xlim=(3.45,6), ylim=(0,90), xticks=[3.5,4,4.5,5,5.5,6],
               yticks=[0,20,40,60,80], xlabel="Mean lance flow (m³/s)")
    axes[0].set_ylabel("Apparent lag (s)")
    fig.legend(handles=[obs, curve], loc="upper center", ncol=2, frameon=False,
               fontsize=8, bbox_to_anchor=(.53,1.015))
    fig.savefig(ROOT / "window_comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
