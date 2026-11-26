"""One measured interval illustrating meter updates and the mass-conserving reconstruction."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/signals"


def main():
    raw = pd.read_csv(OUT / "series.csv").query("attachment == 1 and 250 <= t <= 265")
    curve = pd.read_csv(OUT / "knots.csv").query("attachment == 1 and 250 <= t <= 265")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.3), layout="constrained")
    axes[0].step(raw.t, raw.oxygen_raw, where="post", color="#8a9299", lw=1.1, label="Meter reading")
    axes[0].plot(curve.t, curve.oxygen, color="#135d70", lw=1.8, label="Reconstructed volume")
    mid = (raw.t.to_numpy()[1:] + raw.t.to_numpy()[:-1]) / 2
    direct = np.diff(raw.oxygen_raw) / np.diff(raw.t)
    axes[1].vlines(mid, 0, direct, colors="#c6c9cb", lw=.8)
    axes[1].scatter(mid, direct, color="#899297", s=9, label="Half-second difference")
    axes[1].plot(curve.t, curve.q, color="#135d70", lw=1.8, label="Reconstructed flow")
    for ax, units in zip(axes, ("Cumulative oxygen (m³)", "Lance flow (m³/s)")):
        ax.set(xlabel="Time (s)", ylabel=units, xlim=(249.7,265.3), xticks=(250,255,260,265))
        ax.grid(axis="y", alpha=.18)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "meter_detail.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
