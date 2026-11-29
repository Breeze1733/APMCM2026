"""Plot paired errors for the ten held-out heats from the final Q3 evaluation."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import findfont
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "src/Q3/results/q3_final_by_heat.csv"
OUTPUT = ROOT / ".cache/paper_figures/q3_heat_feedback_mae"
BLUE = "#13658a"
GRAY = "#515b66"


def main():
    data = pd.read_csv(RESULTS)
    probe_off = (data.condition == "Mode B") & np.isinf(data.period)
    probe_on = (data.condition == "B+C") & (data.period == 30)
    data = data.loc[(probe_off | probe_on) & ~data.shutoff]
    pairs = data.pivot(index="heat", columns=["gas", "condition"], values="measured_mae")
    assert pairs.index.tolist() == list(range(1, 11))
    assert pairs.shape == (10, 4) and pairs.notna().all().all()
    available = findfont("Times New Roman", fallback_to_default=True)
    family = "DejaVu Sans" if "DejaVuSans" in available else "Times New Roman"
    plt.rcParams.update({"font.family": family, "pdf.fonttype": 42,
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 3.65), sharey=True)
    fig.subplots_adjust(left=.143, right=.98, bottom=.15, top=.835, wspace=.19)
    mean_y = 11.65
    for ax, gas, title, limit, ticks in zip(
        axes, ["CO2", "CO"], ["CO₂", "CO"], [3, 8.5], [[0, 1, 2, 3], [0, 2, 4, 6, 8]]
    ):
        off, on = pairs[gas]["Mode B"], pairs[gas]["B+C"]
        assert pairs.index[on > off].tolist() == [6]
        y = [*pairs.index, mean_y]
        x_off, x_on = [*off, off.mean()], [*on, on.mean()]
        ax.set_facecolor("none")
        ax.set(xlim=(0, limit), xticks=ticks, yticks=y,
               yticklabels=[*map(str, pairs.index), "10-heat mean"], ylim=(12.22, .40))
        ax.grid(axis="x", color="#d9dfe1", linewidth=.45)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", length=3, pad=3)
        ax.hlines(y, np.minimum(x_off, x_on), np.maximum(x_off, x_on),
                  color="#9aa5ad", lw=1.3)
        ax.scatter(x_off, y, s=31, facecolors="white", edgecolors=GRAY, linewidths=1.1, zorder=3)
        ax.scatter(x_on, y, s=17, color=BLUE, zorder=4)
        ax.set_title(title, loc="left", pad=4, fontweight="bold", fontsize=12)
        reduction = 100 * (1 - on.mean() / off.mean())
        ax.text(.98, mean_y, f"{reduction:.1f}% lower", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=9, color=BLUE)
    for index in (5, 10):
        axes[0].get_yticklabels()[index].set_fontweight("bold")
    axes[0].text(-.035, 1.025, "Heat", transform=axes[0].transAxes,
                 ha="right", fontsize=10, fontweight="bold")
    def figure_y(row):
        return fig.transFigure.inverted().transform(axes[0].transData.transform((0, row)))[1]
    lower, upper = figure_y(6.46), figure_y(5.54)
    fig.add_artist(Rectangle((.095, lower), .891, upper-lower, transform=fig.transFigure,
                             color="#fcf3d9", lw=0, zorder=-1))
    divider_y = figure_y(10.82)
    fig.add_artist(Line2D([.035, .98], [divider_y, divider_y], transform=fig.transFigure,
                          color="#808890", lw=.65))
    handles = [Line2D([], [], ls="", marker="o", ms=5.8, mfc="white", mec=GRAY),
               Line2D([], [], ls="", marker="o", ms=4.4, color=BLUE)]
    fig.legend(handles, ["Probe off", "Nominal 30 s (every 60 rows)"], loc="upper center", ncols=2,
               frameon=False, bbox_to_anchor=(.54, 1.0), handlelength=1, columnspacing=2)
    fig.supxlabel("Mean absolute error (m³/s)", y=.015, fontsize=11)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUTPUT.with_suffix("." + ext), dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    main()
