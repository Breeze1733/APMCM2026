"""Summarize persistent spectral ridges and draw traceable local examples."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]


def longest_run(line):
    borders = np.flatnonzero(np.diff(np.r_[False, line, False].astype(int)))
    if not borders.size:
        return 0, 0, 0
    starts, stops = borders[::2], borders[1::2]
    best = int(np.argmax(stops - starts))
    return int(stops[best] - starts[best]), int(starts[best]), int(stops[best])


def local_examples():
    results = ROOT / "results"
    figures = ROOT / "figures"
    figures.mkdir(exist_ok=True)
    data = ROOT / "data"
    changes, features = [], []
    examples = {}
    longest = 0
    for h in range(1, 11):
        with np.load(data / f"heat{h:02d}.npz") as original, np.load(data / f"surface{h:02d}.npz") as surface:
            t, w, raw = (original[k] for k in ("t", "wavelength", "intensity"))
            clean, mask, ceiling = (surface[k] for k in ("intensity", "mask", "ceiling"))
            name = str(original["heat_id"])
            for i, j in np.argwhere(mask):
                changes.append((h, name, int(i + 1), t[i], int(j + 1), w[j], raw[i,j], clean[i,j], float(clean[i,j]) - raw[i,j]))
            profile = np.median(clean, axis=0)
            j = int(np.argmax(profile))
            features.append(dict(attachment=h, heat_id=name, median_spectrum_peak_nm=w[j],
                                 median_spectrum_peak_value=profile[j], median_spectrum_ties=int((profile == profile[j]).sum())))
            if h == 1:
                i = len(t) // 2
                examples["ridge"] = dict(heat=h, row=i, col=j, time=float(t[i]), wavelength=float(w[j]))
            for i in np.flatnonzero(ceiling.any(axis=1)):
                length, left, right = longest_run(ceiling[i])
                if length > longest:
                    longest = length
                    examples["ceiling"] = dict(heat=h, row=int(i), left=left, right=right, length=length,
                                               time=float(t[i]), start_nm=float(w[left]), end_nm=float(w[right-1]))
    with (results / "heat_features.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(features[0]))
        writer.writeheader()
        writer.writerows(features)
    # Deliberately show the largest edit and the longest plateau, not a random sample of edits.
    h, name, seq, time, col, wavelength, old, new, delta = max(changes, key=lambda row: abs(row[-1]))
    examples["edit"] = dict(heat=h, row=seq-1, col=col-1, time=float(time), wavelength=float(wavelength),
                            original=float(old), repaired=float(new), change=float(delta))
    (results / "examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")
    draw(examples)


def draw(examples):
    plt.rcParams.update({"font.size": 9.5, "axes.spines.right": False, "axes.spines.top": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"], "axes.labelcolor": "#283849"})
    fig, axes = plt.subplots(1, 3, figsize=(9.7, 2.75))
    fig.subplots_adjust(left=.066, right=.984, bottom=.22, top=.78, wspace=.34)
    titles = ("A   Largest correction", "B   Persistent band", "C   Recorded ceiling")
    for ax, key, title in zip(axes, ("edit", "ridge", "ceiling"), titles):
        rec = examples[key]
        h, i = rec["heat"], rec["row"]
        with np.load(ROOT / "data" / f"heat{h:02d}.npz") as original, np.load(ROOT / "data" / f"surface{h:02d}.npz") as model:
            raw, w, clean = original["intensity"], original["wavelength"], model["intensity"]
            if key == "edit":
                j = rec["col"]
                sl = slice(max(0,j-10), min(len(w),j+11))
                ax.plot(w[sl], raw[i,sl], color="#999fa4", marker=".", ms=2, lw=1.1, label="Recorded")
                ax.plot(w[sl], clean[i,sl], color="#007f77", lw=1.6, label="Repaired")
                ax.scatter(w[j], raw[i,j], facecolors="white", edgecolors="#b44e29", s=27, zorder=3)
                ax.legend(loc="best", frameon=False, fontsize=7.5)
            elif key == "ridge":
                j = rec["col"]
                sl = slice(j-35,j+36)
                for k, color, style in ((-1,"#849cb4","--"), (1,"#bb783f",":"), (0,"#007f77","-")):
                    ax.plot(w[sl], clean[i+k,sl], color=color, ls=style, lw=1.4, label=f"{rec['time']+k*.5:g} s")
                ax.legend(frameon=False, fontsize=7.5, loc="best")
            else:
                left, right = rec["left"], rec["right"]
                pad = max(5, (right - left)//2)
                sl = slice(max(0,left-pad), min(len(w),right+pad))
                ax.plot(w[sl], raw[i,sl], color="#007f77", lw=1.4)
                ax.plot([w[left],w[right-1]], [65535,65535], lw=2.2, color="#b44e29")
                ax.set_ylim(top=69000)
            ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=17)
            ax.text(0, 1.02, f"Heat {h:02d}   |   {rec['time']:g} s", transform=ax.transAxes, fontsize=8, color="#476075")
            ax.set_xlabel("Wavelength (nm)")
            ax.ticklabel_format(useOffset=False)
            ax.xaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(labelsize=8, length=3)
    axes[0].set_ylabel("Intensity (W/cm²)")
    fig.canvas.draw()
    # Exports can be reproduced independently of the optional editorial QA tools.
    import os
    if os.environ.get("FIGURE_QA_SCRIPTS"):
        import sys
        sys.path.insert(0, os.environ["FIGURE_QA_SCRIPTS"])
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=ROOT / "results" / "examples_alignment.json")
    fig.savefig(ROOT / "figures" / "examples.pdf")
    fig.savefig(ROOT / "figures" / "examples.svg")
    fig.savefig(ROOT / "figures" / "examples.png", dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    local_examples()
