"""Render ten surfaces and top views in physical coordinates from data/surfaceNN.npz.

python scripts/plot_spectra.py
python scripts/plot_spectra.py --heat 5 --output-dir path/to/figures
"""
import argparse
import csv
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.ticker import FixedLocator
import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[1]
Z_MAX = 6.5535  # Units of 10^4 W/cm^2
COLOR = plt.get_cmap("magma")
NORM = PowerNorm(0.60, 0, Z_MAX)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8,
                     "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.linewidth": .55, "xtick.major.width": .55, "ytick.major.width": .55,
                     "xtick.major.size": 2.4, "ytick.major.size": 2.4, "pdf.fonttype": 42,
                     "pdf.compression": 6, "svg.fonttype": "none", "savefig.dpi": 330})


def band_nodes(score, n_intervals, extra_index):
    """Keep physical node positions, uniform coverage, and each band's strongest feature."""
    edges = np.linspace(0, len(score)-1, n_intervals + 1).round().astype(int)
    winners = [lo + np.argmax(score[lo:hi+1]) for lo, hi in zip(edges, edges[1:])]
    return np.unique(np.r_[edges, winners, extra_index]).astype(int)


def plot_grid(z):
    peak_t, peak_w = np.unravel_index(np.argmax(z), z.shape)
    upper_w = np.quantile(z, .99, axis=0)
    prominence = upper_w - median_filter(upper_w, size=13, mode="nearest")
    t_ix = band_nodes(np.quantile(z, .99, axis=1), 75, peak_t)
    w_ix = band_nodes(prominence, 115, peak_w)
    return t_ix, w_ix


def interpolate_centres(t, w, z, n_w=2047):
    """Evaluate the bilinear surface at regular raster cell centres over the exact data domain."""
    nt = len(t)
    wave = w[0] + (w[-1]-w[0]) * ((np.arange(n_w) + .5) / n_w)
    time = t[0] + (t[-1]-t[0]) * ((np.arange(nt) + .5) / nt)
    j = np.searchsorted(w, wave) - 1
    i = np.searchsorted(t, time) - 1
    b = ((wave-w[j])/(w[j+1]-w[j])).astype("float32")
    a = ((time-t[i])/(t[i+1]-t[i])).astype("float32")[:, None]
    row_interp = z[:, j] * (1-b) + z[:, j+1] * b
    return row_interp[i] * (1-a) + row_interp[i+1] * a


def draw(source, heat, path, qa, extra_formats=False):
    with np.load(source) as d:
        t, w, z = d["t"], d["wavelength"], d["intensity"] / 1e4
        heat_id = str(d["heat_id"])
    if np.any(np.diff(t) <= 0) or np.any(np.diff(w) <= 0):
        raise ValueError(f"Nonmonotone coordinates: {source}")
    if not np.isfinite(z).all() or z.min() < 0 or z.max() > Z_MAX + 1e-6:
        raise ValueError(f"Observed range outside shared figure scale: {source}")
    it, iw = plot_grid(z)
    fig = plt.figure(figsize=(165/25.4, 76/25.4), facecolor="white")
    fig.text(.03,.942, f"Heat {heat:02d}   /   {heat_id}", fontsize=11, fontweight="bold", va="center")
    fig.text(.972,.942, "Height and colour   /   Intensity (10⁴ W/cm²)", fontsize=8.2, ha="right", va="center")
    fig.text(.03,.835, "a   Reconstructed surface", fontweight="bold", va="center")
    fig.text(.540,.835, "b   Time–wavelength map", fontweight="bold", va="center")
    ax = fig.add_axes([.010,.211,.440,.556], projection="3d")
    ax.set_box_aspect((1.60,1.02,.82), zoom=1.37)
    ax.set_proj_type("ortho")
    ax.view_init(elev=28, azim=-61)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("#d7dadd")
        axis._axinfo["grid"].update({"linewidth": .35, "color": "#d7dadd"})
        axis.line.set_color("#74818a")
    waves, times = np.meshgrid(w[iw],t[it])
    mesh = ax.plot_surface(waves, times, z[np.ix_(it,iw)], cmap=COLOR, norm=NORM,
                           rstride=1, cstride=1, linewidth=0, antialiased=False,
                           shade=False, rasterized=True)
    ax.set(xlim=(w[0],w[-1]),ylim=(0,t[-1]),zlim=(0,Z_MAX), xticks=[400,700,1000],
           zticks=[0,3,6])
    tick_step = 150 if t[-1] < 500 else 300
    ax.set_yticks(np.arange(0,t[-1]+1,tick_step))
    ax.tick_params(axis="both", labelsize=6.8, pad=0)
    fig.text(.157,.112,"Wavelength (nm)",rotation=-13,ha="center",va="center")
    ax.set_ylabel("Time (s)",labelpad=0)
    # Shared top header states the intensity unit for vertical height and both colour maps.
    ax2 = fig.add_axes([.540,.211,.354,.556])
    extent = (w[0],w[-1],t[0],t[-1])
    raster = interpolate_centres(t, w, z)
    im = ax2.imshow(raster, origin="lower", aspect="auto", extent=extent, cmap=COLOR, norm=NORM,
                    interpolation="hanning", interpolation_stage="data", resample=True, rasterized=True)
    ax2.set_xlim(w[0],w[-1])
    ax2.set_ylim(t[0],t[-1])
    ax2.set_xlabel("Wavelength (nm)", labelpad=2)
    ax2.set_ylabel("Time (s)", labelpad=2)
    ax2.set_xticks([400,600,800,1000])
    tick_step = 100 if t[-1] < 500 else 200
    ax2.set_yticks(np.arange(0, t[-1]+1, tick_step))
    cb_ax = fig.add_axes([.913,.211,.016,.556])
    colorbar = fig.colorbar(im, cax=cb_ax, ticks=FixedLocator([0,1,2,4,Z_MAX]))
    colorbar.set_ticklabels(["0","1","2","4","6.55"])
    colorbar.ax.tick_params(labelsize=6.5, pad=2, length=1.8)
    fig.text(.03,.026, f"{len(t):,} frames   ·   {len(w):,} wavelengths",fontsize=7, color="#38434d")
    fig.text(.972,.026, "Height is linear. Both panels share a power-law colour scale.",fontsize=7,
             color="#38434d", ha="right")
    if qa:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        qa.mkdir(parents=True, exist_ok=True)
        # These maps use different projections. Width/height comparisons between a 3D
        # box and a planar data rectangle are not meaningful; paired anchor texts align.
        require_matplotlib_panel_alignment(fig, axes=[ax,ax2], panel_ids=["a","b"], row_groups=[["a","b"]],
                                           exemptions=[dict(panels=["a","b"],checks=["panel-width"],
                                                           reason="The 3D projection and rectangular map use different widths.")],
                                           json_out=qa/f"heat{heat:02d}.alignment.json")
    fig.savefig(path, format="pdf", dpi=330)
    if extra_formats:
        fig.savefig(path.with_suffix(".svg"), format="svg", dpi=330)
        fig.savefig(path.with_suffix(".png"), format="png", dpi=600)
    plt.close(fig)
    return dict(heat=heat,heat_id=heat_id,time_nodes=len(it),wavelength_nodes=len(iw),
                raster_times=len(t),raster_wavelengths=raster.shape[1],minimum_wavelength=w[0],
                maximum_wavelength=w[-1],time_end=t[-1],z_min=0,z_max=65535,color_gamma=.60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heat",type=int,choices=range(1,11))
    parser.add_argument("--output-dir",type=Path,default=ROOT/"figures")
    parser.add_argument("--preview-raw",action="store_true",help="For layout tests outside the delivery folder.")
    parser.add_argument("--qa-dir",type=Path)
    parser.add_argument("--extra-formats",action="store_true",help="Also save editable SVG and high-resolution PNG.")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if args.preview_raw and out == (ROOT/"figures").resolve():
        parser.error("Use a separate output directory for raw-data previews")
    if args.qa_dir:
        skill = Path(os.environ.get("NATURE_FIGURE_SKILL", Path.home()/".agents/skills/nature-figure"))
        sys.path.insert(0,str(skill/"scripts"))
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    for i in ([args.heat] if args.heat else range(1,11)):
        src = ROOT/"data"/f"{'heat' if args.preview_raw else 'surface'}{i:02d}.npz"
        rows.append(draw(src,i,out/f"heat{i:02d}.pdf",args.qa_dir,args.extra_formats))
        print(f"Rendered {src.name}",flush=True)
    if not args.heat and not args.preview_raw:
        from pypdf import PdfWriter
        with PdfWriter() as combined:
            for i in range(1,11):
                combined.append(out/f"heat{i:02d}.pdf",outline_item=f"Heat {i:02d}  {rows[i-1]['heat_id']}")
            combined.write(ROOT/"十炉连续三维光谱图.pdf")
        with (ROOT/"results/figure_rendering.csv").open("w",newline="",encoding="utf-8-sig") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__":
    main()
