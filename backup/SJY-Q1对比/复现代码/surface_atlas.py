"""生成十炉对照图。优先复用本轮原谱重新拟合缓存；无缓存时按冻结源码重算。"""
import csv
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import PowerNorm
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


HERE = Path(__file__).resolve().parent
METHODS = ("本组", "CYN", "HYX")
KEYS = ("ours", "cyn", "hyx")
CLIP = 65535
EXCESS_COLOR = "#c4316c"


def source(h):
    cached = HERE.parent / "scratch" / "对比结果" / f"附件{h:02d}_原谱拟合.npz"
    if cached.is_file():
        with np.load(cached) as data:
            return data["seq"], data["wave"], [data[k] for k in KEYS]
    from model_adapters import load_heat, fit
    x, seq, wave = load_heat(h)
    return seq, wave, [fit(h, x, seq, wave, m)[0] for m in METHODS]


def common_mesh(wave, surfaces, segment):
    first, last = segment[0], segment[-1]
    lo_hi = [np.unravel_index(fn(y[first:last+1]), (last-first+1, y.shape[1]))
             for y in surfaces for fn in (np.argmin, np.argmax)]
    rows = np.unique(np.r_[np.linspace(first, last, min(65, len(segment)), dtype=int),
                           [first + idx[0] for idx in lo_hi]])
    peak_columns = np.flatnonzero(((wave >= 586) & (wave <= 591)) | ((wave >= 764) & (wave <= 772)))
    cols = np.unique(np.r_[np.linspace(0, len(wave)-1, 95, dtype=int),
                           peak_columns, [idx[1] for idx in lo_hi]])
    return rows, cols


def mark_excess(ax, y, time, wave, segment):
    # Each occupied time/wavelength tile contributes its highest true observed-grid node.
    points = []
    for block in np.array_split(segment, min(32, len(segment))):
        sub = y[block[0]:block[-1]+1]
        if sub.max() <= CLIP:
            continue
        for band in np.array_split(np.arange(len(wave)), 32):
            tile = sub[:, band[0]:band[-1]+1]
            i, j = np.unravel_index(np.argmax(tile), tile.shape)
            if tile[i, j] > CLIP:
                points.append((time[block[i]], wave[band[j]], tile[i, j]))
    if points:
        ax.scatter(*np.asarray(points).T, c=EXCESS_COLOR, s=5, depthshade=False, linewidths=0)


def draw(h, heat, seq, wave, surfaces, pdf, norm, cmap):
    time = .5*(seq - 1)
    start = {5: 753, 7: 1436}.get(h)
    segments = [np.arange(len(time))] if start is None else [np.flatnonzero(seq < start), np.flatnonzero(seq >= start)]
    meshes = [common_mesh(wave, surfaces, s) for s in segments]
    max_height = max(float(y.max()) for y in surfaces)
    zupper = np.ceil(max(max_height, 10000)/10000)*10000
    fig = plt.figure(figsize=(14.8, 5.6))
    results = []
    for k, (method, y) in enumerate(zip(METHODS, surfaces)):
        ax = fig.add_subplot(1, 3, k+1, projection="3d", computed_zorder=False)
        for segment, (rows, cols) in zip(segments, meshes):
            rounded = np.ix_(rows, cols)
            ts, ws = np.meshgrid(time[rows], wave[cols], indexing="ij")
            z = y[rounded]
            ax.plot_surface(ts, ws, z, rstride=1, cstride=1, cmap=cmap, norm=norm,
                            linewidth=0, antialiased=False, shade=False, rasterized=True, zorder=1)
            mark_excess(ax, y, time, wave, segment)
        ax.view_init(elev=25, azim=-53)
        ax.set_box_aspect((1.25, 1.1, .75))
        ax.set(xlim=(time[0], time[-1]), ylim=(wave[0], wave[-1]), zlim=(0,zupper),
               xlabel="时间（s）", ylabel="波长（nm）", zlabel="光强（计数）")
        ax.tick_params(labelsize=7, pad=0)
        ax.set_yticks([400, 600, 800, 1000])
        ax.set_zticks(np.linspace(0, zupper, 4))
        ax.set_zticklabels([f"{v/1000:.1f}k" for v in np.linspace(0,zupper,4)])
        ax.set_title(f"{method}   |   节点 {y.min():,.0f}–{y.max():,.0f}", fontsize=11, pad=-1)
        results.append(dict(attachment=h, heat=heat, method=method, segments=len(segments), min_counts=float(y.min()),
                            max_counts=float(y.max()), nodes_over_65535=int((y > CLIP).sum()),
                            finite_nodes=int(np.isfinite(y).sum())))
    fig.suptitle(f"附件 {h:02d}    {heat}   |   三套方案的原谱重建", x=.045, y=.97,
                 ha="left", fontsize=17, fontweight="bold")
    fig.text(.047, .885, f"{len(seq):,} 个时刻 × {len(wave):,} 个波长"
             + ("，单一连续段。" if start is None else f"，原序号 {start} 起另段，两段独立绘面。")
             + "  三图使用相同网格、视角、轴限及色标。", fontsize=10)
    fig.subplots_adjust(left=.024,right=.967,top=.81,bottom=.20,wspace=.015)
    barax = fig.add_axes([.285,.138,.43,.021])
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=barax, orientation="horizontal",
                       extend="max", ticks=[0,4000,16000,36000,65535])
    bar.ax.tick_params(labelsize=8)
    fig.text(.5, .038, "颜色表示光强（计数，平方根色阶）。玫红点标出超过 65,535 的重建节点，按时空小块各取最高点；高度保留原数值。",
             ha="center", fontsize=9)
    pdf.savefig(fig, dpi=145)
    plt.close(fig)
    return results


def main():
    (HERE / "图").mkdir(exist_ok=True)
    audit = HERE.parents[1] / "Q1/q1/results/data_audit.csv"
    with audit.open(encoding="utf-8-sig") as stream:
        heats = {int(row["attachment"]): row["heat"] for row in csv.DictReader(stream)}
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False,
                         "pdf.fonttype":42})
    cmap = plt.get_cmap("viridis").with_extremes(over=EXCESS_COLOR)
    norm = PowerNorm(.5, vmin=0, vmax=CLIP)
    rows = []
    path = HERE / "图" / "十炉三维光谱对照.pdf"
    with PdfPages(path) as pdf:
        for h in range(1, 11):
            seq, wave, surfaces = source(h)
            assert all(np.isfinite(y).all() and y.shape == (len(seq),len(wave)) for y in surfaces)
            rows.extend(draw(h, heats[h], seq, wave, surfaces, pdf, norm, cmap))
            del surfaces
    with (HERE / "三维光谱_节点范围.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
