"""冻结方案在原始物理网格的留出检验。运行 python -B thinned_grid.py。"""
import argparse
import csv
import itertools
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parent / "scratch" / "对比结果" / "抽稀"
METHODS = ("B0", "本组", "CYN", "HYX")
DIRECTIONS = ("时间", "波长", "双轴")
FIELDS = ("attachment", "heat", "direction", "time_phase", "wave_phase", "method",
          "training_rows", "training_columns", "hidden_finite_unsaturated", "scored", "mae", "rmse", "status")


def write_csv(path, rows, fields):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def grids(h, seq, wave):
    segment_start = np.array([0] + ([np.searchsorted(seq, {5: 753, 7: 1436}[h])] if h in (5, 7) else []))
    segment_last = np.r_[segment_start[1:] - 1, len(seq)-1]
    for direction in DIRECTIONS:
        for tp, wp in itertools.product((0, 1) if direction != "波长" else (None,),
                                        (0, 1) if direction != "时间" else (None,)):
            rows = np.arange(len(seq))
            if tp is not None:
                rows = np.unique(np.r_[rows[tp::2], segment_start, segment_last])
            cols = np.arange(len(wave))
            if wp is not None:
                cols = np.unique(np.r_[cols[wp::2], 0, len(wave)-1])
            assert np.isin(np.r_[segment_start, segment_last], rows).all()
            assert cols[0] == 0 and cols[-1] == len(wave)-1
            yield direction, tp, wp, rows, cols


def score_heat(h, rerun=False):
    from model_adapters import load_heat, fit
    audit = read_csv(HERE.parents[1] / "Q1" / "q1" / "results" / "data_audit.csv")
    heat = next(row["heat"] for row in audit if int(row["attachment"]) == h)
    x, seq, wave = load_heat(h)
    x, seq, wave = np.asarray(x), np.asarray(seq), np.asarray(wave)
    assert x.shape == (len(seq), len(wave))
    eligible = np.isfinite(x) & (x < 65535)
    for i, (direction, tp, wp, rows, cols) in enumerate(grids(h, seq, wave)):
        phase_path = SCRATCH / f"h{h:02d}_p{i}.csv"
        if phase_path.exists() and not rerun:
            continue
        hidden = eligible.copy()
        index = np.ix_(rows, cols)
        hidden[index] = False
        reference = x[hidden].astype(np.float64)
        anchors = np.ascontiguousarray(x[index])
        assert reference.size == eligible.sum() - eligible[index].sum()
        assert len(reference) > 0
        records = []
        for method in METHODS:
            try:
                prediction, mask = fit(h, anchors, seq[rows], wave[cols], method,
                                       query_seq=seq, query_wave=wave)
                assert mask.shape == anchors.shape and prediction.shape == x.shape
                error = np.asarray(prediction[hidden], dtype=np.float64) - reference
                if not np.isfinite(error).all():
                    raise ValueError("隐藏点存在非有限预测")
                mae = float(np.abs(error).mean())
                rmse = float(np.sqrt(np.mean(np.square(error))))
                scored, status = error.size, "ok"
                del prediction, mask, error
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                mae, rmse, scored, status = "", "", 0, f"{type(exc).__name__}: {exc}"
            records.append(dict(attachment=h, heat=heat, direction=direction,
                                time_phase="" if tp is None else tp, wave_phase="" if wp is None else wp,
                                method=method, training_rows=len(rows), training_columns=len(cols),
                                hidden_finite_unsaturated=reference.size, scored=scored,
                                mae=mae, rmse=rmse, status=status))
        write_csv(phase_path, records, FIELDS)
        print(h, i, [r["status"] for r in records], flush=True)


def collect():
    records = [r for h in range(1, 11) for p in range(8)
               for r in read_csv(SCRATCH / f"h{h:02d}_p{p}.csv")]
    assert len(records) == 320
    write_csv(HERE / "抽稀_相位明细.csv", records, FIELDS)
    by_heat = []
    for (heat, direction, method), group in itertools.groupby(
            sorted(records, key=lambda r: (int(r["attachment"]), DIRECTIONS.index(r["direction"]), METHODS.index(r["method"]))),
            key=lambda r: (r["heat"], r["direction"], r["method"])):
        group = list(group)
        success = [r for r in group if r["status"] == "ok"]
        # Only a complete set of phases enters a heat's equal-weight comparison.
        complete = len(success) == len(group)
        by_heat.append(dict(attachment=int(group[0]["attachment"]), heat=heat, direction=direction,
                            method=method, phases=len(group), successful_phases=len(success),
                            hidden_observations=sum(int(r["hidden_finite_unsaturated"]) for r in group),
                            scored_observations=sum(int(r["scored"]) for r in group),
                            mae=np.mean([float(r["mae"]) for r in success]) if complete else "",
                            rmse=np.mean([float(r["rmse"]) for r in success]) if complete else ""))
    write_csv(HERE / "抽稀_逐炉.csv", by_heat, by_heat[0].keys())
    summary = []
    for direction, method in itertools.product(DIRECTIONS, METHODS):
        rows = [r for r in by_heat if r["direction"] == direction and r["method"] == method]
        valid = [r for r in rows if r["mae"] != ""]
        common = [r for r in valid if all(v["mae"] != "" for v in by_heat
                  if v["direction"] == direction and v["attachment"] == r["attachment"])]
        summary.append(dict(direction=direction, method=method, complete_heats=len(valid),
                            scored_observations=sum(r["scored_observations"] for r in rows),
                            mae=np.mean([r["mae"] for r in valid]) if valid else "",
                            rmse=np.mean([r["rmse"] for r in valid]) if valid else "",
                            paired_complete_heats=len(common),
                            paired_attachments=",".join(str(r["attachment"]) for r in common),
                            paired_mae=np.mean([r["mae"] for r in common]) if common else "",
                            paired_rmse=np.mean([r["rmse"] for r in common]) if common else ""))
    write_csv(HERE / "抽稀_汇总.csv", summary, summary[0].keys())
    plot(by_heat, summary)


def plot(by_heat, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, StrMethodFormatter
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False})
    colors = ["#838b96", "#187d73", "#2c68a5", "#bc5625"]
    offsets = [-.23, -.075, .075, .23]
    fig, axs = plt.subplots(1, 2, figsize=(11.7, 4.8))
    for ax, measure in zip(axs, ("mae", "rmse")):
        for i, direction in enumerate(DIRECTIONS):
            for h in range(1, 11):
                y = [next(r[measure] for r in by_heat if r["direction"] == direction and
                          r["attachment"] == h and r["method"] == m) for m in METHODS]
                y = np.array([v if v != "" else np.nan for v in y])
                pos = i + np.array(offsets) + (h - 5.5) * .003
                ax.plot(pos, y, color="#858c95", lw=.7, alpha=.35, zorder=1)
                ax.scatter(pos, y, c=colors, s=14, alpha=.65, zorder=2, linewidths=0)
            for j, m in enumerate(METHODS):
                val = next(r["paired_"+measure] for r in summary if r["direction"] == direction and r["method"] == m)
                if val != "":
                    ax.scatter(i + offsets[j], val, marker="D", s=42, color=colors[j],
                               edgecolors="white", linewidths=.7, zorder=3)
        ax.set(xticks=range(3), xticklabels=DIRECTIONS, xlim=(-.38, 2.38), ylabel="误差（计数，对数刻度）")
        ax.set_title(measure.upper(), loc="left", fontweight="bold")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([50, 100, 200, 500, 1000, 2000, 5000, 8000]))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e8ed", lw=.7)
    handles = [Line2D([], [], marker="o", color=c, lw=0, label=m) for c, m in zip(colors, METHODS)]
    fig.legend(handles=handles, ncol=4, loc="lower center", frameon=False, bbox_to_anchor=(.5, .005))
    fig.suptitle("抽稀网格重建的留出误差", x=.075, y=.99, ha="left", fontsize=17, fontweight="bold")
    fig.text(.075, .903, "细线连接同炉结果，缺相位的炉不绘该方法点；菱形按四法均有完整相位的共同炉等权平均。", fontsize=10)
    fig.subplots_adjust(left=.077, right=.98, top=.79, bottom=.18, wspace=.22)
    path = HERE / "图" / "抽稀留出误差.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heats", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    if not args.collect_only:
        for h in args.heats:
            score_heat(h, args.rerun)
    if args.collect_only or sorted(args.heats) == list(range(1, 11)):
        collect()
