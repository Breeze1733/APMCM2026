"""Regenerate the Q0 half-second calibration tables and figures from the source workbooks."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from half_second_grid import export_mapping
from timebase_q0 import SEGMENT_FILE, export_segments


FIGURES = SEGMENT_FILE.parents[1] / "figures" / "half_second"
BLUE, ORANGE, GREY = "#166577", "#bd5b33", "#64748b"


def summarize(rows):
    records = []
    for (att, segment), g in rows.groupby(["attachment", "segment_id"], sort=True):
        ticks = g.tick.to_numpy()
        if ticks[0] != 0 or np.any(np.diff(ticks) < 1):
            raise ValueError(f"Invalid grid for attachment {att}, segment {segment}")
        slots = int(ticks[-1]) + 1
        empty = slots - len(g)
        assert empty == g.empty_slots_before.sum()
        displacement = np.abs(g.grid_seconds - g.q0_seconds)
        nominal, continuous, calibrated = g.iloc[-1][["nominal_segment_s", "q0_seconds", "grid_seconds"]]
        volume = g.cum_o2.iloc[-1] - g.cum_o2.iloc[0]
        records.append(dict(attachment=att, heat_no=g.heat_no.iloc[0], segment_id=segment,
                            observed_rows=len(g), grid_slots=slots, empty_slots=empty,
                            inferred_empty_pct=100 * empty / slots, nominal_s=nominal,
                            q0_continuous_s=continuous, calibrated_s=calibrated,
                            nominal_mean_flow_m3_s=volume / nominal, calibrated_mean_flow_m3_s=volume / calibrated,
                            p95_abs_shift_s=np.percentile(displacement, 95), max_abs_shift_s=displacement.max()))
    return pd.DataFrame(records)


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def overview(rows, summary):
    main = summary.loc[summary.segment_id == 0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")
    for h in main.itertuples():
        color = ORANGE if h.attachment == 5 else BLUE
        a.plot([h.nominal_s, h.calibrated_s], [h.attachment]*2, color=color, lw=2)
        a.scatter(h.nominal_s, h.attachment, facecolor="white", edgecolor=color, zorder=3)
        a.scatter(h.calibrated_s, h.attachment, color=color, zorder=3)
    a.set(yticks=main.attachment, ylabel="附件编号", xlabel="段内时长（s）",
          title="十炉主吹段时长")
    a.invert_yaxis()
    a.plot([], [], "o", markerfacecolor="white", markeredgecolor=BLUE, label="名义时长")
    a.plot([], [], "o", color=BLUE, label="半秒校准时长")
    a.legend(loc="upper left")
    error = np.sort(np.abs(rows.grid_seconds - rows.q0_seconds))
    b.plot(error, np.arange(1,len(error)+1)*100/len(error), color=BLUE, lw=2.5)
    pct = 100 * np.mean(error <= .5)
    b.vlines(.5, 0, pct, color=ORANGE, linestyles="--")
    b.scatter(.5, pct, color=ORANGE, zorder=3)
    b.annotate(f"{pct:.1f}% 的记录移动不超过 0.5 s", (.5,pct),
               xytext=(-5,-32), textcoords="offset points", ha="center", color=ORANGE)
    b.set(xlim=(0, max(error)*1.05), ylim=(0,103), xlabel="相对连续 Q0 时钟的绝对位移（s）",
          ylabel="累计记录占比（%）", title="全部 12 段的逐行时间位移")
    for ax in (a,b):
        ax.grid(alpha=.17)
    save(fig, "01_duration_and_shift.png")


def flow_panels(rows):
    fig, axes = plt.subplots(5, 2, figsize=(11, 11), sharex=True, sharey=True, layout="constrained")
    for ax, (att,g) in zip(axes.flat, rows[rows.segment_id == 0].groupby("attachment"), strict=True):
        for column, color, label in [("nominal_segment_s", ORANGE, "名义时间"),
                                     ("grid_seconds", BLUE, "半秒校准时间")]:
            t = g[column].to_numpy()
            x = np.arange(5., t[-1]-5.+1e-9, .5)
            rate = (np.interp(x+5, t, g.cum_o2) - np.interp(x-5, t, g.cum_o2))/10
            ax.plot(x, rate, color=color, lw=1.25, label=label)
        ax.set_title(f"附件 {att}　{g.heat_no.iloc[0]}", loc="left")
        ax.grid(alpha=.18)
    axes[0,0].legend(ncol=2, loc="upper right")
    fig.suptitle("十炉主吹段供氧流量", fontsize=17)
    fig.supylabel("10 s 窗平均流量（m³/s）")
    fig.supxlabel("段内时间（s）　·　两条曲线均由累计耗氧量线性插值后取 10 s 窗差分")
    save(fig, "02_main_blow_oxygen_flow.png")


def heat_five(rows):
    g = rows[(rows.attachment == 5) & (rows.segment_id == 0)]
    fig,(a,b) = plt.subplots(2,1,figsize=(10,6.4),layout="constrained",height_ratios=[2,1])
    a.vlines(g.grid_seconds, 0, g.empty_slots_before, color=BLUE, lw=.85)
    a.set(xlim=(0,g.grid_seconds.iloc[-1]), ylim=(0,None), xlabel="半秒校准时间（s）",
          ylabel="前方空格数", title="第 5 炉主吹段：空格在时间轴上的分布")
    peak = g.loc[g.empty_slots_before.idxmax()]
    center = int(peak.tick)
    left, right = max(0, center-int(peak.empty_slots_before)-8), min(center+10, int(g.tick.iloc[-1]))
    ticks = np.arange(left, right+1)
    used = np.isin(ticks, g.tick)
    for mask, color, label in [(~used,ORANGE,"推断空格"),(used,BLUE,"原始记录")]:
        b.scatter(ticks[mask]/2,np.zeros(mask.sum()),s=46,color=color,label=label)
    b.set(xlim=(left/2-.5,right/2+.5),ylim=(-.25,.4),yticks=[],xlabel="半秒校准时间（s）",
          title=f"局部放大：第 {int(peak.sequence)} 行之前连续 {int(peak.empty_slots_before)} 个空格")
    b.legend(ncol=2,loc="upper right")
    a.grid(axis="y",alpha=.2)
    save(fig, "03_heat05_empty_slots.png")


def main():
    export_segments()
    path = export_mapping()
    rows = pd.read_csv(path)
    summary = summarize(rows)
    summary.to_csv(path.with_name("q0_half_second_calibration_summary.csv"), index=False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei","Noto Sans CJK SC","SimHei","PingFang SC") if f in fonts), None)
    if font:
        plt.rcParams["font.family"] = font
    plt.rcParams.update({"axes.spines.right":False, "axes.spines.top":False,
                         "legend.frameon":False, "axes.unicode_minus":False})
    overview(rows,summary)
    flow_panels(rows)
    heat_five(rows)


if __name__ == "__main__":
    main()
