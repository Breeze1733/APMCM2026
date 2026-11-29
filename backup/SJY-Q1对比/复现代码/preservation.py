"""Read-only Q1 comparison: verify input provenance, fit unperturbed spectra and score peaks.

Run with python -B preservation.py. To reuse the full-resolution baseline files from the
same run pass --cached. By default all ten fits are redone. No model parameters are tuned.
"""
import argparse
import hashlib
import os
from pathlib import Path

# Import numerical libraries only after fixing their common single-thread environment.
for setting in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "1"

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CACHE = OUT.parent / "scratch" / "对比结果"
FIG = OUT / "图"
SNAP = ROOT / "队伍仓库拉取记录/2026-11-26_main_0ff045f"
CYN = SNAP / "src/Q1/cynQ1"
OURS = ROOT / "Q1/q1"
METHODS = {"ours": "本组", "cyn": "CYN", "hyx": "HYX"}
COLORS = {"本组": "#0072B2", "CYN": "#D55E00", "HYX": "#008768"}
WINDOWS = {"Na": (585,594), "K1": (763,768), "K2": (768,773)}
LABELS = {"Na": "Na  585–594 nm", "K1":"K1  763–768 nm", "K2":"K2  768–773 nm"}


def get_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_tables():
    return {
        "ours": pd.read_csv(OURS / "results/data_audit.csv").set_index("attachment"),
        "cyn": pd.read_csv(CYN / "results/audit.csv").set_index("attachment"),
        "cyn_points": pd.read_csv(CYN / "results/modified_points.csv"),
        "counts": pd.read_csv(OUT.parent / "队内方案对比/逐炉计数.csv").set_index("attachment"),
    }


def input_audit(h, tables):
    ours, cyn = tables["ours"].loc[h], tables["cyn"].loc[h]
    source = ROOT / "2026 APMCM Problem B/Data" / cyn.original_file
    digest = get_sha(source)
    assert digest == get_sha(SNAP / "Data" / source.name) == ours.source_sha256 == cyn.xlsb_sha256
    return {"attachment": h, "heat": ours.heat, "workbook": source.name, "sha256": digest,
            "original_snapshot_and_two_audits_match": True}


def original_fit(h, cached):
    from model_adapters import load_heat, fit
    filename = CACHE / f"附件{h:02d}_原谱拟合.npz"
    if cached and filename.exists():
        with np.load(filename) as data:
            return {name: data[name] for name in data.files}
    x, seq, wave = load_heat(h)
    data = {"X":x,"seq":seq,"wave":wave}
    for key, name in METHODS.items():
        y, mask = fit(h,x,seq,wave,name)
        assert y.shape == x.shape == mask.shape and np.isfinite(y).all()
        data[key] = y
        data[key+"_mask"] = mask.astype(bool)
    temp = filename.with_name(filename.stem + f".{os.getpid()}.tmp.npz")
    np.savez(temp, **data)
    temp.replace(filename)
    return data


def check_baseline(h, data, audit, tables):
    x, seq, wave = (data[key] for key in ("X", "seq", "wave"))
    ours, cyn = tables["ours"].loc[h], tables["cyn"].loc[h]
    source_counts = tables["counts"].loc[h]
    assert x.shape == (ours.samples, 2047) and np.all(np.diff(wave)>0)
    np.testing.assert_array_equal(seq, np.arange(1,len(seq)+1))
    with np.load(OURS / f"results/surfaces/{audit['heat']}.npz") as archived:
        np.testing.assert_array_equal(seq, archived["sample_id"])
        np.testing.assert_array_equal(0.5*(seq-1), archived["time"])
        np.testing.assert_array_equal(wave, archived["wavelength"])
        own_dif = abs(data["ours"].astype(float) - archived["intensity"])
        archived_mask = (archived["flags"] & 1) != 0
        own_mask_diff = int(np.count_nonzero(archived_mask != data["ours_mask"]))
    pt = tables["cyn_points"].loc[lambda d: d.attachment.eq(h)]
    ii, jj = pt.source_sequence.to_numpy(dtype=int)-1, pt.channel_one_based.to_numpy(dtype=int)-1
    np.testing.assert_allclose(wave[jj], pt.wavelength_nm, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(x[ii,jj],pt.observed)
    published_mask = np.zeros_like(x,dtype=bool)
    published_mask[ii,jj] = True
    cyn_mask_diff = int(np.count_nonzero(published_mask != data["cyn_mask"]))
    cyn_delta = np.max(abs(data["cyn"][ii,jj]-pt.restored.to_numpy()),initial=0.)
    assert (x==65535).sum() == ours.cells_at_65535 == cyn.count_at_65535
    from model_adapters import reader, segment_ids
    raw = reader.parse_xlsb_heat(ROOT / "2026 APMCM Problem B/Data" / audit["workbook"])
    np.testing.assert_array_equal(raw.intensity,x)
    np.testing.assert_array_equal(raw.sequence,seq)
    np.testing.assert_array_equal(raw.wavelengths,wave)
    np.testing.assert_array_equal(raw.t_nominal,0.5*(seq-1))
    np.testing.assert_array_equal(raw.segment_id,segment_ids(h,seq))
    starts = seq[np.r_[True,np.diff(raw.segment_id)!=0]].astype(int).tolist()
    assert starts == {5:[1,753],7:[1,1436]}.get(h,[1])
    audit.update(rows=len(seq),channels=len(wave),first_sequence=seq[0],last_sequence=seq[-1],
                 segment_start_sequences="|".join(map(str,starts)),step_seconds=0.5,
                 valid_nodes=int(np.isfinite(x).sum()),saturation_count=int((x==65535).sum()),
                 ours_marked=int(data["ours_mask"].sum()),ours_archive_mask_disagreements=own_mask_diff,
                 ours_archive_max_abs_delta=float(own_dif.max()),
                 cyn_marked=int(data["cyn_mask"].sum()),cyn_archive_mask_disagreements=cyn_mask_diff,
                 cyn_report_points_max_abs_delta=float(cyn_delta),hyx_marked=int(data["hyx_mask"].sum()),
                 hyx_archive_marked=int(source_counts.hyx), hyx_archive_mark_count_delta=int(data["hyx_mask"].sum()-int(source_counts.hyx)))


def peak_stats(y, w):
    fraction = (w-w[0]) / (w[-1]-w[0])
    baseline = (1-fraction[None,:])*y[:,:1] + fraction[None,:]*y[:,-1:]
    height = np.maximum(y.astype(float)-baseline,0)
    apex = height.argmax(axis=1)
    return apex, height.max(axis=1), np.trapezoid(height,w,axis=1)


def original_rows(h, heat, data):
    x = data["X"]
    usable = np.isfinite(x) & (x < 65535)
    sat = x == 65535
    eps = 1e-8*max(1, np.abs(x.astype(float)).max())
    records = []
    for key,name in METHODS.items():
        y = data[key]
        delta = np.abs(y.astype(float)-x)
        nbad = int(np.sum(y[sat] < 65535-eps))
        records.append(dict(attachment=h,heat=heat,method=name,unsaturated_valid_count=int(usable.sum()),
                            original_change_mae=delta[usable].mean(),saturated_count=int(sat.sum()),
                            tolerance_counts=eps,lower_bound_violations=nbad,
                            violation_pct=100*nbad/sat.sum() if sat.any() else np.nan))
    return records


def peak_rows(h, heat, data):
    x, seq, wave = (data[key] for key in ("X","seq","wave"))
    tables = []
    first_k = None
    for tag,(lo,hi) in WINDOWS.items():
        win = (wave>lo if tag == "K2" else wave>=lo) & (wave<=hi)
        w = wave[win]
        r = x[:,win].astype(float)
        apex, height, area = peak_stats(r,w)
        keep = (np.isfinite(r).all(axis=1) & (r<65535).all(axis=1) & (apex>0)
                & (apex<r.shape[1]-1) & (area>0)
                & (height>5*np.median(np.abs(np.diff(r,axis=1)),axis=1)))
        if tag.startswith("K") and keep.any():
            candidate = (int(np.flatnonzero(keep)[0]),tag)
            first_k = min(candidate,first_k) if first_k else candidate
        for key,name in METHODS.items():
            apex_y, _, area_y = peak_stats(data[key][:,win],w)
            tables.append(pd.DataFrame(dict(attachment=h,heat=heat,peak=tag,method=name,
                                            source_sequence=seq[keep],reference_apex_nm=w[apex[keep]],
                                            output_apex_nm=w[apex_y[keep]],reference_area=area[keep],output_area=area_y[keep],
                                            apex_error_nm=abs(w[apex_y[keep]]-w[apex[keep]]),
                                            area_error_pct=100*abs(area_y[keep]/area[keep]-1))))
    return tables,first_k


def local_plot(data, example):
    k, tag = example
    lo, hi = WINDOWS[tag]
    w = data["wave"]
    show = (w>=761)&(w<=775)
    local = pd.DataFrame({"wave_nm":w[show],"original":data["X"][k,show]})
    fig, (top, bottom) = plt.subplots(2,1,figsize=(9,6),sharex=True, height_ratios=[2,1],layout="constrained")
    top.plot(w[show],local.original,color="black",lw=3,label="原谱",alpha=0.65)
    for (key,name),style in zip(METHODS.items(),["-","--",":"]):
        y = data[key][k,show].astype(float)
        local[name] = y
        local[name+"_residual"] = y-local.original
        top.plot(w[show],y,style,color=COLORS[name],lw=1.8,label=name)
        bottom.plot(w[show],local[name+"_residual"],style,color=COLORS[name],lw=1.8,label=name)
    for ax in (top,bottom):
        ax.axvspan(lo,hi,color="#cad3de",alpha=.28,zorder=-1)
        ax.grid(alpha=.23)
    top.legend(ncols=4)
    top.set_ylabel("光强（计数）")
    bottom.set_ylabel("输出 − 原谱（计数）")
    bottom.set_xlabel("波长（nm）")
    fig.suptitle(f"附件 1 · 首个合格钾峰帧    原序号 {data['seq'][k]}，{(data['seq'][k]-1)*0.5:g} s\n灰区为首先符合选帧规则的峰窗（{LABELS[tag]}）")
    fig.savefig(FIG/"首炉首个合格钾峰.png",dpi=160)
    plt.close(fig)
    local.insert(0,"source_sequence",int(data["seq"][k]))
    local.insert(0,"peak",tag)
    local.to_csv(OUT/"首个合格钾峰_谱线.csv",index=False,encoding="utf-8-sig")


def distribution(events):
    fig, axes = plt.subplots(2,3,figsize=(13,7),sharey=True,layout="constrained")
    for column, tag in enumerate(WINDOWS):
        peak = events.loc[events.peak.eq(tag)]
        n = int(peak.loc[peak.method.eq("本组")].shape[0])
        axes[0,column].set_title(f"{LABELS[tag]}\n{n:,} 个合格帧")
        for row,(field,label) in enumerate([("apex_error_nm","峰位绝对偏差（nm）"),("area_error_pct","峰区面积绝对相对偏差（%）")]):
            ax = axes[row,column]
            for (key,name),style,marker in zip(METHODS.items(),["-","--","-."],["o","x","v"]):
                a = np.sort(peak.loc[peak.method.eq(name),field].to_numpy())
                u,counts = np.unique(a,return_counts=True)
                p = 100*np.cumsum(counts)/len(a)
                max_x = peak[field].max()
                xmax = max(0.12,max_x*1.04)
                xplot, yplot = np.r_[u,xmax], np.r_[p,p[-1]]
                if u[0] > 0:
                    xplot, yplot = np.r_[0,xplot], np.r_[0,yplot]
                ax.step(xplot,yplot,where="post",ls=style,c=COLORS[name],lw=1.5)
                ax.scatter([0],[100*np.mean(a==0)],marker=marker,c=COLORS[name],s=30,zorder=4)
            if field == "area_error_pct":
                ax.set_xscale("symlog",linthresh=.1)
                ax.set_xlim(left=-.003,right=xmax)
            else:
                ax.set_xlim(-.04,xmax)
            ax.set_ylim(-3,105)
            ax.grid(alpha=.23)
            ax.set_xlabel(label)
            if column==0:
                ax.set_ylabel("累计帧占比（%）")
    fig.legend([Line2D([],[],ls=s,color=COLORS[n],marker=m) for n,s,m in zip(METHODS.values(),["-","--","-."],["o","x","v"])],
               list(METHODS.values()),ncol=3,loc="outside lower center")
    fig.suptitle("十炉合格帧的窄峰偏差分布\n曲线越靠左表示偏差越小；零偏差占比由横坐标 0 处的符号表示")
    fig.savefig(FIG/"合格峰偏差分布.png",dpi=165)
    plt.close(fig)


def main(cached):
    tables = load_tables()
    audits = [input_audit(h,tables) for h in range(1,11)]
    pd.DataFrame(audits).to_csv(OUT/"输入核验.csv",index=False,encoding="utf-8-sig")
    CACHE.mkdir(exist_ok=True,parents=True)
    FIG.mkdir(exist_ok=True)
    events, measurements = [], []
    for h, audit in enumerate(audits,1):
        data = original_fit(h,cached)
        check_baseline(h,data,audit,tables)
        measurements += original_rows(h,audit["heat"],data)
        event_frames,example = peak_rows(h,audit["heat"],data)
        events.extend(event_frames)
        if h==1:
            local_plot(data,example)
        print(h,audit["heat"],"ready",audit["ours_archive_max_abs_delta"],audit["cyn_report_points_max_abs_delta"],audit["hyx_archive_mark_count_delta"],flush=True)
    pd.DataFrame(audits).to_csv(OUT/"输入与原谱输出核验.csv",index=False,encoding="utf-8-sig")

    measure = pd.DataFrame(measurements)
    measure.to_csv(OUT/"原谱改动与顶格违例_逐炉.csv",index=False,encoding="utf-8-sig")
    summary = []
    for name,grp in measure.groupby("method",sort=False):
        worst = grp.loc[grp.original_change_mae.idxmax()]
        summary.append(dict(method=name,original_change_mae_heat_mean=grp.original_change_mae.mean(),
                            worst_original_change_attachment=worst.attachment,worst_original_change_mae=worst.original_change_mae,
                            violation_heat_mean_pct=grp.violation_pct.mean(),heats_with_saturation=grp.violation_pct.notna().sum(),
                            total_saturated_points=grp.saturated_count.sum(),total_violations=grp.lower_bound_violations.sum()))
    pd.DataFrame(summary).to_csv(OUT/"原谱改动与顶格违例_汇总.csv",index=False,encoding="utf-8-sig")
    frames = pd.concat(events,ignore_index=True)
    frames.to_csv(OUT/"峰偏差_逐帧.csv.gz",index=False,encoding="utf-8-sig",compression={"method":"gzip","mtime":0})
    by_heat = frames.groupby(["peak","attachment","heat","method"],as_index=False).agg(
        covered_frames=("source_sequence","size"),apex_median_nm=("apex_error_nm","median"),
        apex_p90_nm=("apex_error_nm",lambda s:s.quantile(.9)),area_median_pct=("area_error_pct","median"),
        area_p90_pct=("area_error_pct",lambda s:s.quantile(.9)))
    assert len(by_heat) == 10*3*3
    by_heat.to_csv(OUT/"峰偏差_逐炉.csv",index=False,encoding="utf-8-sig")
    agg = by_heat.groupby(["peak","method"],as_index=False).agg(
        covered_heats=("attachment","size"),covered_frames=("covered_frames","sum"),
        median_heat_apex_median_nm=("apex_median_nm","median"),median_heat_apex_p90_nm=("apex_p90_nm","median"),
        median_heat_area_median_pct=("area_median_pct","median"),median_heat_area_p90_pct=("area_p90_pct","median"))
    agg.to_csv(OUT/"峰偏差_汇总.csv",index=False,encoding="utf-8-sig")
    distribution(frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached",action="store_true",help="reuse same-run native fits")
    args = parser.parse_args()
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                         "axes.unicode_minus":False})
    with threadpool_limits(limits=1):
        main(args.cached)




