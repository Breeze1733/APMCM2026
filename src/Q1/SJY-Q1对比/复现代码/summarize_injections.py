"""Aggregate completed copies only, audit denominators, and render paired plots."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_injections import DETAIL, HERE, METHODS, REPS, SCENARIOS

FIG = HERE / "图"
TABLE = HERE / "注入统计"
ALL = [*METHODS, "B0"]
COLOR = {"本组":"#057479", "CYN":"#b35510", "HYX":"#5543a4", "B0":"#657486"}
SHAPE = {"本组":"o", "CYN":"s", "HYX":"^", "B0":"x"}
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                     "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,
                     "figure.dpi":100, "savefig.dpi":155})


def write(df, file):
    df.to_csv(TABLE/file, index=False, encoding="utf-8-sig",float_format="%.12g")


def save(fig, file):
    fig.savefig(FIG/file, bbox_inches="tight",facecolor="white")
    plt.close(fig)


def collect(from_tables=False):
    if from_tables:
        runs=pd.read_csv(TABLE/"360副本评分.csv")
        events=pd.read_csv(TABLE/"逐事件误差与坐标.csv.gz")
    else:
        paths = sorted(DETAIL.glob("h??_s??_r????????.csv"))
        if len(paths)!=360:
            raise ValueError(f"Expected 360 completed attempts, found {len(paths)}")
        runs = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        events = pd.concat([pd.read_csv(p.with_suffix(".events.csv")) for p in paths], ignore_index=True)
        curves=pd.concat([pd.read_csv(p) for p in sorted(DETAIL.glob("*.curves.csv"))],ignore_index=True)
        write(curves,"首炉注入案例.csv")
    names = ["heat","scenario","repeat","method"]
    assert len(runs)==1440 and not runs.duplicated(names).any()
    assert len(events)==43200 and not events.duplicated(names+["event"]).any()
    assert (events.groupby(names+["period"]).size()==10).all()
    assert set(runs["repeat"])==set(REPS) and set(runs.heat)==set(range(1,11))
    assert np.allclose(runs.set_index(names).mae.sort_index(),
                       events.groupby(names).event_mae.mean().sort_index(),equal_nan=True)
    valid=runs[runs.mae.notna()]
    assert (valid.tp<=valid.new).all() and (valid.tp<=valid.targets).all()
    missed=runs[runs.mae.isna()]
    if len(missed):
        assert missed.failure.notna().all()
    write(missed,"未完成副本.csv")
    # Equal number of events per period and of periods per repeat, verified above.
    group = ["heat","scenario","shape","amplitude","sign","method"]
    cell = runs.groupby(group,as_index=False).agg(mae=("mae","mean"), propagation=("propagation","mean"),
               tp=("tp","sum"),new=("new","sum"),targets=("targets","sum"),copies=("repeat","size"),
               completed=("mae","count"))
    assert (cell.copies==3).all() and len(cell)==480
    cell.loc[cell.completed<3,["mae","propagation","tp","new"]]=np.nan
    cell["precision"]=cell.tp/cell.new.replace(0,np.nan)
    cell["recall"]=cell.tp/cell.targets.replace(0,np.nan)
    cell.loc[cell.method=="B0",["precision","recall"]]=np.nan
    cell["off_target"]=cell.new-cell.tp
    cell["events"]=30*cell.completed
    cell["originally_marked"]=cell["shape"].map({"单点":1,"连续两帧":2,"块":33})*90-cell.targets
    byheat=cell.groupby(["heat","method"],as_index=False).agg(mae=("mae","mean"),
             propagation=("propagation","mean"),completed=("completed","sum"))
    byheat.loc[byheat.completed<36,["mae","propagation"]]=np.nan
    complete_heat=byheat.groupby("heat").mae.count().eq(len(ALL))
    byheat["common_complete"]=byheat.heat.isin(complete_heat[complete_heat].index)
    avg=byheat.groupby("method").agg(score=("mae","mean"),propagation=("propagation","mean"),
              complete_heats=("mae","count"), completed_copies=("completed","sum"),
              worst_heat_propagation=("propagation","max")).reindex(ALL)
    matched=byheat[byheat.common_complete].groupby("method")[["mae","propagation"]].mean()
    avg["matched_heats"]=int(complete_heat.sum())
    avg["matched_score"]=matched.mae
    avg["matched_propagation"]=matched.propagation
    avg.loc[avg.complete_heats!=10,["score","propagation"]]=np.nan
    avg["worst_propagation_heat"]=[int(byheat[byheat.method==m].nlargest(1,"propagation").heat.iloc[0]) for m in avg.index]
    avg["delta_vs_b0"]=avg.score-avg.at["B0","score"]
    macro=cell.groupby(["scenario","shape","amplitude","sign","method"],as_index=False).agg(
        mae=("mae","mean"), propagation=("propagation","mean"), precision=("precision","mean"),
        recall=("recall","mean"), valid_precision_heats=("precision","count"),
        valid_recall_heats=("recall","count"),valid_mae_heats=("mae","count"),hits=("tp","sum"),
        new_marks=("new","sum"),targets=("targets","sum"))
    # Partially fitted heats do not enter either numerator or denominator.
    keys=["scenario","method"]
    countable=cell[cell.completed==3].groupby(keys).targets.sum()
    macro["targets"]=[countable.loc[(r.scenario,r.method)] for r in macro.itertuples()]
    same=cell[cell.heat.isin(complete_heat[complete_heat].index)]
    byshape=same.groupby(["shape","method"],as_index=False).agg(
        mae=("mae","mean"),propagation=("propagation","mean"),recall=("recall","mean"),
        common_heats=("heat","nunique"))
    write(byshape,"共同完整炉_分形状.csv")
    if not from_tables:
        write(runs,"360副本评分.csv")
        write(events,"逐事件误差与坐标.csv.gz")
    write(cell,"逐炉分场景.csv")
    write(macro,"分场景汇总.csv")
    write(byheat,"逐炉均值.csv")
    write(avg.reset_index(),"主指标与传播.csv")
    return cell, byheat, avg, events


def paired(byheat, avg):
    wide=byheat.pivot(index="heat",columns="method",values="mae").sort_index()
    delta=.01*avg.at["B0","score"]
    fig, ax=plt.subplots(figsize=(9,3.5),layout="constrained")
    ax.axvspan(-delta,delta,color="#dbebec")
    ax.axvline(0,color="#456",lw=1)
    rows=[]
    for i,(a,b) in enumerate(combinations(METHODS,2)):
        dif=(wide[a]-wide[b]).to_numpy()
        obs=dif[np.isfinite(dif)]
        n=len(obs)
        sample=np.random.default_rng(261126).integers(0,n,size=(10000,n))
        lo,hi=np.quantile(obs[sample].mean(axis=1),[.00833,.99167])
        loo=(obs.sum()-obs)/(n-1)
        rows.append(dict(first=a,second=b,paired_heats=n,mean=obs.mean(),lo=lo,hi=hi,delta=delta,
                         leave_one_min=loo.min(),leave_one_max=loo.max(),
                         verdict=("十炉不齐，仅供描述" if n<10 else a+"占优" if hi < -delta else b+"占优" if lo > delta else
                                  "接近" if lo>=-delta and hi<=delta else "难区分"),
                         **{f"附件{j+1}":v for j,v in enumerate(dif)}))
        ax.scatter(dif,i+np.linspace(-.13,.13,10),s=22,color="#5d8d99",alpha=.75)
        ax.plot([lo,hi],[i,i],lw=3,color="#183c52",ls="-" if n==10 else "--")
        ax.scatter(obs.mean(),i,s=48,marker="D",color="#183c52")
    ax.set_yticks(range(3),[f"{r['first']} − {r['second']}\n{r['paired_heats']} 炉"+(" · 补充" if r['paired_heats']<10 else "") for r in rows])
    ax.invert_yaxis()
    ax.set(xlabel="同炉盲修复 MAE 差（计数）  ·  负值有利于前者",
           title=f"完整炉的配对差值与调整区间   |   阴影为 ±{delta:.2f} 计数")
    write(pd.DataFrame(rows),"配对区间.csv")
    save(fig,"01_逐炉配对差值.png")


def heatmaps(cell, events):
    labels=["单点\n15%","单点\n50%","两帧\n15%","两帧\n50%","块\n15%","块\n50%"]
    for metric,file in [("recall","02_增量召回热图.png"),("mae","03_盲修复热图.png")]:
        upper=100 if metric=="recall" else cell[cell.method!="B0"].mae.max()
        fig, axes=plt.subplots(2,3,figsize=(17,11),layout="constrained")
        for i,sgn in enumerate([1,-1]):
            for ax,m in zip(axes[i],METHODS):
                sub=cell[(cell.method==m)&(cell.sign==sgn)]
                values=sub.pivot(index="heat",columns="scenario",values=metric).to_numpy()
                den=sub.pivot(index="heat",columns="scenario",values="targets" if metric=="recall" else "events").to_numpy()
                if metric=="recall": values=values*100
                cmap=plt.get_cmap("Blues" if metric=="recall" else "YlOrBr").copy()
                cmap.set_bad("#d9dcdd")
                im=ax.imshow(values,aspect="auto",vmin=0,vmax=upper,cmap=cmap)
                for (r,c),v in np.ndenumerate(values):
                    label=(f"{v:.0f}" if np.isfinite(v) else "NA")+f"\nn={den[r,c]}"
                    ax.text(c,r,label,ha="center",va="center",fontsize=7,
                            color="white" if v>.63*upper else "#163043")
                ax.set(xticks=range(6),xticklabels=labels,yticks=range(10),yticklabels=range(1,11),
                       ylabel="附件号",title=f"{m}   |   {'正' if sgn>0 else '负'}向扰动")
        unit="增量召回率（%），n 为可检出注入点数" if metric=="recall" else "盲修复 MAE（计数），n 为事件数"
        fig.suptitle(unit)
        fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.65)
        save(fig,file)
    fig, axes=plt.subplots(2,3,figsize=(14,7),layout="constrained")
    for row,sgn in enumerate([1,-1]):
        for ax,m in zip(axes[row],METHODS):
            largest=cell[(cell.method==m)&(cell.sign==sgn)].nlargest(1,"mae").iloc[0]
            group=events[(events.heat==largest.heat)&(events.scenario==largest.scenario)]
            for method in ALL:
                vals=np.sort(group[group.method==method].event_mae.dropna())
                if vals.size:
                    ax.step(np.r_[0,vals],np.arange(len(vals)+1)/len(vals),where="post",lw=1.5,
                            label=f"{method} ({len(vals)})",color=COLOR[method])
            ax.set(title=f"{m} 最高误差格 · 炉{largest.heat} · {largest['shape']} {sgn*largest.amplitude:+.0%}",
                   xlabel="事件 MAE（计数）",ylabel="累计事件比例",ylim=(0,1.03))
            ax.legend(fontsize=7,ncol=2)
    save(fig,"04_高误差格累计分布.png")


def scatter(cell):
    frame=cell.groupby(["heat","shape","amplitude","method"],as_index=False).agg(
        mae=("mae","mean"),propagation=("propagation","mean"),directions=("mae","count"))
    frame=frame[frame.directions==2]
    fig,axes=plt.subplots(2,3,figsize=(14,7.4),layout="constrained")
    for i,amp in enumerate((.15,.50)):
        for ax,shape in zip(axes[i],("单点","连续两帧","块")):
            for m in ALL:
                sub=frame[(frame.method==m)&(frame.amplitude==amp)&(frame["shape"]==shape)]
                ax.scatter(sub.propagation,sub.mae,marker=SHAPE[m],color=COLOR[m],s=24,alpha=.5)
                ax.scatter(sub.propagation.mean(),sub.mae.mean(),marker=SHAPE[m],s=95,color=COLOR[m],label=f"{m} ({len(sub)})")
            ax.set_xscale("symlog",linthresh=.001)
            ax.set(title=f"{shape} · ±{amp:.0%}",xlabel="扰动传播（计数，对称对数轴）",ylabel="盲修复 MAE（计数）")
            ax.legend(ncol=2,fontsize=7)
    fig.suptitle("同炉正负方向等权，大点为有效炉中心，括号为炉数")
    save(fig,"05_修复与传播.png")


def local():
    fig,axes=plt.subplots(2,2,figsize=(12,6.4),layout="constrained",sharex="col")
    curves=pd.read_csv(TABLE/"首炉注入案例.csv")
    for i,(_,data) in enumerate(curves.groupby("scenario",sort=True)):
        a,b=axes[:,i]
        ref=data[data.method=="B0"]
        a.plot(ref.nm,ref.raw,color="black",label="原谱",lw=2.4)
        a.plot(ref.nm,ref.disturbed,color="#8b9299",label="受扰谱",linestyle=":",lw=2)
        x=ref.loc[ref.injected==1,"nm"]
        step=np.median(np.diff(ref.nm))
        for ax in (a,b): ax.axvspan(x.min()-step/2,x.max()+step/2,color="#eed5a1",alpha=.45)
        for m,ls in zip(METHODS,("--","-.",":")):
            v=data[data.method==m]
            a.plot(v.nm,v.output,ls,label=m,color=COLOR[m],lw=1.8)
            b.plot(v.nm,v.output-v.raw,ls,label=m,color=COLOR[m],lw=1.8)
        a.set(ylabel="光强（计数）",title=f"首炉 · 首个正向{ref['shape'].iloc[0]} · 原序号 {ref.seq.iloc[0]}")
        b.set(xlabel="波长（nm）",ylabel="输出 − 原谱（计数）")
        b.axhline(0,color="#678",lw=.5)
        a.legend(ncol=3,fontsize=8)
    save(fig,"06_首炉注入谱线与残差.png")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-tables",action="store_true",help="redraw using delivered CSVs")
    args=parser.parse_args()
    FIG.mkdir(exist_ok=True)
    TABLE.mkdir(exist_ok=True)
    cell,byheat,avg,events=collect(args.from_tables)
    paired(byheat,avg)
    heatmaps(cell,events)
    scatter(cell)
    local()
