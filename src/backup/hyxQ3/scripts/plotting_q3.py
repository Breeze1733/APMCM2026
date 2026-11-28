import sys
sys.dont_write_bytecode = True

import os
from pathlib import Path
os.environ["MPLCONFIGDIR"]=str(Path(__file__).resolve().parents[4]/".cache/q3-hyx/mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from data_bridge_q3 import CACHE,RESULTS,FIGURES,IDS
from models_q3 import A_MAIN,A_BASE,A_BLEND,B_O2,B_BASE,B_MAIN,MOE

BLUE="#246784"; RED="#b55435"; GREEN="#298169"; GRAY="#707985"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
    "axes.spines.right":False,"axes.labelcolor":"#263842","axes.titlelocation":"left",
    "axes.titleweight":"bold","figure.facecolor":"white","savefig.facecolor":"white"})


def figure(title,rows=1,cols=2,size=(12,4.8)):
    fig,ax=plt.subplots(rows,cols,figsize=size,layout="constrained",squeeze=False)
    fig.suptitle(title,fontsize=15,fontweight="bold")
    return fig,ax.ravel()


def save(fig,name):
    fig.savefig(FIGURES/(name+".png"),dpi=300)
    plt.close(fig)


def load(name):
    return pd.read_csv(RESULTS/("q3_"+name+".csv"))


def run():
    FIGURES.mkdir(parents=True,exist_ok=True)
    tr={h:dict(np.load(CACHE/f"trace_{h:02d}.npz")) for h in IDS}
    comp=load("complementarity_metrics");single=load("single_heat_transfer_matrix")
    comb=load("combination_strategies");per=load("loho_per_heat");s=load("loho_summary")
    p=load("probe_downsampling");abl=load("ablations_and_sensitivities")
    fig,ax=figure("Flame and analyzer signals on the detector clock",2,2,(12,7.3))
    z=tr[6]["mechanism"]
    def standard(x):return (x-np.nanmean(x))/np.nanstd(x)
    for g,gas in enumerate(("CO2","CO")):
        ax[g].plot(z[:,0],standard(z[:,1]),color=GRAY,lw=.8,label="Flame at receipt")
        ax[g].plot(z[:,0],standard(z[:,5]),color=RED,lw=1,label="Flame at inverse source")
        ax[g].plot(z[:,0],standard(z[:,7+g]),color=BLUE,lw=1,label=f"Q2 {gas} spline")
        ax[g].set(title=f"Heat 6 · {gas}",xlabel="Detector time (s)",ylabel="Within-trace z-score")
        ax[g].legend(fontsize=8,ncol=1)
        sub=comp[(comp.gas==gas)&(comp.summary=="log_energy")]
        for color,mode in zip([GRAY,GREEN,RED],["unaligned","constant","integral"]):
            rr=sub[sub.alignment==mode]
            ax[g+2].plot(rr.heat,rr.detrended_r,"o-",color=color,label=mode)
        ax[g+2].set(xticks=IDS,xlabel="Held-out attachment",ylabel="Oxygen-detrended correlation",
                    title=f"Observed {gas} · log integrated energy")
        ax[g+2].axhline(0,color="#bbb",lw=.8);ax[g+2].legend(ncol=3,fontsize=8)
    save(fig,"fig_q3_01_complementarity_alignment")

    fig,ax=figure("Optical domain shift and single-heat transfer",1,3,(14.8,4.8))
    centers=[np.median(tr[h]["base"][:,22]) for h in IDS]
    floors=[np.median(tr[h]["base"][:,28]) for h in IDS]
    points=ax[0].scatter(IDS,centers,c=floors,cmap="viridis",s=48)
    ax[0].scatter([6],[centers[5]],facecolors="none",edgecolors="black",s=110)
    ax[0].set(xticks=IDS,xlabel="Attachment",ylabel="Median centroid (nm)",title="Native optical signatures")
    fig.colorbar(points,ax=ax[0],shrink=.75,label="Median UV floor (counts)")
    for j,gas in enumerate(("CO2","CO"),1):
        matrix=single.query("kind=='cell' and model=='HGB' and gas==@gas").pivot(index="source_heat",columns="heat",values="rmse")
        im=ax[j].imshow(matrix,cmap="cividis",aspect="equal")
        ax[j].set(xticks=range(10),xticklabels=IDS,yticks=range(10),yticklabels=IDS,
                  xlabel="Destination heat",ylabel="Source heat",title=f"{gas} transfer RMSE")
        ax[j].plot(range(10),range(10),"s",mfc="none",mec="white",ms=9,lw=.8)
        fig.colorbar(im,ax=ax[j],shrink=.75,label="m³/s")
    save(fig,"fig_q3_02_domain_shift_and_transfer_10x10")

    fig,ax=figure("Real-time flow estimates across ten held-out heats",2,5,(18,7))
    for h,a in zip(IDS,ax):
        z=tr[h];t=z["physical"];n=len(t);ok=z["mask"]
        edges=np.r_[t[0],.5*(t[:-1]+t[1:]),t[-1]]
        changes=np.diff(np.r_[False,~ok,False].astype(int))
        for start,end in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
            a.axvspan(edges[start],edges[end],color="#d6dade",lw=0)
        for j,color in [(0,RED),(1,BLUE)]:
            gas=["CO₂","CO"][j]
            a.plot(t,z["target"][:,j],lw=1.25,color=color,alpha=.55,label=gas+" target")
            a.plot(t,z[A_MAIN][:n,j],lw=.85,ls="--",color=color,label=gas+" flame")
            a.plot(t,z["B+C"][:n,j],lw=.8,color=color,label=gas+" B+C")
        a.set(title=f"Attachment {h}",xlabel="Source time (s)",ylabel="Flow (m³/s)")
    fig.legend(*ax[0].get_legend_handles_labels(),loc="outside lower center",ncol=6)
    save(fig,"fig_q3_03_all10_realtime_predictions")

    fig,ax=figure("Model combination and optical expert disagreement",2,2,(13,8))
    names=["Single_heat_off_diagonal_mean",A_MAIN,"Administrative","Cross_group","Unweighted",MOE,"posthoc_explanatory_only"]
    labels=["Single","Pooled","Admin.","Cross-group","Mean","Hierarchy","Optical*"]
    for g,gas in enumerate(("CO2","CO")):
        av=comb[comb.gas==gas].groupby("model").rmse.mean()
        ax[0].bar(np.arange(len(names))+.36*g,[av[k] for k in names],width=.34,label=gas,color=[RED,BLUE][g])
    ax[0].set(xticks=np.arange(len(names))+.18,xticklabels=labels,title="Ten-heat macro RMSE · *post hoc",ylabel="RMSE (m³/s)")
    ax[0].tick_params(axis="x",labelrotation=15);ax[0].legend()
    one=comb[(comb.heat==6)&(comb.gas=="CO")].set_index("model")
    ax[1].barh(labels,[one.loc[k,"rmse"] for k in names],color=BLUE)
    ax[1].set(title="Attachment 6 · cross-regime CO error",xlabel="RMSE (m³/s)")
    z=tr[6];tt=np.arange(len(z["neff"]))/2
    ax[2].stackplot(tt,z["weights"][:,1,:].T,labels=z["experts"],colors=plt.cm.Set3.colors)
    ax[2].set(xlabel="Nominal receipt time (s)",ylabel="Expert weight",title="Attachment 6 · causal CO gate")
    twin=ax[2].twinx();twin.plot(tt,z["neff"][:,1],color="black",lw=1);twin.set_ylabel("Effective experts")
    ax[2].legend(loc="lower center",ncol=5,title="Training heat",fontsize=7)
    for gas,color in [("CO2",RED),("CO",BLUE)]:
        r=comb[(comb.model==MOE)&(comb.gas==gas)]
        ax[3].plot(r.heat,r.spread_error_spearman,"o-",color=color,label=gas)
    ax[3].axhline(0,color=GRAY,lw=1);ax[3].set(xticks=IDS,xlabel="Attachment",ylabel="Spearman correlation",
        title="Expert spread versus absolute forecast error");ax[3].legend()
    save(fig,"fig_q3_04_combination_strategies_and_moe")

    fig,ax=figure("Spectral contribution and intermittent probe reads",2,2,(12,7.8))
    models=[A_BASE,A_MAIN,A_BLEND,B_O2,B_BASE,B_MAIN,"A+C","MoE+C","B+C"]
    for j,gas in enumerate(("CO2","CO")):
        table=s[(s.gas==gas)&(s.cohort=="all_10_heats")].set_index("model")
        ax[j].bar(range(len(models)),[table.loc[k,"macro_rmse"] for k in models],color=[BLUE]*3+[GREEN]*3+[RED]*3)
        ax[j].set(xticks=range(len(models)),xticklabels=["Ridge","HGB","Blend","O₂","Additive","Staged","A+C","MoE+C","B+C"],
                  title=f"{gas} · equal-heat comparison",ylabel="Macro RMSE (m³/s)")
        ss=p[(p.aggregation=="ten_heat_macro")&(p.gas==gas)&(p["mode"]=="B+C")&(~p.shutoff)&np.isfinite(p.period)]
        for role,color in [("observer",RED),("same_persistence",GRAY),("full_persistence",BLUE),("no_probe_soft",GREEN)]:
            rr=ss[ss.model==role].sort_values("fraction")
            ax[2+j].plot(rr.fraction*100,rr.rmse,"o-",label="B+C" if role=="observer" else role.replace("_"," "),color=color)
        for mode,style in [("A+C","s--"),("MoE+C","^--")]:
            rr=p[(p.aggregation=="ten_heat_macro")&(p.gas==gas)&(p["mode"]==mode)&(p.model=="observer")&
                 (~p.shutoff)&np.isfinite(p.period)].sort_values("fraction")
            ax[2+j].plot(rr.fraction*100,rr.rmse,style,label=mode)
        ax[2+j].set(xscale="log",xlabel="Realized reads (% of received rows)",ylabel="Macro RMSE (m³/s)",
                    title=f"{gas} · mean over distinct schedule phases");ax[2+j].legend(fontsize=8)
    save(fig,"fig_q3_05_ablation_and_probe_life")

    fig,ax=figure("Paired forecast errors, tail support and target sensitivity",3,2,(13,11))
    main=per[per.segment==0]
    for j,gas in enumerate(("CO2","CO")):
        g=main[main.gas==gas].pivot(index="heat",columns="model",values="rmse")
        for first,last,color in [(B_O2,B_MAIN,GREEN),(B_MAIN,"B+C",RED),(A_MAIN,A_BLEND,BLUE)]:
            lab={(B_O2,B_MAIN):"Staged − oxygen",(B_MAIN,"B+C"):"Observer − staged",(A_MAIN,A_BLEND):"Blend − HGB"}
            ax[j].plot(g.index,g[last]-g[first],"o-",label=lab[first,last],color=color)
        ax[j].axhline(0,color=GRAY,lw=.8);ax[j].set(xticks=IDS,xlabel="Held-out attachment",ylabel="Δ RMSE (m³/s)",title=gas)
        ax[j].legend(fontsize=8)
    diag=per[(per.model==A_MAIN)&(per.gas=="CO")&per.heat.isin([1,5,6,7])]
    labs=[f"{r.heat} / {r.segment}" for r in diag.itertuples()]
    ax[2].barh(labs,diag.supported/diag.source,color=BLUE)
    for i,r in enumerate(diag.itertuples()):
        ax[2].text(.02,i,f"{r.supported}/{r.source}",va="center",color="black",bbox=dict(fc="white",alpha=.85,ec="none"))
    ax[2].set(xlabel="Supported fraction",ylabel="Attachment / segment",title="Difficult heats and stop tails",xlim=(0,1))
    ss=abl[(abl.experiment=="target")&(abl.model==A_MAIN)]
    for j,gas in enumerate(("CO2","CO")):
        grp=ss[ss.gas==gas].groupby(["sensitivity","target"]).rmse.mean()
        names=["steady","spline","hold","half_step"]
        ax[3].bar(np.arange(4)+.35*j,[grp[n,n]-grp[n,"integral"] for n in names],width=.34,color=[RED,BLUE][j],label=gas)
    ax[3].set(xticks=np.arange(4)+.175,xticklabels=["Steady","Spline","Hold","Half-step"],
              title="HGB on paired target support",ylabel="Δ macro RMSE (m³/s)")
    ax[3].axhline(0,color=GRAY,lw=.8);ax[3].legend()
    for a,h in zip(ax[4:],(5,7)):
        z=tr[h];t=z["grid_seconds1"];idx=z["rows1"];y=z["target1"]
        for j,color in enumerate((RED,BLUE)):
            gas=["CO₂","CO"][j]
            a.plot(t,z["gas"][idx,j],color=color,lw=1.1,marker=".",ms=3,label=gas+" observed at receipt")
            if np.isfinite(y[:,j]).any():
                a.plot(t,y[:,j],color=color,lw=1.7,ls="--",label=gas+" aligned target")
        a.set(xlabel="Segment-local time (s)",ylabel="Flow (m³/s)",
              title=f"Attachment {h} tail · {np.isfinite(y[:,0]).sum()} of {len(t)} supported")
        a.legend(ncol=2,fontsize=8)
    save(fig,"fig_q3_06_error_diagnostics_and_sensitivity")

    fig,ax=figure("Spectral and oxygen contributions across the blow",1,2,(13,7))
    importance=load("feature_importance").query("aggregation == 'ten_heat_macro'")
    phases=load("phase_diagnostics").query("aggregation == 'ten_heat_macro'")
    gases=("CO2","CO")
    pairs=[(m,g) for m in (A_MAIN,B_MAIN) for g in gases]
    left=importance.pivot(index="family",columns=["model","gas"],values="delta_rmse")[pairs]
    phase_order=["Early_Ignition","Main_Decarb","Late_EndBlow"]
    pairs=[(m,g) for m in (A_MAIN,MOE,B_MAIN,"A+C","MoE+C","B+C") for g in gases]
    right=phases.pivot(index=["model","gas"],columns="phase",values="rmse").reindex(pairs)[phase_order]
    labels={A_MAIN:"Flame HGB",B_MAIN:"Staged ridge",MOE:"Hierarchy"}
    for a,matrix,title,cmap in [(ax[0],left,"A   Block permutation ΔRMSE","PuOr_r"),
                                (ax[1],right,"B   Phase-specific RMSE","Blues")]:
        values=matrix.to_numpy()
        bound=np.abs(values).max()
        norm=Normalize(-bound,bound) if a is ax[0] else Normalize(0,bound)
        im=a.imshow(values,aspect="auto",cmap=cmap,norm=norm)
        for (i,j),value in np.ndenumerate(values):
            rgb=im.cmap(norm(value))[:3]
            ink="black" if np.dot(rgb,[.2126,.7152,.0722])>.5 else "white"
            a.text(j,i,f"{value:.2f}",ha="center",va="center",color=ink)
        a.set_title(title)
        fig.colorbar(im,ax=a,orientation="horizontal",shrink=.75,pad=.05,label="m³/s")
    ax[0].set(xticks=range(4),xticklabels=["Flame\nCO₂","Flame\nCO","Staged\nCO₂","Staged\nCO"],
              yticks=range(len(left)),yticklabels=[s.replace("_"," ") for s in left.index])
    ax[1].set(xticks=range(3),xticklabels=["Early","Main","Late"],yticks=range(len(right)),
              yticklabels=[f"{labels.get(m,m)} · {g}" for m,g in right.index])
    save(fig,"fig_q3_07_importance_and_phases")


if __name__=="__main__":
    run()
