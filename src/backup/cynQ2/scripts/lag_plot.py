"""Draw calibration events and paired whole-heat validation directly from CSV."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lag import OUT, primary_markers


def main():
    m = primary_markers(pd.read_csv(OUT/"onset_markers.csv"))
    f = pd.read_csv(OUT/"onset_loho.csv")
    f = f[(f.threshold==1)&(f.persistence_s==3)&(~f.raw)&(f.cohort=="all")]
    fig,ax = plt.subplots(2,2,figsize=(8.8,5.8),layout="constrained",
                          gridspec_kw={"height_ratios": [1.2,1]})
    for col,(gas,label) in enumerate((("co2",r"$\mathrm{CO_2}$"),("co","CO"))):
        one = m[m.gas==gas]
        p=ax[0,col]
        d=one.oxygen_to_marker_m3.median()
        q=np.linspace(2.1,6.8,150)
        p.plot(q,d/q,c="#275D7F",lw=1.65,label="Constant-flow scenario")
        for mask, color, mark, key in ((one.attachment!=5,"#24363D","o","Other heats"),
                                       (one.attachment==5,"#C55C2C","D","Heat 5")):
            p.scatter(one.loc[mask,"average_q_to_marker"],one.loc[mask,"observed_marker_s"],
                      s=30,marker=mark,c=color,edgecolor="white",lw=.6,zorder=3,label=key)
        p.set_title(label,loc="left",fontweight="bold")
        p.set_xlabel(r"Mean oxygen flow to marker ($\mathrm{m^3/s}$)")
        p.set_ylabel("Observed marker time (s)")
        p.set_xlim(1.9,7.0)
        p.grid(axis="y",alpha=.17)
        if col==0:
            p.legend(frameon=False,fontsize=8,loc="upper right")
        p=ax[1,col]
        group=f[f.gas==gas].sort_values("attachment")
        nums=group.attachment.to_numpy()
        p.bar(nums-.18,group.ae_dose_s,.35,color="#275D7F",label="Consumed-oxygen model")
        p.bar(nums+.18,group.ae_constant_s,.35,color="#B1B6B1",label="Constant-time model")
        p.set_xticks(nums)
        p.set_xlabel("Held-out heat (attachment number)")
        p.set_ylabel("Absolute error (s)")
        p.set_ylim(0,max(group.ae_constant_s.max(),group.ae_dose_s.max())*1.12)
        p.grid(axis="y",alpha=.17)
        if col==0:
            p.legend(frameon=False,fontsize=8,loc="upper right")
    for p in ax.ravel():
        p.spines[["top","right"]].set_visible(False)
        p.tick_params(labelsize=8)
    fig.savefig(OUT/"lag_evidence.pdf",bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
