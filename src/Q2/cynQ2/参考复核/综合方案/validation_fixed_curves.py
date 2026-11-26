"""Whole-heat prediction check of six preset oxygen-to-flue-gas alignments.

The integral rule transports a source perturbation through a fixed oxygen dose
and then adds a fixed instrumental delay. For constant flow this gives a+K/q.
A second operational definition fixes q from a 30 s interval ending 60 s
before each receiver time. Both are offline alignment diagnostics.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from lag import filtered, inverse_counter

LAWS={"zero":(0,0),"constant_38":(38,0),"constant_48":(48,0),
      "185.2_over_q":(0,185.2),"224_over_q":(0,224),
      "15.08_plus_91.22_over_q":(15.08,91.22)}


def frame_rows(f):
    t=f.t.to_numpy()
    o=f.oxygen.to_numpy()-f.oxygen.iloc[0]
    dq=filtered(f.q.to_numpy())
    stage=np.digitize(o,[1500,2300])
    local_q=(np.interp(t-60,t,o)-np.interp(t-90,t,o))/30
    clocks={}
    for name,(a,k) in LAWS.items():
        delayed=t-a
        clocks[("dose",name)]=inverse_counter(o,t,np.interp(delayed,t,o)-k) if k else delayed
        clocks[("plateau",name)]=t-a-k/np.where(local_q>0,local_q,np.nan) if k else delayed
    use=(t>=80)&(t<=t[-1]-80)&(o>=700)&(o<=3000)
    for source in clocks.values():
        # The 80 s margin is four standard deviations of the slowest centered filter.
        use &= np.isfinite(source)&(source>=80)&(source<=t[-1]-80)&(np.interp(source,t,o)>=700)
    base={"attachment":int(f.attachment.iloc[0]),"stage":stage[use],
          "co2":filtered(f.co2.to_numpy())[use],"co":filtered(f.co.to_numpy())[use]}
    for (method,name),source in clocks.items():
        base[method+"_"+name]=np.interp(source[use],t,dq)
    return pd.DataFrame(base)


def assess(data):
    rows=[]
    for cohort,block in [("all10",data),("without5",data[data.attachment!=5])]:
        for hold,test in block.groupby("attachment"):
            train=block[block.attachment!=hold]
            weight=(1/train.groupby("attachment").attachment.transform("size")).to_numpy()
            for gas in ("co2","co"):
                y=train[gas].to_numpy()
                truth=test[gas].to_numpy()
                null=np.mean(truth**2)
                for method in ("dose","plateau"):
                    for name in LAWS:
                        feature=method+"_"+name
                        x=train[feature].to_numpy()
                        pred=np.zeros(len(test))
                        for stage in (0,1,2):
                            ti=train.stage.to_numpy()==stage
                            hi=test.stage.to_numpy()==stage
                            denom=np.sum(weight[ti]*x[ti]**2)
                            if denom>0:
                                beta=np.sum(weight[ti]*x[ti]*y[ti])/denom
                                pred[hi]=beta*test.loc[hi,feature]
                        mse=np.mean((truth-pred)**2)
                        rows.append(dict(cohort=cohort,clock=method,gas=gas,formula=name,holdout=hold,
                                         n=len(test),mse=mse,null_mse=null,relative_mse_gain=1-mse/null))
    return pd.DataFrame(rows)


def main():
    f=pd.read_csv(ROOT/"results/signals/series.csv")
    data=pd.concat([frame_rows(g) for _,g in f[f.segment==1].groupby("attachment")],ignore_index=True)
    folds=assess(data)
    folds.to_csv(HERE/"validation_fixed_curves_by_heat.csv",index=False)
    key=["cohort","clock","gas","formula"]
    summary=folds.groupby(key).agg(n_heats=("holdout","nunique"),samples=("n","sum"),
             mean_relative_gain_pct=("relative_mse_gain",lambda v:100*v.mean()),
             improved_heats=("relative_mse_gain",lambda v:(v>0).sum()),
             mean_mse=("mse","mean"),mean_null_mse=("null_mse","mean")).reset_index()
    summary.to_csv(HERE/"validation_fixed_curves_summary.csv",index=False)
    print(summary[summary.cohort.eq("all10")].pivot(index="formula",columns=["clock","gas"],values="mean_relative_gain_pct").round(3))
    print(data.groupby("attachment").size().to_dict())


if __name__=="__main__":
    main()
