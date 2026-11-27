"""Independently check every manifest event against the original measurements."""
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations

HERE=Path(__file__).resolve().parent
TABLE=HERE/"注入统计"


def main():
    from model_adapters import load_heat
    frame=pd.read_csv(TABLE/"逐事件误差与坐标.csv.gz")
    key=["heat","scenario","repeat","period","event"]
    for attr in ("seq_start","nm_start","row0","col0","rows","cols"):
        assert frame.groupby(key)[attr].nunique().eq(1).all()
    control=frame[frame.method=="B0"]
    assert len(control)==10800
    audits=[]
    for h,data in control.groupby("heat"):
        x,seq,wave=load_heat(h)
        cuts=[0,len(seq)]
        if h in (5,7): cuts.insert(1,np.where(seq=={5:753,7:1436}[h])[0][0])
        phases=np.array_split(np.arange(len(seq)),3)
        lag=[]
        total=0
        for _,case in data.groupby(["scenario","repeat"]):
            assert len(case)==30
            boxes=[]
            for event in case.itertuples():
                i,j=event.row0,event.col0
                r,c=i+event.rows,j+event.cols
                assert len([1 for a,b in zip(cuts,cuts[1:]) if a+3<=i and r<=b-3])==1
                assert 5<=j<c<=len(wave)-5
                assert phases[event.period-1][0]<=i<r<=phases[event.period-1][-1]+1
                assert seq[i]==event.seq_start and np.isclose(wave[j],event.nm_start,rtol=0,atol=1e-9)
                ring=x[i-1:r+1,j-1:c+1]
                assert np.isfinite(ring).all() and (ring<65535).all()
                raw=x[i:r,j:c]
                assert (np.rint(.5*raw)>=1).all() and (np.rint(1.5*raw)<=65534).all()
                expected=np.abs(np.rint((1+event.sign*event.amplitude)*raw)-raw).mean()
                lag.append(abs(event.event_mae-expected))
                total+=raw.size
                boxes.append((i-3,r+3,j-5,c+5))
            for (i,r,j,c),(k,s,l,d) in combinations(boxes,2):
                assert r<=k or s<=i or c<=l or d<=j
        assert max(lag)<1e-6 and len(data)==1080 and total==12960
        audits.append(dict(heat=h,scenarios=data.scenario.nunique(),copies=len(data)//30,
                           events=len(data),injected_points=total,all_geometry_checks_pass=True,
                           max_abs_difference_recomputed_B0=max(lag)))
    pd.DataFrame(audits).to_csv(TABLE/"抽样与基线独立复核.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":
    main()
