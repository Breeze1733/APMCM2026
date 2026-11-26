from pathlib import Path
import numpy as np, pandas as pd
from argparse import ArgumentParser
import shutil, subprocess, tempfile, sys
base=Path(__file__).resolve().parent
def audit(x):
    rows=[]; counts=[]
    for h,o in x.items():
        t=np.arange(len(o))*.5
        dv=np.diff(o); ir=(o[1:]>=700)&(o[1:]<2800)&(dv>0)
        m=np.rint(dv[ir]/4.74); ok=abs(dv[ir]/4.74-m)<=.05*m
        first,last=np.interp([700.,2700.],o,t)
        rows.append(dict(heat=h,n_main_frames=len(o),nominal_main_s=t[-1],s_700_to_2700=last-first,
            positive_changes_700_to_2800=ir.sum(),within_five_percent=ok.sum(),one=(m==1).sum(),
            two=(m==2).sum(),three=(m==3).sum(),four_plus=(m>=4).sum(),maximum=int(m.max())))
        mid=(o[1:]+o[:-1])/2
        for width in (10,25,50,100):
            field={}
            for c in range(int(np.floor(mid.min()/width)),round(mid.max()/width)+3):
                vv=[]
                for other,peer in x.items():
                    if other==h: continue
                    delta=np.diff(peer); centres=(peer[:-1]+peer[1:])/2
                    vv.extend(delta[(delta>0)&(centres>=c*width)&(centres<(c+1)*width)])
                if vv: field[c]=np.quantile(vv,.25)
            typical=np.interp(mid/width-.5,list(field),list(field.values()))
            cycles=np.where(dv>0,np.maximum(1,np.rint(dv/typical)),0)
            counts.append(dict(heat=h,bin_width_m3=width,estimated_basic_updates=int(cycles.sum())))
    return pd.DataFrame(rows),pd.DataFrame(counts)
if __name__=='__main__':
    ap=ArgumentParser(); ap.add_argument('--project',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    sys.path.insert(0,str(a.project.resolve()/'scripts'))
    from prepare import ARCHIVE,read_sheet
    series={}
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp); proc=['7z','x',str(ARCHIVE),'-o'+tmp,'-y','-bso0'] if shutil.which('7z') else ['tar','-xf',str(ARCHIVE),'-C',tmp]
        subprocess.run(proc,check=True)
        for n in range(1,11):
            f,=folder.rglob(f'Attachment {n}. Heat No. *.xlsb')
            b,_=read_sheet(f); dat=b[1:];dat=dat[np.isfinite(dat[:,0])]
            dat=dat[:{5:752,7:1435}.get(n,len(dat))]
            series[n]=dat[:,-3].copy()
    rows,counts=audit(series);a.out.mkdir(parents=True,exist_ok=True)
    rows.to_csv(a.out/'oxygen_coverage.csv',index=False)
    counts.to_csv(a.out/'conditional_update_counts.csv',index=False)
