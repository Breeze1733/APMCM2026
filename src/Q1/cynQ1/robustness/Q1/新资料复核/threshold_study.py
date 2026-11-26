"""Review fallback flags while preserving published mask; run with --project path/to/B题第一问."""
from pathlib import Path
import argparse,sys
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
args=argparse.ArgumentParser()
args.add_argument("--project",type=Path,required=True)
root=args.parse_args().project.resolve();out=Path(__file__).resolve().parent
sys.path.insert(0,str(root/"scripts"))
from reconstruct import detect
from validate import SEED,CENTRES,window_bounds,structures,interior,choose_sites
points=[];rows=[];check=[]
for h in range(1,11):
 with np.load(root/"data"/f"heat{h:02d}.npz") as z:
  x,w,t=(z[name] for name in ("intensity","wavelength","t"))
 with np.load(root/"data"/f"surface{h:02d}.npz") as z:
  current=z["mask"]
 lower=detect(x,5)!=0
 assert not np.any(current & ~lower)
 addition=lower & ~current
 for r,c in np.argwhere(addition):
  win=x[max(0,r-2):r+3,max(0,c-2):c+3]
  vals=np.delete(win.ravel(),(r-max(0,r-2))*win.shape[1]+c-max(0,c-2))
  both=(x[r,c]>max(x[r-1,c],x[r+1,c],x[r,c-1],x[r,c+1])) or (x[r,c]<min(x[r-1,c],x[r+1,c],x[r,c-1],x[r,c+1]))
  far=x[r,c]>vals.max() or x[r,c]<vals.min()
  points.append(dict(heat=h,seq=r+1,time_s=t[r],channel=c+1,nm=w[c],value=x[r,c],left=x[r,c-1],right=x[r,c+1],prev=x[r-1,c],next=x[r+1,c],four_neighbour_extremum=both,outer_5x5=far,neighbour_min=vals.min(),neighbour_max=vals.max()))
 rows.append(dict(heat=h,k5=int(lower.sum()),k6=int(current.sum()),extra=int(addition.sum()),extra_below500=int(addition[:,w<500].sum()),extra_760_775=int(addition[:,(w>=760)&(w<=775)].sum())))
 for j,f in enumerate(CENTRES):
  sl=window_bounds(t,f);a=x[sl].astype(float)
  valid=np.isfinite(a)&(a>=0);roi=interior(a.shape)
  peaks,jumps=structures(a,valid,roi)
  rng=np.random.default_rng([SEED,h,j,1]);sites=choose_sites(valid&(a<65535),rng)
  rr,cc=sites.T; signs=np.repeat([1,-1],len(rr)//2);rng.shuffle(signs)
  q=np.diff(np.quantile(a[valid],[.05,.95]))[0]
  mark=detect(a,5)!=0
  for size in (.02,.1):
   vals=a[rr,cc]+signs*size*q
   keep=(vals>=0)&(vals<65535)
   ax=a.copy();ax[rr[keep],cc[keep]]=vals[keep]
   changed=detect(ax,5)!=0
   target=np.zeros(a.shape,bool);target[rr[keep],cc[keep]]=True
   check.append(dict(heat=h,window=j,amp=size,pulses=keep.sum(),hits=(target&changed).sum(),new_marks=(roi&changed&~mark).sum(),new_hits=(roi&changed&~mark&target).sum(),peak=peaks.sum(),peak_flags=(peaks&mark).sum(),jumps=jumps.sum(),jump_flags=(jumps&mark).sum(),original_flags=(roi&mark).sum()))
 print(h,rows[-1]['extra'],flush=True)
for filename,data in [('additions',points),('full_counts',rows),('injections',check)]:
 pd.DataFrame(data).to_csv(out/f"{filename}.csv",index=False)
print(pd.DataFrame(check).groupby('amp').sum(numeric_only=True).to_string())
print(pd.DataFrame(points)[['four_neighbour_extremum','outer_5x5']].sum())
