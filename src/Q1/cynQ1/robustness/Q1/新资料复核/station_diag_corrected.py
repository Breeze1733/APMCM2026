from pathlib import Path
import numpy as np,pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
from numpy.lib.stride_tricks import sliding_window_view
import sys
OUT=Path(__file__).resolve().parent; R=OUT.parents[2]
sys.path.insert(0,str(R/"scripts")); from reconstruct import detect
def calc(x,axis):
 B=savgol_filter(median_filter(x,size=(9,1),mode="nearest"),21,2,axis=0,mode="nearest")
 residual=x/np.where(B>0,B,np.nan)-1
 scale=1.4826*np.nanmedian(abs(residual-np.nanmedian(residual,axis=axis,keepdims=True)),axis=axis,keepdims=True)
 return (abs(residual)>8*scale)&(abs(residual)>.30)
def main():
 rows=[]
 for h in range(1,11):
  with np.load(R/f'data/heat{h:02}.npz') as d: x=d['intensity']; w=d['wavelength']
  with np.load(R/f'data/surface{h:02}.npz') as d: source=d['mask']
  m=np.median(x,axis=1); p=np.quantile(m,[.05,.95]); lg=np.log(m); clips=x>=65535
  ratio=p[1]/p[0]
  for win in [7,15]:
   local=sliding_window_view(np.pad(lg,(win//2,win//2),mode="edge"),win)
   c=np.median(local,axis=1);s=1.4826*np.median(abs(local-c[:,None]),axis=1)
   frame=(s>0)&(abs(lg-c)>6*s); frame[:win//2]=False;frame[-(win//2):]=False
   if h==6: print(h,win,"q",ratio,"frame flagged",frame.sum(),"filed current",source.sum(),flush=True)
   if win==7: f7=frame
   if win==15: f15=frame
  # Report only the time-point predicate from eq 2; do not put all waves of bad frames in that mask.
  for label,frame_scale in [('raw',np.ones_like(m)),('normalized',m)]:
   y=x/frame_scale[:,None]
   for name,axis in [('per_wave',0),('pooled',None)]:
    pts=calc(y,axis)
    mask=pts&~clips
    rows.append(dict(heat=h,mode=label,mad=name,ratio=ratio,n=x.size,saturation=clips.sum(),saturated_frames=clips.any(axis=1).sum(),frame_7=f7.sum(),frame_15=f15.sum(),pixel_flags=mask.sum(),pixel_pct=100*mask.mean(),overlap=int((source&mask).sum()),all_union_7=int((mask|clips|f7[:,None]).sum()),all_union_15=int((mask|clips|f15[:,None]).sum())))
 pd.DataFrame(rows).to_csv(OUT/'station_diag_corrected.csv',index=False)
 print(pd.DataFrame(rows).query('heat==6').to_string(index=False))
 print(pd.DataFrame(rows).groupby(['mode','mad']).pixel_pct.agg(['min','mean','max']))
if __name__=='__main__': main()

