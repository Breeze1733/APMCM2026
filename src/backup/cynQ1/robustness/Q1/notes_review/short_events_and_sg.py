"""Test the one-frame decision on two successive pulses, and test wavelength SG on real peaks."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter, maximum_filter1d
from scipy.signal import find_peaks, savgol_filter

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[2]
sys.path.insert(0, str(PROJECT / "scripts"))
from reconstruct import detect
from validate import choose_sites, interior, structures

THRESHOLD = 6.0
FRACTIONS = (.16, .56, .86)
SEED = 672603


def two_frame_candidates(x):
    """Require same signed spectral extremes in both frames, confirmed against both exterior frames."""
    x = np.asarray(x, dtype=np.float32)
    b = median_filter(x, size=(1,5), mode="nearest")
    r = x-b
    contrast = r/np.maximum(b,1)
    scale_factor = 1.4826/np.sqrt(2)
    delta = np.abs(np.diff(x, axis=1, prepend=x[:,:1]))
    floor = max(1., scale_factor*np.quantile(delta,.25))
    sw = np.maximum(floor,scale_factor*median_filter(delta,size=(1,17),mode="nearest"))
    dt = np.abs(np.diff(contrast,axis=0,prepend=contrast[:1]))
    st = np.maximum(scale_factor*median_filter(dt,size=(9,1),mode="nearest"),.5*sw/np.maximum(b,1))
    extremum = np.zeros(x.shape,dtype=bool)
    extremum[:,1:-1] = ((x[:,1:-1] > np.maximum(x[:,:-2],x[:,2:])) |
                         (x[:,1:-1] < np.minimum(x[:,:-2],x[:,2:])))
    eligible = extremum & (np.abs(r) > THRESHOLD*sw) & (x < 65535)
    inner1, inner2 = slice(1,-2), slice(2,-1)
    sign = np.sign(r[inner1])
    pairs = eligible[inner1] & eligible[inner2] & (sign == np.sign(r[inner2]))
    for frame in (inner1,inner2):
        for outside in (contrast[:-3],contrast[3:]):
            pairs &= sign*(contrast[frame]-outside) > THRESHOLD*st[frame]
    out = np.zeros(x.shape,dtype=bool)
    out[inner1] |= pairs
    out[inner2] |= pairs
    return out


def persistent_medium_width(raw, valid, region):
    """Select peaks with half-prominence width of 3–10 channels and support in three frames."""
    lo,hi=np.quantile(raw,[.05,.95])
    flag=np.zeros(raw.shape,dtype=bool)
    for i,line in enumerate(raw):
        cols,_=find_peaks(line,prominence=max(1.,.03*(hi-lo)),width=(3,10))
        flag[i,cols]=valid[i,cols]
    neighbour=maximum_filter1d(flag,3,axis=1)
    supported=np.zeros_like(flag)
    supported[1:-1]=flag[1:-1]&neighbour[:-2]&neighbour[2:]
    return supported & region


def strength_rows(raw, valid, field, h, f, group, wing):
    rr, cc = np.where(field)
    # This is a local-contrast proxy. For each peak the spectral wings are held fixed across methods.
    good=(cc>=wing)&(cc<raw.shape[1]-wing)
    rr,cc=rr[good],cc[good]
    good = valid[rr,cc-wing] & valid[rr,cc+wing]
    rr,cc=rr[good],cc[good]
    observed=raw[rr,cc]
    base=.5*(raw[rr,cc-wing]+raw[rr,cc+wing])
    keep=(observed-base)>0
    rr,cc,observed,base=[a[keep] for a in (rr,cc,observed,base)]
    records=[]
    for width in (11,21):
        fitted=savgol_filter(raw,width,3,axis=1,mode="interp")
        # Allow the fitted peak a displacement of one channel before comparing its height.
        top=np.maximum.reduce([fitted[rr,cc+k] for k in (-1,0,1)])
        # Re-evaluate the local chord on the smoothed curve.
        smooth_base=.5*(fitted[rr,cc-wing]+fitted[rr,cc+wing])
        for i,j,original,local,smoothed,new_local in zip(rr,cc,observed,base,top,smooth_base):
            records.append((h,f,group,width,int(i),int(j),float(original),float(smoothed),
                            float((original-smoothed)/original),
                            float(1-(smoothed-new_local)/(original-local))))
    return records


def main():
    counts, peaks, candidates = [], [], []
    for h in range(1,11):
        with np.load(PROJECT/"data"/f"heat{h:02d}.npz") as d:
            raw, times, wave = d["intensity"],d["t"],d["wavelength"]
        with np.load(PROJECT/"data"/f"surface{h:02d}.npz") as d:
            current = d["mask"]
        doublets = two_frame_candidates(raw)
        for i,j in np.argwhere(doublets):
            candidates.append((h,i+1,times[i],j+1,wave[j],raw[i,j],bool(current[i,j])))
        for k,f in enumerate(FRACTIONS):
            mid=round((len(raw)-1)*f)
            window=raw[mid-16:mid+17]
            valid=(window>=0)&(window<65535)
            roi=interior(window.shape)
            quiet=detect(window)!=0
            pair=two_frame_candidates(window)
            proxy,_=structures(window,valid,roi)
            peaks.extend(strength_rows(window,valid,proxy,h,f,"local_extremum",4))
            medium=persistent_medium_width(window,valid,roi)
            peaks.extend(strength_rows(window,valid,medium,h,f,"width_3_to_10",10))
            rng=np.random.default_rng([SEED,h,k])
            sites=choose_sites(valid & np.roll(valid,-1,axis=0),rng,count=64)
            rr,cc=sites.T
            signs=np.repeat([1.,-1.],32)
            rng.shuffle(signs)
            spread=np.subtract(*np.quantile(window,[.95,.05]))
            for fraction in (.02,.10):
                shift=signs*spread*fraction
                take=np.ones(len(sites),dtype=bool)
                for step in (0,1):
                    reading=window[rr+step,cc]+shift
                    take &= (reading>=0)&(reading<65535)
                r,c=rr[take],cc[take]
                contaminated=window.copy()
                for step in (0,1):
                    contaminated[r+step,c] += shift[take]
                present=detect(contaminated)!=0
                extended=present | two_frame_candidates(contaminated)
                targets=np.zeros_like(quiet)
                targets[r,c]=True
                targets[r+1,c]=True
                for method, before, after in (("single",quiet,present),("single_plus_pair",quiet|pair,extended)):
                    hit=np.stack([after[r,c],after[r+1,c]])
                    counts.append((h,f,fraction,method,len(c),int(hit.any(axis=0).sum()),
                                   int(hit.all(axis=0).sum()),int(hit.sum()),int((before&roi).sum()),
                                   int((before&proxy).sum()),int(proxy.sum()),int((after&~before&~targets&roi).sum())))
    pd.DataFrame(counts,columns=["heat","window_fraction","amplitude_fraction","method","events",
                 "events_any_hit","events_both_hit","points_hit","original_marked","persistent_marks",
                 "persistent_proxy_nodes","additional_off_target_marks"]).to_csv(OUT/"doublet_test.csv", index=False,encoding="utf-8-sig")
    pd.DataFrame(peaks,columns=["heat","window_fraction","peak_proxy","sg_width","window_row_0based","channel_0based",
                 "observed_height","sg_height","relative_height_loss","local_prominence_loss"]
                 ).to_csv(OUT/"sg_peaks.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(candidates,columns=["heat","sequence","time_s","channel_1based","wavelength_nm",
                 "observed","in_current_mask"]).to_csv(OUT/"two_frame_review_points.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":
    main()
