"""Audit changes at actual frame times in band area, peak height/location and sampled boundaries.

Run after prepare.py and reconstruct.py. Band area is an integral of table readings over nm.
"""
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[2]
# The common-domain interval is the intersection of the two recorded wavelength calibrations.
FIXED_BANDS = {"common_domain": (340.535, 1023.303), "blue_check": (400., 500.),
               "near_589": (580., 600.), "dominant_band": (760., 775.)}


def at_wavelength(data, wave, x):
    j = np.searchsorted(wave, x)
    if j < len(wave) and wave[j] == x:
        return data[:, j]
    if j == 0 or j == len(wave):
        raise ValueError("Band endpoint lies outside the recorded wavelengths")
    fraction = (x - wave[j-1]) / (wave[j] - wave[j-1])
    return (1 - fraction)*data[:, j-1] + fraction*data[:, j]


def calculate_band(data, w, lo, hi):
    inner = (w > lo) & (w < hi)
    band_w = np.r_[lo, w[inner], hi]
    band = np.column_stack((at_wavelength(data,w,lo), data[:,inner], at_wavelength(data,w,hi)))
    area = np.trapezoid(band, x=band_w, axis=1)
    height = band.max(axis=1)
    # With ties, consistently report the first (lowest-wavelength) maximizer.
    peak_w = band_w[np.argmax(band, axis=1)]
    ties = (band == height[:,None]).sum(axis=1)
    return area, height, peak_w, ties


def main():
    bands, switches, edges = [], [], []
    for h in range(1, 11):
        with (np.load(PROJECT/"data"/f"heat{h:02d}.npz") as orig,
              np.load(PROJECT/"data"/f"surface{h:02d}.npz") as final):
            w, time, raw = orig["wavelength"], orig["t"], orig["intensity"].astype(float)
            clean, mask = final["intensity"].astype(float), final["mask"]
        regions = {"first_last_time": np.zeros(mask.shape,dtype=bool),
                   "first_last_wavelength": np.zeros(mask.shape,dtype=bool),
                   "outer_four_time_each_end": np.zeros(mask.shape,dtype=bool),
                   "outer_four_wavelength_each_end": np.zeros(mask.shape,dtype=bool)}
        regions["first_last_time"][[0,-1],:] = True
        regions["first_last_wavelength"][:,[0,-1]] = True
        regions["outer_four_time_each_end"][:4] = regions["outer_four_time_each_end"][-4:] = True
        regions["outer_four_wavelength_each_end"][:,:4] = regions["outer_four_wavelength_each_end"][:,-4:] = True
        for name,region in regions.items():
            edges.append(dict(heat=h,region=name,n_nodes=region.sum(),flagged=np.sum(mask & region),
                              max_abs_reading_change=np.abs(clean[region]-raw[region]).max()))
        for name,(lo,hi) in {"full_measured_domain": (w[0],w[-1]),**FIXED_BANDS}.items():
            a0,h0,loc0,ties0 = calculate_band(raw,w,lo,hi)
            a1,h1,loc1,ties1 = calculate_band(clean,w,lo,hi)
            rel = np.abs(a1-a0)/a0
            changed = loc0 != loc1
            bands.append(dict(heat=h,band=name,lo_nm=lo,hi_nm=hi,frames=len(time),
                              area_changed_frames=int((rel>1e-12).sum()),
                              max_abs_area_change=float(np.abs(a1-a0).max()),
                              max_rel_area_change_pct=float(100*rel.max()),
                              height_changed_frames=int(np.sum(h0!=h1)),
                              max_abs_height_change=float(abs(h1-h0).max()),
                              location_changed_frames=int(changed.sum()),
                              max_abs_location_change_nm=float(abs(loc1-loc0).max())))
            for i in np.flatnonzero(changed):
                switches.append(dict(heat=h,band=name,sequence=i+1,time_s=time[i],
                                     original_peak_nm=loc0[i],repaired_peak_nm=loc1[i],original_max=h0[i],
                                     repaired_max=h1[i],original_ties=ties0[i],repaired_ties=ties1[i],
                                     area_change_pct=100*(a1[i]-a0[i])/a0[i]))
    for name,data in (("band_integrity",bands),("peak_location_switches",switches),("boundary_integrity",edges)):
        pd.DataFrame(data).to_csv(OUT/f"{name}.csv",index=False,encoding="utf-8-sig")


if __name__ == "__main__":
    main()
