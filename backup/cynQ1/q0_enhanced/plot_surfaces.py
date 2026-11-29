"""Render ten per-heat Q1 pages from the released segment grids and observed-node flags."""
from pathlib import Path
import argparse
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
from pypdf import PdfWriter
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parent
LIMIT = 65535.
INTENSITY = Normalize(0, LIMIT / 1e4)
INK, GREY = "#183641", "#47616b"
PRESENT, MISSING = "#446478", "#efac43"


def surface_indices(z, n_time=92, n_wave=152):
    """Add high-contrast wavelengths and high-intensity times to an endpoint-preserving mesh."""
    def select(profile, n, must):
        edges = np.unique(np.linspace(0, len(profile)-1, min(n+1, len(profile))).round().astype(int))
        strongest = [a + np.argmax(profile[a:b+1]) for a,b in zip(edges, edges[1:])]
        return np.unique(np.r_[edges, strongest, must]).astype(int)
    i,j = np.unravel_index(int(z.argmax()), z.shape)
    t = select(np.quantile(z, .98, axis=1), n_time, i)
    profile = np.quantile(z, .99, axis=0)
    w = select(profile - median_filter(profile, size=13, mode="nearest"), n_wave, j)
    return t,w


def image_values(w, z):
    """Uniform physical wavelength raster; time coordinates are already uniform Q0 ticks."""
    centers = np.linspace(w[0], w[-1], len(w))
    hi = np.clip(np.searchsorted(w, centers), 1, len(w)-1)
    frac = (centers-w[hi-1])/(w[hi]-w[hi-1])
    return (z[:,hi-1]*(1-frac) + z[:,hi]*frac).T


def make_page(h, data, out):
    with np.load(data/f"surface{h:02d}.npz", allow_pickle=False) as raw:
        sid, mask, heat = raw["segment_id"], raw["mask"], str(raw["heat_id"].item())
        seq, obs_t, obs_w = raw["sequence"], raw["t"], raw["wavelength"]
        nodes = raw["intensity"]
    segments = np.unique(sid)
    tall = len(segments)>1
    fig = plt.figure(figsize=(10.7, 7.8 if tall else 4.45), facecolor="white")
    header = .95 if tall else .918
    fig.text(.04,header, f"Heat {h:02d}   /   {heat}", fontsize=18, fontweight="bold", color=INK)
    fig.text(.965,header+.006,"Reconstructed flame spectrum",ha="right",color=GREY,fontsize=11)
    if tall:
        fig.text(.04,.913,"Independent segment clocks. Elapsed time across the process break is unknown.",
                 fontsize=9,color=GREY)
    stats=[]
    for k,s in enumerate(segments):
        with np.load(data/f"grid{h:02d}_seg{s}.npz",allow_pickle=False) as f:
            t,w=f["t"],f["wavelength"]
            y=np.asarray(f["intensity"],dtype=np.float32)
            source,obs=f["source_sequence"],f["observed_row"].astype(bool)
        rows=(sid==s)
        np.testing.assert_array_equal(source[obs],seq[rows])
        np.testing.assert_array_equal(obs,source>0)
        np.testing.assert_array_equal(t[obs],obs_t[rows])
        np.testing.assert_array_equal(w,obs_w)
        np.testing.assert_array_equal(y[obs],nodes[rows])
        if not (t[0]==0 and np.all(np.diff(t)==.5) and np.all(np.diff(w)>0)
                and np.all(np.isfinite(y)) and 0<=y.min()<=y.max()<=LIMIT):
            raise ValueError(f"Surface axes or range invalid: heat {h}, segment {s}")
        z=y/1e4
        ti,wi=surface_indices(z)
        top=(.85-.432*k) if tall else .809
        ht=.251 if tall else .481
        base = top-ht-.035
        ax=fig.add_axes([.045,base,.40,ht],projection="3d")
        ax.set_box_aspect((1.65,1.04,.75),zoom=1.36)
        ax.set_proj_type("ortho")
        ax.view_init(elev=26,azim=-60)
        wx,tt=np.meshgrid(w[wi],t[ti])
        ax.plot_surface(wx,tt,z[np.ix_(ti,wi)],rstride=1,cstride=1,cmap="magma",norm=INTENSITY,
                        linewidth=0,antialiased=False,rasterized=True)
        ax.set(xlim=(w[0],w[-1]),ylim=(t[0],t[-1]),zlim=(0,6.5535),
               xticks=[400,700,1000],zticks=[0,3,6])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3,integer=True))
        ax.tick_params(pad=0,labelsize=7)
        ax.set_xlabel("Wavelength (nm)",labelpad=0,fontsize=8)
        ax.set_ylabel("Time (s)",labelpad=0,fontsize=8)
        ax.set_zlabel("")
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
            axis.pane.set_facecolor("#f4f6f7")
            axis._axinfo["grid"]["color"]="#ced9db"
            axis._axinfo["grid"]["linewidth"]=.38
        subtitle="Main segment" if s==0 else "Post-transition segment"
        fig.text(.043,top,subtitle,weight="bold",fontsize=11,color=INK)
        fig.text(.49,top,f"{int(obs.sum()):,} recorded frames   ·   {int((~obs).sum()):,} inferred empty slots"
                 f"   ·   {int(mask[rows].sum()):,} repaired readings",fontsize=9,color=INK)
        x0,wide=.49,.407
        ax2=fig.add_axes([x0,base+.065*(1 if not tall else .53),wide,ht*.87])
        dw=(w[-1]-w[0])/(len(w)-1)
        img=ax2.imshow(image_values(w,z),extent=(-.25,t[-1]+.25,w[0]-.5*dw,w[-1]+.5*dw),
                       origin="lower",aspect="auto",cmap="magma",norm=INTENSITY,
                       interpolation="hanning",interpolation_stage="data")
        ax2.set(xlim=(0,t[-1]),ylim=(w[0],w[-1]),yticks=[400,600,800,1000])
        ax2.set_ylabel("Wavelength (nm)",fontsize=8)
        ax2.tick_params(axis="x",bottom=False,labelbottom=False)
        strip=fig.add_axes([x0,base,wide,ht*.08],sharex=ax2)
        strip.imshow((~obs)[None,:],origin="lower",aspect="auto",
                     extent=(-.25,t[-1]+.25,0,1),vmin=0,vmax=1,
                     cmap=ListedColormap([PRESENT,MISSING]),interpolation="nearest")
        strip.set(xlim=(0,t[-1]),yticks=[])
        strip.set_xlabel("Q0 segment-local time (s)",fontsize=8,labelpad=1.5)
        strip.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
        for axis in [ax2,strip]:
            axis.tick_params(labelsize=7,length=2,pad=1.5)
            axis.spines[["top","right"]].set_visible(False)
        cax=fig.add_axes([.911,ax2.get_position().y0,.010,ax2.get_position().height])
        bar=fig.colorbar(img,cax=cax,ticks=[0,2,4,6])
        bar.ax.tick_params(labelsize=7,length=2)
        bar.set_label("Intensity (10⁴ W/cm²)*",fontsize=8)
        stats.append(dict(heat=h,heat_id=heat,segment=int(s),observed_frames=int(obs.sum()),
                          inferred_empty_slots=int((~obs).sum()),duration_s=t[-1],
                          corrected_observed_nodes=int(mask[rows].sum()),time_mesh=len(ti),
                          wave_mesh=len(wi),native_waves=len(w),grid_slots=len(t)))
    yfoot=.036 if not tall else .026
    fig.text(.041,yfoot,"Time strip:",fontsize=8,color=INK)
    fig.text(.109,yfoot,"■  Recorded frame",fontsize=8,color=PRESENT)
    fig.text(.229,yfoot,"■  Inferred slot (interpolated)",fontsize=8,color="#9a5908")
    fig.text(.966,yfoot,"*Table 1 scale; shared linear height and colour axes.",ha="right",fontsize=8,color=GREY)
    fig.savefig(out/f"heat{h:02d}.pdf",dpi=290)
    plt.close(fig)
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"data")
    p.add_argument("--output",type=Path,default=ROOT/"figures")
    p.add_argument("--heats",type=int,nargs="+",default=list(range(1,11)))
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"axes.linewidth":.6})
    counts=[]
    for h in args.heats:
        counts.extend(make_page(h,args.data,args.output))
        print(f"Rendered heat {h:02d}",flush=True)
    if args.heats==list(range(1,11)):
        with PdfWriter() as writer:
            for h in args.heats:
                writer.append(args.output/f"heat{h:02d}.pdf",outline_item=f"Heat {h:02d}")
            writer.write(args.output/"十炉连续光谱图册.pdf")
        with (args.output/"plot_audit.csv").open("w",newline="",encoding="utf-8-sig") as f:
            writer=csv.DictWriter(f,fieldnames=list(counts[0]));writer.writeheader();writer.writerows(counts)

if __name__=="__main__":
    main()
