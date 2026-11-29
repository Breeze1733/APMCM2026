"""Draw ten heat trajectories, two heats per page. Run after signals.py."""
from pathlib import Path
import argparse
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FixedLocator
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'results/signals/curves'
AXES=[
    ('q','氧枪流量','m³/s',1.,(0,18),[0,6,12,18],'#245477'),
    ('oxygen','累计耗氧','10³ m³',1000.,(0,4),[0,1,2,3,4],'#245477'),
    ('co2','CO₂ 瞬时流量','m³/s',1.,(0,26),[0,8,16,24],'#197768'),
    ('co','CO 瞬时流量','m³/s',1.,(0,65),[0,20,40,60],'#945025'),
    ('e_co2','CO₂ 累计排放','10³ m³',1000.,(0,12),[0,4,8,12],'#197768'),
    ('e_co','CO 累计排放','10³ m³',1000.,(0,26),[0,8,16,24],'#945025'),
]


def make_figure(data,pair,require_matplotlib_panel_alignment):
    fig,axs=plt.subplots(6,2,figsize=(7.5,9.8),sharex=True)
    fig.subplots_adjust(left=.135,right=.971,top=.925,bottom=.088,wspace=.17,hspace=.27)
    for j,attachment in enumerate(pair):
        part=data[data.attachment==attachment]
        axs[0,j].set_title(f"附件 {attachment}    {part.heat.iloc[0]}",fontsize=13,pad=14,
                           color='#172936')
        for i,(key,label,unit,scale,limits,ticks,color) in enumerate(AXES):
            ax=axs[i,j]
            for seg,g in part.groupby('segment',sort=True):
                x,y=g.t.to_numpy(),g[key].to_numpy()/scale
                if not(np.all(np.diff(x)>0) and np.isfinite(y).all()
                       and y.min()>=limits[0]-1e-8 and y.max()<=limits[1]+1e-8):
                    raise ValueError(f'Axis/cutoff error for {attachment}, {key}')
                ax.plot(x,y,color=color,lw=1.15,solid_capstyle='round',zorder=3)
                if seg>1:
                    ax.axvline(x[0]-.25,color='#50585b',lw=.75,ls=(0,(2,3)),zorder=2)
                    ax.plot(x[[0,-1]],y[[0,-1]],'o',color=color,ms=2.8,zorder=4)
            if j==0:
                ax.set_ylabel(f'{label}\n({unit})',fontsize=10,labelpad=10)
            if i==5:
                ax.set_xlabel('相对时间 (s)',fontsize=10,labelpad=4)
            ax.set_xlim(-2,802); ax.set_ylim(limits[0]-(limits[1]-limits[0])*.018,limits[1]+.05)
            ax.xaxis.set_major_locator(FixedLocator([0,200,400,600,800]))
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.grid(axis='y',lw=.45,color='#d7dfe2',zorder=0)
            ax.tick_params(axis='both',length=2.4,width=.6,labelsize=8.7,color='#667277')
            ax.spines[['top','right']].set_visible(False)
            for pos in ('bottom','left'):
                ax.spines[pos].set_color('#818d91');ax.spines[pos].set_linewidth(.6)
    note='各页使用相同坐标范围。'
    if {5,7}.intersection(pair):
        note+='  虚线标出记录段界，圆点标出尾段首末值，曲线在段界断开。'
    fig.text(.135,.018,note,fontsize=8.6,color='#43545b')
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(fig,json_out=OUT/'qa'/f'pair{pair[0]:02d}-{pair[1]:02d}.alignment.json')
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--alignment-tools',type=Path,
                        help='optional path to nature-figure/scripts for render-time geometry audit')
    parser.add_argument('--alternative-formats',action='store_true',
                        help='also export one SVG and 300-dpi PNG per pair')
    p=parser.parse_args()
    audit=None
    if p.alignment_tools:
        sys.path.insert(0,str(p.alignment_tools))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        audit=require_matplotlib_panel_alignment
    mpl.rcParams.update({'font.family':['Arial','Microsoft YaHei','DejaVu Sans'],
                         'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False,
                         'savefig.facecolor':'white'})
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'qa').mkdir(exist_ok=True)
    data=pd.read_csv(BASE/'results/signals/knots.csv')
    with PdfPages(OUT/'atlas.pdf') as atlas:
        for i in range(1,11,2):
            fig=make_figure(data,(i,i+1),audit)
            fig.savefig(OUT/f'pair{i:02d}-{i+1:02d}.pdf')
            if p.alternative_formats:
                fig.savefig(OUT/f'pair{i:02d}-{i+1:02d}.svg')
                fig.savefig(OUT/f'pair{i:02d}-{i+1:02d}.png',dpi=300)
            atlas.savefig(fig)
            plt.close(fig)


if __name__=='__main__':
    main()
