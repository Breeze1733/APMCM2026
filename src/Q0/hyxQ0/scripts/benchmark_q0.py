"""Evaluator-owned schedules and native-row labels. Estimators receive copied retained arrays."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit
from features_q0 import BlindQueryInput, FullQueryInput
from io_q0 import Heat

SEEDS=(2026,3091,4177)


@dataclass
class Case:
    heat: Heat
    suite: int
    pattern: str
    rep: str
    keep: np.ndarray
    sensor: str = "clean"

    @property
    def key(self):
        return f"h{self.heat.id}_{self.pattern}_{self.rep}"

    @property
    def truth(self):
        return self.heat.t_phys[self.keep]

    def query(self):
        b=self.heat.raw.blind
        compact=BlindQueryInput(*(np.array(a[self.keep],copy=True) for a in
                                  [b.co2,b.co,b.r_na_tot,b.r_k_tot]))
        o=self.heat.raw.cum_o2.copy()
        u=self.heat.t_phys/self.heat.t_phys[-1]
        if self.sensor=="gain_constant":
            o*=1.7
        elif self.sensor=="gain_varying":
            o=o[0]+np.r_[0.,np.cumsum(np.diff(o)*(.7+.65*u[1:]))]
        elif self.sensor=="constant":
            o[:]=o[0]
        return FullQueryInput(compact,o[self.keep].copy())


def rhythm(h,h5,phase,held):
    tp=h.t_phys
    u5=np.r_[0,1+np.flatnonzero(np.diff(h5.raw.cum_o2)>0)]
    upd=np.r_[0,1+np.flatnonzero(np.diff(h.raw.cum_o2)>0)]
    gaps=np.roll(np.diff(h5.t_phys[u5]),phase)
    # Transport the observed interval rhythm to the target update grid, without
    # selecting an update twice when a dense source already has a native gap.
    target=np.r_[0.,np.cumsum(gaps)]
    target*=tp[upd[-1]]/target[-1]
    k=np.searchsorted(tp[upd],target).clip(0,len(upd)-1)
    left=np.maximum(k-1,0)
    k=np.where(abs(tp[upd[left]]-target)<abs(tp[upd[k]]-target),left,k)
    for i in range(1,len(k)):
        k[i]=np.clip(k[i],k[i-1]+1,len(upd)-len(k)+i)
    take=upd[k]
    if held:
        held_pool=np.concatenate([np.arange(upd[j]+1,upd[j+1] if j+1<len(upd) else len(tp))
                                  for j in k])
        held_pool=held_pool[held_pool!=len(tp)-1]
        needed=min(len(held_pool),len(h5.t_phys)-len(np.union1d(take,[len(tp)-1])))
        rng=np.random.default_rng(881+h.id+phase)
        take=np.r_[take,rng.choice(held_pool,needed,replace=False)]
    return np.union1d(take,[len(tp)-1])


def blackout_centers(h):
    t=h.t_phys
    grid=np.arange(0.,t[-1],1.)
    u=grid/t[-1]
    gas=np.interp(grid,t,h.raw.blind.co)
    slope=np.abs(np.gradient(gaussian_filter1d(gas,7)))
    def event(lo,hi):
        return grid[np.argmax(np.where((u>=lo)&(u<=hi),slope,-np.inf))]
    return dict(plateau=.56*t[-1],transition_up=event(.21,.42),
                transition_down=event(.76,.93),near_boundary=19.)


def cases(h,h5):
    n=len(h.t_phys)
    phases=(0,np.count_nonzero(np.diff(h5.raw.cum_o2)>0)//2)
    synthetic=h.id>=100
    for ph in phases:
        for held in (True,False):
            name="att5_rhythm_realistic" if held else "att5_rhythm_updates_only"
            yield Case(h,4 if synthetic else 1,name,str(ph),rhythm(h,h5,ph,held))
    t=h.t_phys
    for loc,center in blackout_centers(h).items():
        keep=np.flatnonzero(np.abs(t-center)>15)
        yield Case(h,4 if synthetic else 2,"contiguous_blackout_"+loc,"0",keep)
    if synthetic:
        yield from sensor_cases(h,h5)
        return
    for name,mask in [("head",t>=30.),("tail",t<=t[-1]-30.)]:
        yield Case(h,2,"endpoint_loss_"+name,"0",np.flatnonzero(mask))
    u=t/t[-1]
    for seed in SEEDS:
        rng=np.random.default_rng(seed+h.id)
        for name,p in [("forward",(.30,.70,.35)),("reverse",(.70,.30,.65))]:
            keep=rng.random(n)<np.select([u<.30,u<.72],p[:2],p[-1])
            keep[[0,-1]]=True
            rows=np.flatnonzero(keep)
            yield Case(h,3,"stage_uneven_sparse_"+name,str(seed),rows)
            uniform=np.sort(rng.choice(np.arange(1,n-1),len(rows)-2,replace=False))
            yield Case(h,3,"uniform_count_matched_"+name,str(seed),np.r_[0,uniform,n-1])
    yield from sensor_cases(h,h5)


def sensor_cases(h,h5):
    n=len(h.t_phys)
    retained=rhythm(h,h5,0,True)
    for sensor in ["clean","gain_constant","gain_varying"]:
        yield Case(h,4,"sensor_"+sensor,"0",retained,sensor)
    upd=np.r_[0,1+np.flatnonzero(np.diff(h.raw.cum_o2)>0)]
    steps=np.resize([2,2,2,2,2,1,2,2,2,3],len(upd))
    ks=np.unique(np.clip(np.r_[0,np.cumsum(steps)],0,len(upd)-1))
    yield Case(h,4,"sensor_low_singles","0",np.union1d(upd[ks],[n-1]))


def synthetic_heat(i):
    """Independent generator with a hardware clock, 1 Hz PLC and 2 Hz acquisition."""
    rng=np.random.default_rng(5423+i)
    t=np.arange(0.,float(rng.integers(743,781))+.5,.5)
    u=t/t[-1]
    tau=37.+2*i
    rate=3.+1.9*expit((u-.15)*40)-.9*expit((u-.85)*32)+.12*np.sin(16*u+i)
    o=np.cumsum(rate[::2])
    o=np.repeat(o-o[0],2)[:len(t)]
    def kinetics(v):
        co=43*expit((v-.24)*21)*(1-.80*expit((v-.84)*25))
        co2=2+16*np.exp(-((v-.15)/.13)**2)+10*expit((v-.22)*25)-5*expit((v-.88)*25)
        return co2,co
    co2,co=kinetics(np.maximum(0,t-tau)/t[-1])
    source=kinetics(u)
    blind=BlindQueryInput(np.maximum(0,co2+rng.normal(0,.15,len(t))),
                          np.maximum(0,co+rng.normal(0,.25,len(t))),
                          .8+.008*source[0]+rng.normal(0,.018,len(t)),
                          1.4+.018*source[1]+rng.normal(0,.027,len(t)))
    return Heat(100+i,f"synthetic-{i}","synthetic",t,t.copy(),FullQueryInput(blind,o),
                {"truth":"generator wall clock","transport_s":tau})


def alias_cases():
    for i,sensor in enumerate(["alias_2tick","constant"]):
        t=np.arange(101)*2.
        blind=BlindQueryInput(*(np.zeros(len(t)) for _ in range(4)))
        o=np.arange(101)*8. if i==0 else np.zeros(101)
        heat=Heat(201+i,sensor,"synthetic",t,.5*np.arange(101),FullQueryInput(blind,o),{})
        yield Case(heat,4,sensor,"0",np.arange(101))
