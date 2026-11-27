"""Frozen offline estimators. Dynamic programs reject unreachable endpoints."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from numba import njit
from features_q0 import BlindQueryInput, transform, oxygen
from timebase_q0 import physical_clock

CONFIG = "q0c1-primitive2-band90-jump42-cow24-opt25"
BAND_S, JUMP_S = 90., 42.


@dataclass
class Fit:
    path: np.ndarray | None
    raw: np.ndarray | None = None
    status: str = "ok"
    seconds: float = 0.


def p0_clock_with_audit(q):
    try:
        clock = physical_clock(q.cum_o2)
    except ValueError as exc:
        return Fit(None, status=f"unresolved:{exc}"), None
    dv = np.diff(q.cum_o2[clock.updates])
    if not len(dv):
        status = "unresolved:constant"
    elif clock.scale_ambiguous or clock.scale_status in ("ambiguous", "unresolved"):
        status = "unresolved:tick_scale"
    elif np.std(dv) / np.mean(dv) < .015 and len(clock.updates) >= .95 * len(q.cum_o2):
        status = "unresolved:regular_tick_alias"
    elif np.any(clock.dt < .67):
        # The fitted fundamental implies a positive update shorter than even
        # the lower single-tick tolerance of the inherited PLC model.
        status = "unresolved:subfundamental_or_rate_change"
    elif clock.single.mean() < .35:
        status = "uncertain:low_single_fraction"
    elif np.max(clock.dt_hi - clock.dt_lo) > 5:
        status = "uncertain:wide_bracket"
    else:
        status = "conditional:local_tick_envelope"
    return Fit(clock.time, status=status), clock


@njit(nogil=True)
def _asymmetric(q, r, w, grid, band_s, jump_s, strength):
    n, m = len(q), len(r)
    steps = int(np.floor(jump_s / grid))
    if (n - 1) * steps < m - 1:
        return np.empty(0, np.int32)
    band = int(np.floor(band_s / grid))
    trace = np.full((n, 2*band+1), -1, np.int16)
    prev = np.full(m, np.inf)
    prev[0] = 0.
    penalty = np.empty(steps+1)
    for s in range(steps+1):
        d = abs(s*grid - (m-1)*grid/(n-1))
        penalty[s] = strength * (d*d if d <= 1.5 else 2.25 + 1.5*np.log1p(d-1.5))
    for i in range(1,n):
        cur = np.full(m,np.inf)
        center = int(round(i*(m-1)/(n-1)))
        lo = max(0,center-band)
        for j in range(lo, min(m,center+band+1)):
            best = np.inf
            for s in range(min(steps,j)+1):
                value = prev[j-s] + penalty[s]
                if value < best:
                    best = value
                    trace[i,j-lo] = s
            if best < np.inf:
                for d in range(q.shape[1]):
                    best += w[d]*(q[i,d]-r[j,d])**2
                cur[j] = best
        prev = cur
    if not np.isfinite(prev[-1]):
        return np.empty(0,np.int32)
    path = np.empty(n,np.int32)
    path[-1] = m-1
    for i in range(n-1,0,-1):
        lo = max(0,int(round(i*(m-1)/(n-1)))-band)
        path[i-1] = path[i] - trace[i,path[i]-lo]
    return path


@njit(nogil=True)
def _symmetric(q,r,w):
    n,m = len(q),len(r)
    prev = np.full(m+1,np.inf)
    prev[0] = 0.
    trace = np.empty((n,m), np.uint8)
    for i in range(n):
        cur = np.full(m+1,np.inf)
        for j in range(m):
            best, move = prev[j], 0
            if prev[j+1] < best:
                best, move = prev[j+1], 1
            if cur[j] < best:
                best, move = cur[j], 2
            for d in range(q.shape[1]):
                best += w[d]*(q[i,d]-r[j,d])**2
            cur[j+1], trace[i,j] = best, move
        prev = cur
    i,j = n-1,m-1
    path = np.zeros(n)
    count = np.zeros(n)
    while True:
        path[i] += j
        count[i] += 1
        if i==0 and j==0:
            break
        move = trace[i,j]
        if move != 2:
            i -= 1
        if move != 1:
            j -= 1
    path /= count
    path[0], path[-1] = 0.,m-1
    return path


@njit(nogil=True)
def _cow(q,r,w,grid,alpha):
    n,m = len(q),len(r)
    segments = min(24,n-1)
    knots = np.rint(np.linspace(0,n-1,segments+1)).astype(np.int32)
    nodes = np.unique(np.append(np.arange(0,m,max(1,int(round(4/grid)))), m-1))
    g = len(nodes)
    trace = np.full((segments+1,g),-1,np.int32)
    prev = np.full(g,-np.inf)
    prev[0] = 0.
    avg = (m-1)*grid/segments
    samples = 16
    for s in range(segments):
        cur = np.full(g,-np.inf)
        x = np.empty((samples,2))
        for l in range(samples):
            pos = knots[s]+(knots[s+1]-knots[s])*l/(samples-1)
            k = min(int(pos),n-2)
            x[l] = q[k]+(q[k+1]-q[k])*(pos-k)
        for k in range(g):
            end = nodes[k]
            if abs(end*grid-(s+1)*avg)>BAND_S or (s==segments-1 and end!=m-1):
                continue
            for b in range(k-1,-1,-1):
                start = nodes[b]
                span = (end-start)*grid
                if span > 2.375*avg:
                    break
                if span < .45*avg or not np.isfinite(prev[b]):
                    continue
                score = prev[b]
                for d in range(2):
                    sx=sy=sxx=syy=sxy=mse=0.
                    for l in range(samples):
                        pos = start+(end-start)*l/(samples-1)
                        j = min(int(pos),m-2)
                        y = r[j,d]+(r[j+1,d]-r[j,d])*(pos-j)
                        v = x[l,d]
                        sx+=v
                        sy+=y
                        sxx+=v*v
                        syy+=y*y
                        sxy+=v*y
                        mse+=(v-y)**2
                    denom=np.sqrt(max(0.,sxx-sx*sx/samples)*max(0.,syy-sy*sy/samples))
                    corr=(sxy-sx*sy/samples)/denom if denom>1e-8 else 0.
                    score+=w[d]*(corr-alpha*mse/samples)
                if score>cur[k]:
                    cur[k],trace[s+1,k]=score,b
        prev=cur
    if not np.isfinite(prev[-1]):
        return np.empty(0)
    k=g-1
    y=np.empty(segments+1)
    for s in range(segments,0,-1):
        y[s]=grid*nodes[k]
        k=trace[s,k]
    y[0]=0.
    return np.interp(np.arange(n).astype(np.float64),knots.astype(np.float64),y)


def invvar(v):
    weights = 1 / np.maximum(v, 2e-4)
    return weights / weights.sum()


def dtw(q, r, v, t, strength):
    if len(q) < 2 or len(t) < 2:
        return Fit(None, status="infeasible:insufficient_support")
    idx = _asymmetric(np.ascontiguousarray(q), np.ascontiguousarray(r), invvar(v),
                      t[1], BAND_S, JUMP_S, strength)
    return Fit(t[idx]) if len(idx) else Fit(None,status="infeasible:endpoint")


def inverse(o, tpl):
    levels, first, counts = np.unique(tpl.x[:,0], return_index=True, return_counts=True)
    middle = (tpl.t[first] + tpl.t[first+counts-1])/2
    path = np.interp(o,levels,middle)
    path[0],path[-1] = 0.,tpl.t[-1]
    return Fit(path)


def blend(a,b,weight):
    if a.path is None or b.path is None:
        return Fit(None,status="infeasible:component")
    raw = a.path + weight*(b.path-a.path)
    return Fit(np.maximum.accumulate(raw),raw)


def timed(fn,*args):
    start=perf_counter()
    fit=fn(*args)
    fit.seconds=perf_counter()-start
    return fit


def cow(q,r,v,t,alpha):
    if len(q) < 2 or len(t) < 2:
        return Fit(None, status="infeasible:insufficient_support")
    path=_cow(q,r,invvar(v),t[1],alpha)
    return Fit(path) if len(path) else Fit(None,status="infeasible:knots")


def blind_align(q: BlindQueryInput, tpl):
    if type(q) is not BlindQueryInput:
        raise TypeError("Expected compact blind query")
    prep_start = perf_counter()
    x,scaling=transform(q,tpl.scales)
    prep_time = perf_counter() - prep_start
    t,R,v=tpl.t,tpl.x,tpl.var
    fits={"B0_RowLinear":timed(lambda: Fit(np.linspace(0,t[-1],len(q.co))))}
    for name,cols in [("Gas_DTW",slice(0,2)),("Opt_DTW",slice(2,4)),("P1_Blind",slice(0,4))]:
        rc=slice(cols.start+1,cols.stop+1)
        fits[name]=timed(dtw,x[:,cols],R[:,rc],v[rc],t,.005)
    for alpha,name in [(0.,"P2a_COW_Pure"),(2.5,"P2a_COW_Anchored")]:
        fits[name]=timed(cow,x[:,:2],R[:,1:3],v[1:3],t,alpha)
    gas,opt=fits["Gas_DTW"],fits["Opt_DTW"]
    fits["P2b_Blind"]=timed(blend,gas,opt,.25)
    fits["P2b_Blind"].seconds+=gas.seconds+opt.seconds
    for name, fit in fits.items():
        if name != "B0_RowLinear":
            fit.seconds += prep_time
    return fits,scaling


def align_all(q,tpl):
    fits,scaling=blind_align(q.blind,tpl)
    fits["P0_IVS_Clock"]=timed(lambda: p0_clock_with_audit(q)[0])
    o=oxygen(q)
    full_names=("O2_Template_Inv","O2_Only_DTW","P1_SC_WMDTW","Symmetric_DTW","P2b_Full")
    if o is None:
        fits.update({name:Fit(None,status="unresolved:oxygen_span") for name in full_names})
        return fits,scaling
    t,R,v=tpl.t,tpl.x,tpl.var
    x,_=transform(q.blind,tpl.scales)
    joint=np.column_stack((o,x[:,:2]))
    fits["O2_Template_Inv"]=timed(inverse,o,tpl)
    fits["O2_Only_DTW"]=timed(dtw,o[:,None],R[:,:1],v[:1],t,2e-6)
    fits["P1_SC_WMDTW"]=timed(dtw,joint,R[:,:3],v[:3],t,5e-5)
    fits["Symmetric_DTW"]=timed(lambda: Fit(t[1]*_symmetric(joint,R[:,:3],invvar(v[:3]))))
    def fuse():
        o2,gas=fits["O2_Only_DTW"],fits["Gas_DTW"]
        if o2.path is None or gas.path is None:
            return Fit(None,status="infeasible:component")
        energy=np.gradient(R[:,:3],t,axis=0)**2/np.maximum(v[:3],1e-4)
        gas_energy=energy[:,1:].sum(axis=1)
        wg=np.minimum(.20,gas_energy/np.maximum(energy[:,0]+gas_energy,1e-12))
        return blend(o2,gas,np.interp(o2.path,t,wg))
    fits["P2b_Full"]=timed(fuse)
    fits["P2b_Full"].seconds+=fits["Gas_DTW"].seconds+fits["O2_Only_DTW"].seconds
    return fits,scaling
