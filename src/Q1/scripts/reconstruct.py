"""Native-coordinate cubic splines, robust low-rank fits and censored projection."""
import numpy as np
from numba import njit
from scipy import sparse
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import label, find_objects
from scipy.sparse.linalg import splu
from scipy.special import log_ndtr
from sklearn.utils.extmath import randomized_svd
from anomalies import (HARD_COLUMNS, fill_rows, detect_sensor_flags, detect_tier3_frame_advisory,
                       detect_routeA_protected_hampel, estimate_working_noise_scale)

COMMON = np.linspace(340.535, 1023.303, 2047)


class SplineAxis:
    """Full-resolution cubic basis and a spacing-adjusted second derivative penalty."""
    def __init__(self, x, penalty, weights=None):
        x = np.asarray(x, float)
        self.knots = np.r_[np.repeat(x[0],4), x[2:-2], np.repeat(x[-1],4)]
        self.B = design(self.knots,x)
        weights = np.ones(len(x)) if weights is None else np.asarray(weights,float)
        self.bt = self.B.T.multiply(weights).tocsc()
        greville = np.convolve(self.knots[1:-1], np.ones(3)/3, mode="valid")
        spacing = np.diff(greville) / np.median(np.diff(x))
        l, r = spacing[:-1], spacing[1:]
        scale = 2/(l+r)
        self.D = sparse.diags([scale/l,-scale*(1/l+1/r),scale/r], [0,1,2],
                              shape=(len(x)-2,len(x)),format="csr")
        system = self.bt @ self.B + penalty*(self.D.T @ self.D)
        # Duplicate endpoints supply no independent slope. Tie unsupported
        # outer control coefficients to the nearest supported control.
        lo,hi = np.flatnonzero(weights>0)[[0,-1]]
        self.expand = None
        if lo or hi<len(x)-1:
            ids = np.arange(len(x))
            self.expand = sparse.csr_matrix((np.ones(len(x)),(ids,np.clip(ids,lo,hi)-lo)),
                                            shape=(len(x),hi-lo+1))
            system = self.expand.T@system@self.expand
            self.bt = self.expand.T@self.bt
        self.factor = splu(system.tocsc())

    def fit(self, y):
        coeff = self.factor.solve(np.asfortranarray(self.bt @ y))
        return coeff if self.expand is None else self.expand@coeff


def design(knots,x):
    return BSpline.design_matrix(np.atleast_1d(x),knots,3,extrapolate=False)


def _evaluate(m,t,w,s,route):
    bt = design(m[f"knots_t_{s}"],t)
    bw = design(m["knots_w"],w)
    if route == "B":
        return (bt @ m[f"alpha_{s}"]) @ (bw @ m["beta"]).T
    return (bw @ (bt @ m[f"C_2d_{s}"]).T).T


def evaluate_routeB(model_payload,t_query,wl_query,seg_id):
    if str(model_payload.get("temporal_basis", "")) == "hermite_bezier_c1":
        nodes = model_payload[f"t_nodes_{seg_id}"]
        values = model_payload[f"alpha_nodes_{seg_id}"]
        derivs = model_payload[f"alpha_derivs_{seg_id}"]
        t = np.atleast_1d(np.asarray(t_query, float))
        if not np.isfinite(t).all() or np.any((t < nodes[0]) | (t > nodes[-1])):
            raise ValueError("Time query outside the segment")
        left = np.clip(np.searchsorted(nodes, t, side="right") - 1, 0, len(nodes)-2)
        dt = (nodes[left+1] - nodes[left])[:, None]
        u = (t-nodes[left])[:, None]/dt
        a = 1-u
        scores = (a*a*(1+2*u)*values[left] + u*u*(3-2*u)*values[left+1]
                  + dt*u*a*(a*derivs[left]-u*derivs[left+1]))
        return scores @ (design(model_payload["knots_w"],wl_query) @ model_payload["beta"]).T
    return _evaluate(model_payload,t_query,wl_query,int(seg_id),"B")


def evaluate_routeA(model_payload,t_query,wl_query,seg_id):
    return _evaluate(model_payload,t_query,wl_query,int(seg_id),"A")


def project_scores(y, V, mean, score_sd, sigma, weights, observed, censored,
                   initial, threshold=65535., sigma_c=270., prior_strength=1., conditioned=True):
    """Exact convex censored Gaussian MAP in prior-whitened score coordinates."""
    basis = V*score_sd
    A = basis[observed]*(np.sqrt(weights[observed])/sigma[observed])[:,None]
    target = ((y-mean)[observed]*np.sqrt(weights[observed])/sigma[observed])
    gram = A.T@A
    # Eigenvalues of A.T A are squared singular values of surviving weighted wings.
    ev, rotation = np.linalg.eigh(gram)
    sv = np.sqrt(np.maximum(ev,0))
    # A direction with under 1% of the leading wing's sensitivity receives
    # progressively stronger prior precision. Retain every supported direction.
    limit = max(1., .01*sv[-1])
    precision = prior_strength*(1. + (np.maximum(0., limit**2-ev) if conditioned else np.zeros_like(ev)))
    h0 = gram + (rotation*precision)@rotation.T
    rhs = A.T@target
    z = cho_solve(cho_factor(h0),rhs)
    wing_only = z.copy()
    D = basis[censored]/sigma_c
    offset = (mean[censored]-threshold)/sigma_c
    def loss(z):
        return .5*z@h0@z-rhs@z-np.sum(log_ndtr(D@z+offset))
    converged = True
    if len(D):
        for it in range(40):
            q = D@z+offset
            mills = np.exp(-.5*q*q-.5*np.log(2*np.pi)-log_ndtr(q))
            grad = h0@z-rhs-D.T@mills
            hess = h0+D.T@((mills*np.maximum(0.,mills+q))[:,None]*D)
            step = cho_solve(cho_factor(hess),grad)
            dec = grad@step
            if dec < 1e-8:
                break
            rate = 1.
            before = loss(z)
            while rate > 1e-8 and loss(z-rate*step) > before-1e-4*rate*dec:
                rate *= .5
            z -= rate*step
        else:
            converged = False
    diag = dict(basis_cond_number=float(sv[-1]/max(sv[0],1e-12)),
                min_wing_singular=float(sv[0]), max_wing_singular=float(sv[-1]),
                weak_directions=int((sv<limit).sum()), solver_converged=converged)
    if censored.any():
        diag["wing_only_max"] = float(np.max(mean[censored]+basis[censored]@wing_only))
        diag["initial_max"] = float(np.max(mean[censored]+V[censored]@initial))
    return z*score_sd,diag


def prepare(I,wl,seg):
    flags, meta = detect_sensor_flags(I,wl)
    events = []
    for s in np.unique(seg):
        rows = np.flatnonzero(seg==s)
        marked, local = detect_tier3_frame_advisory(I[rows],wl)
        flags[rows[marked]] |= 32
        for event in local:
            event["frame_idx"] = int(rows[event["frame_idx"]])
        events.extend(local)
    return flags,dict(sensor=meta, advisory_events=events)


def scale(y,s0,g):
    return np.sqrt(s0*s0+g*np.maximum(y,0))


def robust_weights(z, huber=False):
    az = np.abs(z)
    if huber:
        return np.minimum(1., 1.8/np.maximum(az,1e-12))
    return np.maximum(0., 1.-(np.minimum(az,5.5)/5.5)**2)**2


@njit
def complete_iterate(current, fitted, y, ok, local_scale, col_scale, huber):
    """Fused robust completion avoids several full-size residual/weight temporaries."""
    for i in range(y.shape[0]):
        for j in range(y.shape[1]):
            value = fitted[i,j]
            if ok[i,j]:
                residual = y[i,j]-value
                z = abs(residual/local_scale[i,j])
                if huber:
                    weight = min(1.,1.8/max(z,1e-12))
                else:
                    weight = (1.-(min(z,5.5)/5.5)**2)**2
                value += weight*residual
            current[i,j] = value/col_scale[j]


@njit
def coarse_reference(x):
    """Median of five spectral neighbors. The two edges use inward support below."""
    coarse = np.empty_like(x)
    for i in range(x.shape[0]):
        for j in range(18,x.shape[1]-18):
            a,b,c,d,e = x[i,j-18],x[i,j-10],x[i,j],x[i,j+10],x[i,j+18]
            a,b = min(a,b),max(a,b)
            d,e = min(d,e),max(d,e)
            a,d = min(a,d),max(a,d)
            b,e = min(b,e),max(b,e)
            coarse[i,j] = max(min(b,d),min(c,max(b,d)))
    return coarse


def fit_uncensored_scores(scores,V,score_sd,y,ok,sigma,local_scale,indices):
    """Batch the symmetric normal equations, reusing the basis cross-products."""
    rank = V.shape[1]
    a,b = np.triu_indices(rank)
    products = np.ascontiguousarray((V[:,a]*V[:,b]))
    ridge = np.diag_indices(rank)
    for start in range(0,len(indices),96):
        rows = indices[start:start+96]
        obs = np.nan_to_num(y[rows])
        precision = ok[rows]/sigma[rows]**2
        dispersion = local_scale[rows]
        u = scores[rows]
        gram = np.empty((len(rows),rank,rank))
        for huber in (True,False):
            weights = precision*robust_weights((obs-u@V.T)/dispersion,huber)
            packed = weights@products
            gram[:,a,b] = gram[:,b,a] = packed
            gram[:,ridge[0],ridge[1]] += 1/score_sd**2
            rhs = (weights*obs)@V
            u = np.linalg.solve(gram,rhs[:,:,None])[:,:,0]
        scores[rows] = u


def longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return int(np.max(edges[1::2]-edges[::2],initial=0))


def temporal(m, scores, t, seg, lam, route):
    m.pop("temporal_basis",None)
    for s in np.unique(seg):
        rows = seg==s
        axis = SplineAxis(t[rows],lam)
        m[f"knots_t_{s}"] = axis.knots
        m[f"alpha_{s}" if route=="B" else f"C_2d_{s}"] = axis.fit(scores[rows])


def grid(m,route,wl):
    evaluate = evaluate_routeB if route=="B" else evaluate_routeA
    t_axis = m["t_phys"] if "t_phys" in m else m["t_nominal"]
    return np.vstack([evaluate(m,t_axis[m["segment_id"]==s],wl,s)
                      for s in np.unique(m["segment_id"])])


def certify_temporal_surface(m):
    """Preserve the smoothed nodal scores and certify all tensor-product controls."""
    n_limited = 0
    min_control = np.inf
    t_axis = m["t_phys"] if "t_phys" in m else m["t_nominal"]
    for s in np.unique(m["segment_id"]):
        t = t_axis[m["segment_id"] == s]
        spline = BSpline(m[f"knots_t_{s}"], m[f"alpha_{s}"], 3, extrapolate=False)
        nodes = spline(t)
        derivs = spline.derivative()(t)
        control = nodes @ m["beta"].T
        if control.min() < -1e-9:
            raise ValueError(f"Negative nodal wavelength control in segment {s}: {control.min()}")
        slope = derivs @ m["beta"].T
        step = np.diff(t)[:, None]/3
        theta = np.ones(len(t))
        for rows, distance in ((slice(None,-1), step), (slice(1,None), -step)):
            delta = distance*slope[rows]
            ratios = np.divide(np.maximum(control[rows],0), -delta,
                               out=np.full_like(delta,np.inf), where=delta<0)
            theta[rows] = np.minimum(theta[rows], ratios.min(axis=1))
        limited = theta < 1
        theta[limited] *= 1-1e-12
        derivs *= theta[:, None]
        slope = derivs @ m["beta"].T
        min_control = min(min_control, float(control.min()),
                          float(np.min(control[:-1]+step*slope[:-1])),
                          float(np.min(control[1:]-step*slope[1:])))
        n_limited += int(limited.sum())
        m[f"t_nodes_{s}"], m[f"alpha_nodes_{s}"], m[f"alpha_derivs_{s}"] = t,nodes,derivs
    if min_control < -1e-9:
        raise ArithmeticError(f"Invalid Bezier control: {min_control}")
    m.update(temporal_basis="hermite_bezier_c1", n_slope_limited_frames=n_limited,
             minimum_bezier_control=min_control)


def confirmed_patches(work, ok, seg, s0, g):
    """Find short-lived paired spectral steps, then check two independent predictions."""
    confirmed = np.zeros_like(ok)
    for s in np.unique(seg):
        rows = np.flatnonzero(seg == s)
        x = work[rows[0]:rows[-1]+1] if rows[-1]-rows[0]+1==len(rows) else work[rows]
        # A sharp discontinuity must recur at the same channel on adjacent frames.
        # Subtract the persistent spectral gradient to protect emission-line flanks.
        brightness = np.maximum(np.median(x, axis=1), 1.)
        grad = np.diff(x, axis=1)
        grad -= brightness[:,None]*np.median(grad[::3]/brightness[::3,None], axis=0)
        thresh = 8*np.sqrt(2*s0*s0+g*(x[:,:-1]+x[:,1:]))
        active = np.abs(grad)>thresh
        repeat = active[:-1] & active[1:] & (np.signbit(grad[:-1]) == np.signbit(grad[1:]))
        edges = np.zeros_like(active)
        edges[1:] |= repeat
        edges[:-1] |= repeat
        candidates = np.zeros(x.shape,dtype=np.int8)
        for i in np.flatnonzero(edges.any(axis=1)):
            js = np.flatnonzero(edges[i])
            for left,right in zip(js[:-1],js[1:]):
                if 4 <= right-left <= 64 and grad[i,left]*grad[i,right]<0:
                    candidates[i,left+1:right+1] = np.sign(grad[i,left])
        positive, _ = label(candidates>0)
        negative, _ = label(candidates<0)
        boxes = [(sign,box) for sign,groups in ((1,positive),(-1,negative))
                 for box in find_objects(groups)]
        for sign,box in boxes:
            frames, band = box
            if band.stop-band.start>64:
                continue
            # Disjoint temporal references: nearest outside frames for the
            # median shape, more distant frames for the wing-fitted score model.
            first,last = max(0,frames.start-2),min(len(x),frames.stop+2)
            before = np.arange(max(0,first-8),first)
            after = np.arange(last,min(len(x),last+8))
            near = np.r_[before[-2:], after[:2]]
            far = np.r_[before[:-2], after[2:]]
            if not len(near) or len(far)<2:
                continue
            band_ids = np.arange(band.start,band.stop)
            wings = np.r_[max(0,band.start-48):band.start,band.stop:min(x.shape[1],band.stop+48)]
            reference = np.median(x[near]/brightness[near,None],axis=0)
            # Two local spectral modes plus an offset. No suspected cell
            # participates in the row's score estimate.
            _,_,basis = np.linalg.svd(x[far][:,np.r_[wings,band_ids]],full_matrices=False)
            modes = np.column_stack((np.ones(len(wings)+len(band_ids)),basis[:2].T))
            for i in range(first,last):
                good = ok[rows[i],wings] & (candidates[i,wings]==0)
                if good.sum()<6:
                    continue
                coeff = np.linalg.lstsq(modes[:len(wings)][good],x[i,wings[good]],rcond=None)[0]
                spatial = modes[len(wings):] @ coeff
                temporal_ref = reference[band]*brightness[i]
                # Correct local continuum level using only flanking observations.
                temporal_ref += np.median(x[i,wings[good]]-reference[wings[good]]*brightness[i])
                delta = x[i,band]-spatial
                jump = np.median(delta)
                noise = np.median(scale(spatial,s0,g))
                if (sign*jump>8*noise and np.median(abs(delta-jump))<.25*abs(jump)
                        and np.median(abs(spatial-temporal_ref))<.35*abs(jump)):
                    # Growth through a missing boundary observation requires both
                    # opposing edge jumps in that frame, measured over its flanks.
                    flank = 3
                    left = x[i,max(0,band.start-flank):band.start]
                    right = x[i,band.stop:band.stop+flank]
                    if left.size and right.size and min(
                        sign*(np.median(x[i,band][:flank])-np.median(left)),
                        sign*(np.median(x[i,band][-flank:])-np.median(right))
                    ) > .4*abs(jump):
                        confirmed[rows[i],band] |= ok[rows[i],band]
    return confirmed


def _payload(wl,t,seg,flags,knots):
    ranges = [np.flatnonzero(seg==s)[[0,-1]] for s in np.unique(seg)]
    return dict(wavelengths=wl,t_phys=t,segment_id=seg,flags=flags,knots_w=knots,
                segment_ranges=np.asarray(ranges),common_grid_wl=COMMON)


def fit_routeB_rflr_bspline(I, wavelengths, t, segment_id, *, rank=20, mask_secondary=False,
                            exclude_cols=(), prepared=None, ceiling=65535., lam_t=.0005,
                            lam_w=.03, prior_strength=1., common=True, nodal_only=False,
                            repair_patches=True):
    y = np.asarray(I,float)
    wl, seg = wavelengths,segment_id
    flags, meta = prepare(y,wl,seg) if prepared is None else prepared
    flags, meta = flags.copy(), dict(meta)
    bad = (flags[0] & (HARD_COLUMNS | (8 if mask_secondary else 0))) != 0
    bad[list(exclude_cols)] = True
    limits = np.broadcast_to(ceiling, (len(y),))
    sat = np.isfinite(y) & (y>=limits[:,None])
    ok = np.isfinite(y) & ~bad & ~sat
    s0,g,noise = estimate_working_noise_scale(y,ok)
    work = fill_rows(y,ok,wl)
    n_patch_excluded = 0
    if repair_patches:
        repair = confirmed_patches(work,ok,seg,s0,g)
        if repair.any():
            n_patch_excluded = int(repair.sum())
            ok &= ~repair
            work = fill_rows(y,ok,wl)
            flags[repair] |= 16
    # Local reference spans a 15-channel injected block. Winsorization is
    # discarded after initialization. Shape-aligned frame ratios protect lines.
    coarse = coarse_reference(work)
    # At the boundary use inward support. Copying the measurement into its
    # own reference would make every edge block invisible to initialization.
    for j in range(18):
        coarse[:,j] = np.median(work[:,j+18:j+35:4],axis=1)
        coarse[:,-j-1] = np.median(work[:,work.shape[1]-j-36:work.shape[1]-j-18:4],axis=1)
    # A repeatable narrow emission line is part of the local reference.
    # Use only the initialization sample to estimate its typical contrast and
    # within-heat spread. An isolated 3x15 corruption cannot set that median.
    ratio = work[::3]/np.maximum(coarse[::3],1)
    typical = np.median(ratio,axis=0)
    spread = 1.5*np.median(abs(ratio-typical),axis=0)
    coarse *= typical
    tol = 6*scale(coarse,s0,g)+(.025+4*spread)*np.abs(coarse)
    start = coarse+np.clip(work-coarse,-tol,tol)
    # Scale columns for heteroscedastic low-rank completion.
    col_scale = scale(np.median(work,axis=0),s0,g)
    seed = start/col_scale
    current = seed.copy()
    del start,coarse,tol
    sigma = scale(work,s0,g)
    local_scale = np.hypot(sigma,.006*work)
    ranks = sorted(set(min(k,rank,min(y.shape)-1) for k in (4,10,rank)))
    train = np.count_nonzero(sat,axis=1)<=8
    if train.sum()<max(ranks)+2:
        train = np.ones(len(y),bool)
    previous = 0
    for k in ranks:
        if previous:
            # Extend the old fit by the strongest unexplained directions of
            # the screened initialization. Otherwise redescending weights at
            # rank four can permanently exclude real modes before rank grows.
            innovation = seed-(seed@VT.T)@VT
            _,_,extra = randomized_svd(innovation[train],k-previous,n_iter=2,random_state=1702)
            current += (innovation@extra.T)@extra
        for huber in (True,False):
            _,_,VT = randomized_svd(current[train],k,n_iter=2,random_state=1701)
            spatial = VT.T*col_scale[:,None]
            scores = current@VT.T
            fitted = scores@spatial.T
            complete_iterate(current,fitted,y,ok,local_scale,col_scale,huber)
        previous = k
    waxis = SplineAxis(wl,lam_w,~bad)
    beta = waxis.fit(spatial)
    V = waxis.B @ beta
    # Match the temporal scores to the smoothed basis, by robust weighted LS.
    # Gram matrices batched by frame to bound working memory.
    score_sd = np.maximum(np.sqrt(np.mean(scores**2,axis=0)),1e-8)
    frame_diag = []
    saturated_state = []
    has_censor = (sat & ~bad).any(axis=1)
    fit_uncensored_scores(scores,V,score_sd,y,ok,sigma,local_scale,np.flatnonzero(~has_censor))
    for i in np.flatnonzero(has_censor):
        i = int(i)
        valid = ok[i]
        obs = np.nan_to_num(y[i])
        censor = sat[i] & ~bad
        sig = sigma[i]
        initial = scores[i].copy()
        for huber in (True,False):
            # Re-open the surviving wings after the spatial step. A bad initial
            # clipped-row projection can otherwise give most good wings zero weight.
            w = robust_weights((obs-V@scores[i])/local_scale[i],huber)
            scores[i],diag = project_scores(obs,V,np.zeros(len(wl)),score_sd,sig,w,
                                            valid,censor,scores[i],limits[i],scale(limits[i],s0,g),prior_strength)
        diag["initial_max"] = float(np.max(V[censor]@initial))
        diag.update(frame_idx=i,n_sat=int(censor.sum()),longest_run=longest(censor),
                    unsat_coverage=float(valid.mean()),usable_band_coverage=float(np.mean(valid&(w>.05))),
                    pre_stepB_max=float((V[censor]@scores[i]).max()))
        frame_diag.append(diag)
        saturated_state.append((i,w,sig.copy(),valid.copy(),censor.copy()))
    residual = np.where(ok,y-scores@V.T,0.)
    final_w = robust_weights(residual/local_scale)
    low_weight_mask = (final_w < .05) & ok
    flags[low_weight_mask] |= 16
    m = _payload(wl,t,seg,flags,waxis.knots)
    m["beta"] = beta
    m.update(lam_t=lam_t,lam_w=lam_w,rank=rank,prior_strength=prior_strength)
    temporal(m,scores,t,seg,lam_t,"B")
    if not nodal_only:
        certify_temporal_surface(m)
    m["reconstructed"] = grid(m,"B",wl)
    for d,(_,_,_,_,censor) in zip(frame_diag,saturated_state):
        pred = m["reconstructed"][d["frame_idx"],censor]
        limit = limits[d["frame_idx"]]
        d.update(post_stepB_max=float(pred.max()),sub_threshold_count=int((pred<limit).sum()),
                 max_deficit_sigma=float(max(0.,limit-pred.min())/scale(limit,s0,g)))
    if common:
        m["common_grid_I"] = grid(m,"B",COMMON)
    meta.update(
        noise=dict(sigma0=s0,g=g,**noise),
        saturated_frames=frame_diag,
        bit16_decomposition=dict(
            patch_exclusions=n_patch_excluded,
            low_robust_weight=int(low_weight_mask.sum()),
            total_bit16=int(np.count_nonzero(flags & 16)),
        ),
    )
    state = dict(scores=scores,V=V,score_sd=score_sd,saturated=saturated_state)
    return m,meta,state


def fit_routeA_tensor_bspline(I,wavelengths,t,segment_id,*,prepared=None,ceiling=65535.,
                             lam_t=.0005,lam_w=.15,common=True,irls=False):
    y = np.asarray(I,float)
    wl,seg = wavelengths,segment_id
    flags,meta = prepare(y,wl,seg) if prepared is None else prepared
    flags = flags.copy()
    bad = (flags[0]&HARD_COLUMNS)!=0
    axis = SplineAxis(wl,lam_w,~bad)
    m = _payload(wl,t,seg,flags,axis.knots)
    m.update(lam_t=lam_t,lam_w=lam_w,irls=irls)
    for s in np.unique(seg):
        rows = np.flatnonzero(seg==s)
        x = y[rows]
        local_flags = flags[rows].copy()
        sat = x>=np.broadcast_to(ceiling,(len(y),))[rows,None]
        local_flags[sat] |= 1
        spikes = detect_routeA_protected_hampel(x,wl,local_flags)
        local_flags[spikes] |= 16
        flags[rows] = local_flags
        ok = np.isfinite(x) & ~bad & ~sat & ~spikes
        filled = fill_rows(x,ok,wl)
        # Use same-segment temporal support only for wide contiguous plateaus.
        wide = np.array([longest(v)>=16 for v in sat])
        if wide.any():
            fixed = fill_rows(x.T,ok.T,t[rows]).T
            change = wide[:,None] & sat
            filled[change] = fixed[change]
        ta = SplineAxis(t[rows],lam_t)
        def tensor(z):
            return ta.fit(axis.fit(z.T).T)
        coeff = tensor(filled)
        if irls:
            # Full-resolution tensor P-spline Huber MM: minimize masked Huber
            # loss + separable quadratic penalty by a unit-weight majorizer.
            for _ in range(8):
                pred = (axis.B @ (ta.B@coeff).T).T
                resid = np.where(ok,x-pred,0.)
                wt = robust_weights(resid/np.sqrt(400+np.maximum(pred,0)),True)
                coeff = tensor(pred+wt*resid)
        m[f"knots_t_{s}"] = ta.knots
        m[f"C_2d_{s}"] = coeff
    m["reconstructed"] = grid(m,"A",wl)
    if common:
        m["common_grid_I"] = grid(m,"A",COMMON)
    return m,dict(meta)

