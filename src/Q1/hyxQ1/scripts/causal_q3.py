"""Fold-trained spatial basis and stateless single-frame observation model."""
import numpy as np
from sklearn.utils.extmath import randomized_svd
from anomalies import detect_sensor_flags, estimate_working_noise_scale, HARD_COLUMNS
from reconstruct import COMMON, SplineAxis, design, fill_rows, scale, robust_weights, project_scores


def _heat_samples(h, count):
    rows = np.linspace(0,len(h.sequence)-1,count,dtype=int)
    x = h.intensity[rows].astype(float)
    flags,_ = detect_sensor_flags(h.intensity,h.wavelengths)
    bad = (flags[0]&HARD_COLUMNS)!=0
    valid = (x < 65535) & ~bad
    noise = estimate_working_noise_scale(x,valid)[:2]
    x = fill_rows(x,valid,h.wavelengths)
    return bad,noise,np.stack([np.interp(COMMON,h.wavelengths,row) for row in x])


class CausalSpectralProjector:
    def fit(self, train_heats, rank=16, samples_per_heat=96, *, sample_cache=None):
        if not train_heats:
            raise ValueError("At least one training heat is required")
        samples, noise, calibration = [], [], {}
        self.train_ids = [h.att_idx for h in train_heats]
        for h in train_heats:
            # Equal numbers per heat prevent duration from determining fold weights.
            if sample_cache is None:
                bad,dispersion,x = _heat_samples(h,samples_per_heat)
            else:
                key = (h.att_idx,h.provenance["source_sha256"],samples_per_heat)
                if key not in sample_cache:
                    sample_cache[key] = _heat_samples(h,samples_per_heat)
                bad,dispersion,x = sample_cache[key]
            group = h.heat_no[:2]
            calibration.setdefault(group,[]).append(bad)
            noise.append(dispersion)
            samples.extend(x)
        self.bad = {g:np.mean(v,axis=0)>=.5 for g,v in calibration.items()}
        self.grids = {h.heat_no[:2]:h.wavelengths.copy() for h in train_heats}
        self.noise = np.median(noise,axis=0)
        x = np.asarray(samples)
        mean = np.mean(x,axis=0)
        _,sing,vt = randomized_svd(x-mean,rank,n_iter=3,random_state=125)
        axis = SplineAxis(COMMON,.03)
        self.knots = axis.knots
        self.coeff = axis.fit(np.column_stack((mean,vt.T)))
        self.score_sd = np.maximum(sing/np.sqrt(len(x)),1.)
        return self._freeze()

    def _freeze(self):
        self.common = design(self.knots,COMMON)@self.coeff
        self.native = {}
        for group,wl in self.grids.items():
            use = (wl>=COMMON[0]) & (wl<=COMMON[-1]) & ~self.bad[group]
            self.native[group] = (use,design(self.knots,wl[use])@self.coeff)
        return self

    @classmethod
    def from_payload(cls,payload):
        """Restore one frozen fold without accessing training or test heats."""
        if not np.array_equal(payload["common_wl"],COMMON):
            raise ValueError("Unexpected common wavelength calibration")
        model = cls()
        model.train_ids = payload["train_ids"].tolist()
        for key in ("noise","score_sd","knots","coeff"):
            setattr(model,key,payload[key])
        model.grids = {key[10:]:payload[key] for key in payload if key.startswith("native_wl_")}
        model.bad = {g:payload["bad_"+g] for g in model.grids}
        return model._freeze()

    def transform_frame(self,raw_frame,native_wl,group):
        if group not in self.native or not np.array_equal(native_wl,self.grids[group]):
            raise ValueError("Native wavelength calibration is outside this training fold")
        use,M = self.native[group]
        y = np.asarray(raw_frame,float)[use]
        mean,V = M[:,0],M[:,1:]
        ok = np.isfinite(y)&(y<65535)
        sat = y>=65535
        obs = np.nan_to_num(y)
        sigma = scale(obs,*self.noise)
        weights = np.ones(len(y))
        scores = np.zeros(len(self.score_sd))
        for stage in ("initial","huber","tukey"):
            if stage != "initial":
                z = (obs-mean-V@scores)/np.hypot(sigma,.006*obs)
                weights = robust_weights(z, stage=="huber")
            scores,diag = project_scores(obs,V,mean,self.score_sd,sigma,weights,ok,sat,scores,
                                         sigma_c=scale(65535.,*self.noise))
        coverage = float(np.sum(ok&(weights>.05))/len(native_wl))
        diag.update(usable_band_coverage=coverage,low_confidence=bool(coverage<.7 or
                    diag["min_wing_singular"]<1 or not diag["solver_converged"]))
        return scores,self.common[:,0]+self.common[:,1:]@scores,diag

    def payload(self):
        payload = dict(knots=self.knots,coeff=self.coeff,score_sd=self.score_sd,
                       noise=self.noise,train_ids=np.asarray(self.train_ids),common_wl=COMMON)
        for group in self.grids:
            payload["native_wl_"+group] = self.grids[group]
            payload["bad_"+group] = self.bad[group]
        return payload

