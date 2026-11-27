import sys
sys.dont_write_bytecode = True

import numpy as np

from features_q3 import COMPACT_V2,calibration,trajectory
from models_q3 import (A_BASE,A_MAIN,A_BLEND,B_O2,B_BASE,B_MAIN,MOE,RIDGES,RESIDUAL,
    GATES,BLENDS,OBSERVERS,OBSERVER_PERIODS,SOFT_MODE,OXYGEN_RIDGES,Linear,Expert,Bundle,
    stack,ridge,hgb,signature,distances,ensemble,lookbacks,observe_per_gas,masked_gas,scheduled)


def rmse(y,p):
    return np.sqrt(np.mean((y-p)**2,axis=0))


def combine_linear(models, alphas):
    return Linear(np.column_stack([models[a].coef[:,g] for g,a in enumerate(alphas)]),
                  np.array([models[a].offset[g] for g,a in enumerate(alphas)]))


class OxygenFits:
    """Tune within the supplied heats, also when forming each cross-fitted residual."""
    def __init__(self, features, targets, rows, allrows):
        self.x,self.y,self.rows,self.allrows = features,targets,rows,allrows
        self.models,self.choices,self.loss = {},{},{}

    def grid(self, ids):
        if ids not in self.models:
            x,w = stack([self.x[i][self.rows[i]] for i in ids])
            y = np.vstack([self.y[i][self.rows[i]] for i in ids])
            self.models[ids] = {a:ridge(x,y,w,a) for a in OXYGEN_RIDGES}
        return self.models[ids]

    def tuned(self, ids):
        if ids not in self.choices:
            losses = []
            for v in ids:
                train = tuple(i for i in ids if i!=v)
                key = (train,v)
                if key not in self.loss:
                    rows = self.allrows[v]
                    x,y = self.x[v][rows],self.y[v][rows]
                    self.loss[key] = [rmse(y,np.maximum(0.,m.predict(x))) for m in self.grid(train).values()]
                losses.append(self.loss[key])
            best = np.argmin(np.mean(losses,axis=0),axis=0)
            self.choices[ids] = tuple(OXYGEN_RIDGES[j] for j in best)
        return combine_linear(self.grid(ids),self.choices[ids])

    def residuals(self, ids):
        parts = []
        for i in ids:
            model = self.tuned(tuple(j for j in ids if i!=j))
            rows = self.rows[i]
            parts.append(self.y[i][rows]-model.predict(self.x[i][rows]))
        return np.vstack(parts)


class FoldTraining:
    """All target arrays in this object use one outer fold's frozen Q2 parameters."""
    def __init__(self,streams,bases,oxygen,alignment,outer,plug):
        self.raw,self.bases,self.o=streams,bases,oxygen
        self.outer,self.plug=outer,plug
        self.train=tuple(i for i in streams if i!=outer)
        self.y={}
        self.rows={}
        self.allrows={}
        self.source={}
        for i in streams:
            target=alignment.target(i,0,plug)
            self.y[i]=target["y"]
            self.allrows[i]=np.flatnonzero(target["ok"])
            # Fixed systematic subsampling of training rows only. Score every eligible row.
            self.rows[i]=self.allrows[i][::2]
            self.source[i]={m:lookbacks(streams[i]["oxygen"] if m=="B+C" else np.zeros(len(bases[i])),
                plug["tau0"],plug["V_eff"],plug["q0"],m=="B+C") for m in ("A+C","B+C")}
            self.source[i]["MoE+C"]=self.source[i]["A+C"]
        self.experts={}
        self.epred={}
        self.oxygen_fits=OxygenFits(self.o,self.y,self.rows,self.allrows)

    def block(self,arrays,ids):
        return stack([arrays[i][self.rows[i]] for i in ids])

    def expert(self,i):
        if i not in self.experts:
            b=calibration([self.bases[i]])
            x=trajectory(self.bases[i],b)[self.rows[i]]
            y=self.y[i][self.rows[i]]
            w=np.ones(len(x))
            self.experts[i]=Expert(i,b,hgb(x,y,w),ridge(x,y,w,300.),signature(self.bases[i]))
        return self.experts[i]

    def expert_output(self,i,v):
        if (i,v) not in self.epred:
            e=self.expert(i)
            x=trajectory(self.bases[v],e.bounds)
            self.epred[i,v]=(e.tree.predict(x),np.maximum(0.,e.linear.predict(x)))
        return self.epred[i,v]

    def fit(self,ids,v,final=None):
        assert v not in ids and self.outer not in ids
        bounds=calibration([self.bases[i] for i in ids])
        a={i:trajectory(self.bases[i],bounds) for i in (*ids,v)}
        x,w=self.block(a,ids)
        y,_=self.block(self.y,ids)
        val=a[v]
        tree=hgb(x,y,w)
        pooled=tree.predict(val)
        ridges={alpha:ridge(x,y,w,alpha) for alpha in (RIDGES if final is None else [final["ridge"]])}
        rp={alpha:np.maximum(0.,r.predict(val)) for alpha,r in ridges.items()}
        o=self.oxygen_fits.tuned(ids)
        yp=o.predict(self.o[v])
        err=self.oxygen_fits.residuals(ids)
        residuals={alpha:ridge(x[:,COMPACT_V2],err,w,alpha)
                   for alpha in (RESIDUAL if final is None else set(final["residual"]))}
        bp={alpha:np.maximum(0.,yp+r.predict(val[:,COMPACT_V2])) for alpha,r in residuals.items()}
        experts=[self.expert(i) for i in ids]
        scale=np.std(np.vstack([e.signature[::8] for e in experts]),axis=0).clip(.001)
        dist=distances(signature(self.bases[v]),experts,scale)
        ep=np.stack([self.expert_output(i,v)[0] for i in ids],axis=1)
        if final is None:
            return dict(pool=pooled,ridge=rp,stage=bp,ep=ep,dist=dist,
                        scale=np.sqrt(np.average((y-np.average(y,axis=0,weights=w))**2,axis=0,weights=w)).clip(.01))
        ra,rs=final["ridge"],final["residual"]
        temp,lam=np.asarray(final["gate"]).T
        blend=final["blend"]
        additive=ridge(np.column_stack((self.block(self.o,ids)[0],x)),y,w,300.)
        avg,weights,spread=ensemble(ep,dist,temp)
        bundle=Bundle(bounds,tree,ridges[ra],o,combine_linear(residuals,rs),additive,blend,experts,scale,
                      temp,lam,self.plug,final["observer"])
        preds={A_BASE:rp[ra],A_MAIN:pooled,A_BLEND:blend*pooled+(1-blend)*rp[ra],
               B_O2:np.maximum(0.,yp),B_MAIN:np.column_stack([bp[a][:,g] for g,a in enumerate(rs)]),B_BASE:np.maximum(0.,additive.predict(
                   np.column_stack((self.o[v],val)))),MOE:(1-lam)*pooled+lam*avg,
               "Unweighted":ep.mean(axis=1)}
        return bundle,preds,weights,spread

    def select(self):
        inner={v:self.fit(tuple(i for i in self.train if i!=v),v) for v in self.train}
        def losses(fn):
            errors=[]
            for v,p in inner.items():
                idx=self.allrows[v]
                errors.append(rmse(self.y[v][idx],fn(v,p)[idx]))
            return np.array(errors)
        scales=np.stack([p["scale"] for p in inner.values()])
        def obj(m):
            return float((m/scales).mean())
        def tail(m):
            return np.sort((m/scales).mean(axis=1))[-2:].mean()
        ra=min(RIDGES,key=lambda a:obj(losses(lambda v,p:p["ridge"][a])))
        def choose_per_gas(grid, scores):
            return [grid[j] for j in np.argmin(scores,axis=0)]
        rs=choose_per_gas(RESIDUAL,[losses(lambda v,p:p["stage"][a]).mean(axis=0) for a in RESIDUAL])
        pure=losses(lambda v,p:p["pool"])
        eligible=[(tail(pure),1.)]
        for w in BLENDS[1:]:
            loss=losses(lambda v,p:w*p["pool"]+(1-w)*p["ridge"][ra])
            if tail(loss)<=.98*tail(pure) and np.all(loss.mean(axis=0)<=1.01*pure.mean(axis=0)):
                eligible.append((tail(loss),w))
        blend=min(eligible,key=lambda item:(item[0],-item[1]))[1]
        for p in inner.values():
            p["expert_avg"]={t:ensemble(p["ep"],p["dist"],t)[0] for t in (.5,1.,2.)}
        gate=choose_per_gas(GATES,[losses(lambda v,p:(1-w)*p["pool"]+w*p["expert_avg"][t]).mean(axis=0)
                                   for t,w in GATES])
        observer={}
        candidates=[np.tile(pair,(2,1)) for pair in OBSERVERS]
        for mode in SOFT_MODE:
            scores=np.zeros((len(candidates),2))
            for v,p in inner.items():
                soft=p["pool"]
                if mode=="MoE+C":
                    soft=np.column_stack([(1-w)*soft[:,g]+w*p["expert_avg"][t][:,g]
                                          for g,(t,w) in enumerate(gate)])
                elif mode=="B+C":
                    soft=np.column_stack([p["stage"][a][:,g] for g,a in enumerate(rs)])
                idx=self.allrows[v]
                for period in OBSERVER_PERIODS:
                    mask=scheduled(len(soft),period,0.)
                    gas=masked_gas(self.raw[v]["gas"],mask)
                    for j,params in enumerate(candidates):
                        pred,_=observe_per_gas(soft,gas,mask,self.source[v][mode],params)
                        scores[j]+=rmse(self.y[v][idx],pred[idx])
            observer[mode]=np.asarray(choose_per_gas(OBSERVERS,scores))
        self.oxygen_fits.tuned(self.train)
        return dict(ridge=ra,oxygen=self.oxygen_fits.choices[self.train],residual=rs,blend=blend,gate=gate,observer=observer,
                    inner_train_ids={str(v):[i for i in self.train if i!=v] for v in self.train})

    def grouped(self,ids,v):
        b=calibration([self.bases[i] for i in ids])
        x,w=stack([trajectory(self.bases[i],b)[self.rows[i]] for i in ids])
        y,_=self.block(self.y,ids)
        return hgb(x,y,w).predict(trajectory(self.bases[v],b))

    def ablate(self,bundle,projector):
        v=self.outer
        ids=self.train
        x={i:trajectory(self.bases[i],bundle.bounds) for i in (*ids,v)}
        idx={i:self.rows[i][::6] for i in ids}
        test=np.arange(len(x[v]))
        train,w=self.block(x,ids)
        y,_=self.block(self.y,ids)
        no_energy=np.arange(train.shape[1])!=27
        pred={"without_bounded_logE":hgb(train[:,no_energy],y,w).predict(x[v][:,no_energy]),
              "without_flicker":hgb(train[:,:66],y,w).predict(x[v][:,:66])}
        # Same training rows across all three projector conditions, full test stream.
        extra={}
        aux={}
        quality={}
        for i,rows in [(i,idx[i]) for i in ids]+[(v,test)]:
            raw=self.raw[i]
            out=[]
            q=[]
            for frame in raw["frames"][rows]:
                z,_,d=projector.transform_frame(frame,raw["wl"],raw["group"])
                out.append(z)
                q.append((d["usable_band_coverage"],d["low_confidence"]))
            extra[i]=np.array(out)
            quality[i]=np.asarray(q)
            aux[i]=self.bases[i][rows][:,[27,28]]
        tx,sw=stack([x[i][idx[i]] for i in ids])
        ty,_=stack([self.y[i][idx[i]] for i in ids])
        tz,_=stack([extra[i] for i in ids])
        ta,_=stack([aux[i] for i in ids])
        design=np.column_stack((np.ones(len(ta)),ta))
        coef=np.linalg.lstsq(design*np.sqrt(sw[:,None]),tz*np.sqrt(sw[:,None]),rcond=None)[0]
        rz=tz-design@coef
        rv=extra[v]-np.column_stack((np.ones(len(test)),aux[v]))@coef
        for name,z,zv in [("physics_matched",None,None),("Q1_raw",tz,extra[v]),("Q1_residualized",rz,rv)]:
            a,b=(tx,x[v]) if z is None else (np.column_stack((tx,z)),np.column_stack((x[v],zv)))
            pred[name]=hgb(a,ty,sw).predict(b)
        if v==5:
            thin={i:self.bases[i][::2] for i in ids}
            b=calibration(list(thin.values()))
            take={i:self.allrows[i][self.allrows[i]%2==0][::2] for i in ids}
            a,w=stack([trajectory(thin[i],b)[take[i]//2] for i in ids])
            yy,_=stack([self.y[i][take[i]] for i in ids])
            pred["Att5_training_thinned"]=hgb(a,yy,w).predict(trajectory(self.bases[v],b))
        return pred,quality[v]
