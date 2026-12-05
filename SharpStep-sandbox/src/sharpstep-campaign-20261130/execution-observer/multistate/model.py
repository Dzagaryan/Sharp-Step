from pathlib import Path
import json
import sys
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
sys.path.insert(0,str(PARENT))
from study import projected,stat
from bank import OFFSETS


def dataset(folder,condition='nominal',draw=0):
    families=json.loads((folder/'design.json').read_text())['families']
    rows=[]
    for g in families:
        with np.load(folder/'observations'/condition/(g['family']+'.npz')) as f:
            rows.append({k:f[k][draw] if k in ('past','observation','anchor','response') else f[k] for k in ('past','observation','anchor','response','delta','ack','truth')})
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def subset(a,s):
    return {k:x[s] for k,x in a.items()}


def history(a,j):
    v=a['past'][:,j]
    return np.column_stack((v[:,:136],v[:,-3:],a['anchor']))


def inputs(a,j):
    return a['observation'][:,:,j,:,:34].reshape(len(a['anchor']),4,-1)


def classifier_x(a,j):
    obs=inputs(a,j)
    return np.concatenate((obs,(obs[...,None]*a['delta'][:,None,None,:]).reshape(*obs.shape[:2],-1)),axis=-1).reshape(len(obs)*4,-1)


def features(a,j,use_plan):
    h=np.repeat(history(a,j)[:,None,:],4,axis=1)
    ob=inputs(a,j)
    parts=[h,ob]
    if use_plan:
        parts.extend([np.repeat(a['delta'][:,None,:],4,axis=1),
                      (ob[...,None]*a['delta'][:,None,None,:]).reshape(*ob.shape[:2],-1)])
    return np.concatenate(parts,axis=-1).reshape(len(h)*4,-1)


def linear(x,target,penalty):
    return make_pipeline(StandardScaler(),Ridge(alpha=penalty,solver='lsqr',tol=1e-8)).fit(x,target)


class Heads:
    def __init__(self,kind,center):
        self.kind=kind
        self.center_penalty=center

    def fit(self,a,j):
        prior=np.array([0.,1.,.25,.5])[:,None]
        self.scales=np.repeat(prior,6,axis=1)
        if self.kind=='scaled':
            for m in (2,3):
                r=a['response']
                truth=a['truth'][:,m]-a['truth'][:,0]
                self.scales[m]=((r*truth).sum(0)+4*prior[m]*(r*r).mean(0))/((r*r).sum(0)+4*(r*r).mean(0)+1e-20)
        elif self.kind=='ridge':
            # Learn signed counterfactual differences relative to the old, still active command.
            self.resp={}
            for m in (1,2,3):
                r=a['response']
                x=np.column_stack((a['delta'],r))
                y=a['truth'][:,m]-a['truth'][:,0]-prior[m]*r
                self.resp[m]=linear(x,y,50.)
        experts=self.raw(a)
        self.center=None
        if self.center_penalty:
            self.center=linear(history(a,j),a['truth'].mean(1)-experts.mean(1),self.center_penalty)
        return self

    def raw(self,a):
        v=a['anchor'][:,None,:]+self.scales[None,:,:]*a['response'][:,None,:]
        if self.kind=='ridge':
            x=np.column_stack((a['delta'],a['response']))
            for m,model in self.resp.items():
                v[:,m]+=model.predict(x)
        return v

    def __call__(self,a,j):
        v=self.raw(a)
        if self.center is not None:
            v+=self.center.predict(history(a,j))[:,None,:]
        return v


class Posterior:
    def __init__(self,c): self.c=c

    def fit(self,a,j):
        self.merge=OFFSETS[j]<40
        self.fixed=OFFSETS[j]<=0 or self.c==0
        if not self.fixed:
            labels=[0,1,0,2] if self.merge else [0,1,2,3]
            y=np.tile(labels,len(a['anchor']))
            self.fit_model=make_pipeline(StandardScaler(),LogisticRegression(C=self.c,max_iter=2000,tol=1e-7))
            self.fit_model.fit(classifier_x(a,j),y)
        return self

    def __call__(self,a,j):
        if self.fixed:
            return np.full((len(a['anchor']),4,4),.25)
        p=self.fit_model.predict_proba(classifier_x(a,j))
        if self.merge:
            p=np.column_stack((p[:,0]/2,p[:,1],p[:,0]/2,p[:,2]))
        return p.reshape(len(a['anchor']),4,4)


def direct(a,reference,j,with_plan,penalty,train=None):
    if train is None:
        residual=a['truth']-reference
        return linear(features(a,j,with_plan),residual.reshape(-1,6),penalty)
    return train.predict(features(a,j,with_plan)).reshape(len(a['anchor']),4,6)+reference


def mix(experts,prob):
    return np.einsum('nbk,nkd->nbd',prob,experts)


def errors(pred,truth):
    return np.stack([projected(pred[:,i],truth[:,i]) for i in range(4)],1)


def legacy(a,j):
    store=joblib.load(PARENT/'models.joblib')
    mod=store[f'{OFFSETS[j]}/sensors'][0]
    ps=[]
    obs=inputs(a,j)
    for i in (0,2):
        ps.append(mod.predict(history(a,j),obs[:,i:i+2],a['delta']))
    prob=np.concatenate(ps,axis=1)
    return a['anchor'][:,None,:]+prob[...,None]*a['response'][:,None,:]


def train_one(train,val,j):
    modes={c:Posterior(c).fit(train,j)(val,j) for c in (.01,.1,1.,10.)}
    options=[]
    refs=[]
    for k in ('physical','scaled','ridge'):
        for alpha in (0.,100.,500.):
            heads=Heads(k,alpha).fit(train,j)
            experts=heads(val,j)
            for c,p in modes.items():
                predictions=mix(experts,p)
                err=errors(predictions,val['truth']).mean()
                options.append((err,k,alpha,c))
            refs.append((errors(np.repeat(experts.mean(1)[:,None,:],4,axis=1),val['truth']).mean(),k,alpha))
    _,k,alpha,c=min(options)
    _,fixed_k,fixed_a=min(refs)
    # Both direct heads receive the same reference that does not encode unknown branch labels.
    # Only the plan-aware head can use the new signed packet.
    direct_alphas={}
    for use_plan in (False,True):
        def reference(a):return np.repeat((a['anchor']+(.4375*a['response'] if use_plan else 0))[:,None,:],4,axis=1)
        scores=[]
        for penalty in (20.,100.,500.,1500.):
            m=direct(train,reference(train),j,use_plan,penalty)
            pred=direct(val,reference(val),j,use_plan,penalty,m)
            scores.append((errors(pred,val['truth']).mean(),penalty))
        direct_alphas[use_plan]=min(scores)[1]
    return dict(kind=k,center=alpha,c=c,fixed_kind=fixed_k,fixed_center=fixed_a,direct=direct_alphas)


def fit(a,j,conf):
    direct_heads={}
    for flag,p in conf['direct'].items():
        use_plan=str(flag).lower()=='true'
        ref=np.repeat((a['anchor']+(.4375*a['response'] if use_plan else 0))[:,None,:],4,axis=1)
        direct_heads[use_plan]=direct(a,ref,j,use_plan,p)
    return (Heads(conf['kind'],conf['center']).fit(a,j),Posterior(conf['c']).fit(a,j),
            Heads(conf['fixed_kind'],conf['fixed_center']).fit(a,j),direct_heads)


def evaluate(a,j,models):
    heads,observer,fixed,direct_heads=models
    expert=heads(a,j);p=observer(a,j)
    if OFFSETS[j]<40:
        np.testing.assert_array_equal(p[:,:,0],p[:,:,2])
        np.testing.assert_array_equal(p[:,0],p[:,2])
    preds={'mixture':mix(expert,p),'fixed':np.repeat(fixed(a,j).mean(1)[:,None,:],4,axis=1),
           'fixed_same_heads':np.repeat(expert.mean(1)[:,None,:],4,axis=1),'binary':legacy(a,j),
           'oracle_label':expert,'stale':mix(expert,observer(dict(a,observation=np.zeros_like(a['observation'])),j))}
    for flag,m in direct_heads.items():
        ref=np.repeat((a['anchor']+(.4375*a['response'] if flag else 0))[:,None,:],4,axis=1)
        preds['direct_plan' if flag else 'direct_state']=direct(a,ref,j,flag,0,m)
    return {k:errors(v,a['truth']) for k,v in preds.items()},p


def summarize(err,p):
    scopes={'all':slice(None),'cancel':0,'applied':1,'delayed':2,'half':3}
    out={}
    for name,i in scopes.items():
        val={k:v[:,i].mean(1) if isinstance(i,slice) else v[:,i] for k,v in err.items()}
        gains={k:stat(v-val['mixture']) for k,v in val.items()}
        peers=np.stack([val[k]-val['mixture'] for k in ('fixed','binary','direct_state','direct_plan')],1)
        n=len(peers);w=np.random.default_rng(358528).multinomial(n,np.full(n,1/n),12000)/n
        best=dict(mean=float(peers.mean(0).min()),ci=np.quantile((w@peers).min(1),[.025,.975]).tolist(),n=n)
        out[name]=dict(errors={k:stat(v) for k,v in val.items()},gains=gains,vs_strongest=best)
    out['weights']=p.mean(0).tolist()
    return out


if __name__=='__main__':
    source=dataset(PARENT/'confirm')
    train=subset(source,slice(36));val=subset(source,slice(36,None))
    choices={};reports={};final={}
    for j,t in enumerate(OFFSETS):
        cfg=train_one(train,val,j)
        err,p=evaluate(val,j,fit(train,j,cfg))
        reports[str(t)]=summarize(err,p); choices[str(t)]=cfg
        final[str(t)]=fit(source,j,cfg)
    g=reports['20']['all']['gains']
    gate=g['fixed']['mean']>=.20 and min(g[k]['mean'] for k in ('binary','direct_state'))>=.05
    joblib.dump(final,HERE/'weights.joblib',compress=3)
    import hashlib
    sha=hashlib.sha256((HERE/'weights.joblib').read_bytes()).hexdigest()
    (HERE/'development.json').write_text(json.dumps(dict(gate=gate,choices=choices,results=reports,sha256=sha),indent=1)+'\n')
