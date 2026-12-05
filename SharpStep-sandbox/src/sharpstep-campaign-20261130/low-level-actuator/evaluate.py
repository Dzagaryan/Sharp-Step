from pathlib import Path
import hashlib
import itertools
import json
import sys
import numpy as np
from scipy.linalg import solve
from scipy.spatial.transform import Rotation
from data import HERE,group,err,coords

def ridge(x,y,alpha,intercept):
    x=np.asarray(x);y=np.asarray(y)
    mean=x.mean(0) if intercept else np.zeros(x.shape[1])
    center=y.mean(0) if intercept else np.zeros(y.shape[1])
    scale=np.sqrt(np.square(x-mean).mean(0)).clip(1e-5)
    z=(x-mean)/scale
    if len(z)<z.shape[1]:
        weights=z.T@solve(z@z.T+alpha*np.eye(len(z)),y-center,assume_a='pos')
    else:
        weights=solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@(y-center),assume_a='pos')
    weights=weights/scale[:,None]
    return (weights,center-mean@weights)
def apply(model,x):
    return x@model[0]+model[1]

def mirror(x,kind):
    def joint(v):
        return (v.reshape(3,4)[:,[1,0,3,2]]*np.array([[-1],[1],[1]])).ravel()
    def body(v):
        return (v.reshape(4,3)*np.array([[1],[-1],[1],[-1]])*np.array([[-1,1,1]])).ravel()
    if kind=='word':return joint(x)
    if kind=='support':return np.concatenate([joint(v) for v in x.reshape(-1,12)])
    if kind=='body':return body(x)
    return np.r_[joint(x[:12]),body(x[12:])]
def build(train,h,base_keys,diff_keys):
    samples=[r for g in train for r in g['ordinary'][h]]
    ev=[g['events'][h] for g in train]
    base={}
    for b in base_keys:
        if b in ('v','past'):continue
        k,a=b.split('-')
        base[b]=ridge([f[k] for f,y in samples],[y-f['v'] for f,y in samples],float(a),True)
    residual={}
    for key in diff_keys:
        k,mir,reg=key.split('-')
        x=np.array([f['diff'][k] for f,y,z in ev]);y=np.array([z-y for f,y,z in ev])
        if mir=='sym':
            x=np.r_[x,[mirror(v,k) for v in x]];y=np.r_[y,y*np.array([1,-1,1,-1,1,-1])]
        residual[key]=ridge(x,y,float(reg),False)
    return base,residual
def predict(models,f,b,d):
    base,res=models
    hat=f[b] if b in ('v','past') else f['v']+apply(base[b],f[b.split('-')[0]])
    delta=apply(res[d],f['diff'][d.split('-')[0]])
    return hat,delta
def metrics(f,y,z,hat,delta):
    mid=(y+z)*.5
    def risk(at,bt):
        return (err(at,y)+err(bt,z))*.5
    ordinary=risk(hat,hat)
    blind=risk(hat+.5*delta,hat+.5*delta)
    informed=risk(hat,hat+delta)
    wrong=risk(hat+delta,hat)
    separation=err(y,z)
    influence=coords(z)-coords(y)
    guess=coords(hat+delta)-coords(hat)
    return dict(nominal_forecast=err(y,hat),hold_informed=err(z,hat+delta),hold_blind=err(z,hat+.5*delta),
                ordinary=ordinary,blind=blind,informed=informed,wrong=wrong,
                gate=blind-informed,stale_control=wrong-informed,
                separation=separation,half=separation/2,paired_delta_error=np.linalg.norm(influence-guess,axis=1).mean(),
                paired_gain=separation-np.linalg.norm(influence-guess,axis=1).mean(),
                true_mid_gain=risk(mid,mid)-risk(mid-.5*delta,mid+.5*delta),
                angle_deg=(Rotation.from_rotvec(y[3:]).inv()*Rotation.from_rotvec(z[3:])).magnitude()*180/np.pi,translation_mm=1000*np.linalg.norm((z-y)[:3]))
def averages(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
def summary(rows):
    draw=np.random.default_rng(632051).integers(len(rows),size=(20000,len(rows)))
    a={k:np.asarray([r[k] for r in rows]) for k in rows[0]}
    return {k:dict(mean=float(v.mean()),ci95=np.quantile(v[draw].mean(axis=1),[.025,.975]).tolist(),median=float(np.median(v)),
                   p95=float(np.percentile(v,95)),positive=int((v>0).sum())) for k,v in a.items()}
def main(phase):
    train=group('dev')
    forecast=[];families=[]
    if phase=='dev':
        base_keys=['v','past']+[f'{k}-{a}' for k in ('cm','full') for a in (2,25,200)]
        diff_keys=[f'{k}-{m}-{r}' for k,m,r in itertools.product(('word','support','body','both'),('raw','sym'),(2,12,48))]
        validation=train
    else:
        validation=group('confirm')
        cap=json.loads((HERE/'frozen.json').read_text())
    for h in (4,10):
        if phase=='confirm':
            chosen=cap[str(h)]
            base_keys=list(dict.fromkeys([chosen['base'],chosen['privileged'], 'v']))
            diff_keys=[chosen['residual']]
            for filename,checksum in cap['sha256'].items():
                assert hashlib.sha256((HERE/filename).read_bytes()).hexdigest()==checksum,filename
            with np.load(HERE/'weights.npz') as weights:
                def fetch(name):
                    return tuple(weights[str(h)+'_'+name+'_'+field] for field in ('weights','intercept'))
                common={} if chosen['base'] in ('v','past') else {chosen['base']:fetch('common')}
                models=common,{chosen['residual']:fetch('residual')}
        all_features=[];all_models=[]
        for i,v in enumerate(validation):
            all_models.append(build(train[:i]+train[i+1:],h,base_keys,diff_keys) if phase=='dev' else models)
            all_features.append(v['events'][h])
        def rows(b,d):
            return [metrics(f,y,z,*predict(m,f,b,d)) for (f,y,z),m in zip(all_features,all_models)]
        if phase=='dev':
            # Choose physical response by the out-of-family paired differential, without the unavailable true midpoint as an input.
            diff_summary={}
            for d in diff_keys:
                errors=[]
                for (f,y,z),m in zip(all_features,all_models):
                    hat,delta=predict(m,f,'v',d)
                    errors.append(np.linalg.norm((coords(z)-coords(y))-(coords(hat+delta)-coords(hat)),axis=1).mean())
                diff_summary[d]=np.mean(errors)
            best=min(diff_keys,key=diff_summary.get)
            base_summary={b:averages(rows(b,best)) for b in base_keys}
            # Baseline winner within physically accessible inputs, based only on unconditional risk.
            best_base=min((b for b in base_keys if b!='past'),key=lambda b:base_summary[b]['blind'])
            chosen=dict(base=best_base,privileged='past',residual=best,
                        residual_cv=diff_summary,base_cv=base_summary)
        rr=rows(chosen['base'],chosen['residual'])
        alternate=rows(chosen['privileged'],chosen['residual'])
        kin=rows('v',chosen['residual'])
        for g,r,a,k,model,(f,y,z) in zip(validation,rr,alternate,kin,all_models,all_features):
            hat,delta=predict(model,f,chosen['base'],chosen['residual'])
            families.append(dict(id=g['id'],surface=g['terrain'],horizon_ms=h*5,q_rms=float(np.linalg.norm(g['qdiff'])/np.sqrt(12)),
                                 **r,privileged=a,constant_velocity=k,policy_pose=y.tolist(),hold_pose=z.tolist(),
                                 nominal_prediction=hat.tolist(),increment=delta.tolist()))
            forecast.append(dict(id=g['id'],h=h*5,xy_policy=coords(y),xy_hold=coords(z),xy_nominal=coords(hat),
                                 xy_common=coords(hat+.5*delta),xy_received=coords(hat+delta)))
        if h==4:result={}
        result[str(h)]=dict(selection=chosen,summary=summary(rr),privileged=summary(alternate),constant_velocity=summary(kin))
    dest=HERE/phase
    (dest/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    (dest/'families.json').write_text(json.dumps(families,indent=1)+'\n')
    np.savez_compressed(dest/'projected-points.npz',**{k:np.stack([r[k] for r in forecast]) for k in forecast[0]})
    for h in ('4','10'):
        r=result[h];print(h,{k:round(r['summary'][k]['mean'],4) for k in ('half','gate','paired_gain','true_mid_gain','blind','informed','wrong')},r['selection']['base'],r['selection']['residual'])
if __name__=='__main__':main(sys.argv[1])
