from pathlib import Path
import hashlib
import json
import sys
import time

import joblib
import numpy as np
from bank import motion,OFFSETS,HERE
from observer import Observer,direct_fit,direct_predict,independent_inputs


def load(part):
    with np.load(HERE/f'{part}.npz') as ar:
        return {k:ar[k] for k in ('past','observation','delta','ack','truth','response','anchor')}


def subset(a, groups):
    return {k:v[groups] for k,v in a.items()}


def projected(pred,truth):
    return np.linalg.norm(motion.project(pred,1.)-motion.project(truth,1.),axis=-1).mean(-1)


def mix(a,p):
    return a['anchor'][:,None,:]+p[...,None]*a['response'][:,None,:]


def train():
    data = load('source')
    src,val = subset(data,slice(36)),subset(data,slice(36,None))
    choices = {}; models = {}
    grid = [('constant',1.)]+[('logistic',c) for c in (.01,.1,1.)]+[('likelihood',v) for v in (1.,5.,20.,80.)]
    for j,t in enumerate(OFFSETS):
        for kind in ('sensors','targets'):
            key = f'{t}/{kind}'
            train_input = independent_inputs(src,j,kind)
            test_input = independent_inputs(val,j,kind)
            scores = []
            for name,arg in grid:
                mod = Observer(name,arg).fit(*train_input)
                p = mod.predict(*test_input)
                scores.append(float(((p-np.array([0,1]))**2).mean()))
            i = int(np.argmin(scores)); name,arg = grid[i]
            observer = Observer(name,arg).fit(*independent_inputs(data,j,kind))
            direct = {}
            limits = {}
            for flag in (False,True):
                alphas = (0.,5.,50.,500.)
                errors = []
                for alpha in alphas:
                    mod = direct_fit(src,j,kind,flag,alpha)
                    pred = direct_predict(mod,val,j,kind,flag)
                    errors.append(float(projected(pred,val['truth']).mean()))
                best = alphas[int(np.argmin(errors))]
                direct[flag] = direct_fit(data,j,kind,flag,best)
                limits[str(flag)] = dict(alpha=best,validation=errors)
            choices[key] = dict(classifier=name,setting=arg,brier=scores[i],all_brier=scores,direct=limits)
            models[key] = (observer,direct)
    weights = HERE/'models.joblib'
    joblib.dump(models,weights,compress=3)
    note = dict(choices=choices,grid=grid,source_families=48,train_candidate=36,validation=12,
                sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    (HERE/'frozen.json').write_text(json.dumps(note,indent=1)+'\n')


def stat(v):
    v = np.asarray(v); n = len(v)
    w = np.random.default_rng(349153).multinomial(n,[1/n]*n,12000)/n
    return dict(mean=float(v.mean()),ci=np.quantile(w@v,[.025,.975]).tolist(),n=n)


def test(part):
    a = load(part)
    n = len(a['truth'])
    label = np.tile([0.,1.],(n,1))
    frozen = json.loads((HERE/'frozen.json').read_text())
    weights = HERE/'models.joblib'
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==frozen['sha256']
    models = joblib.load(weights)
    out = {}; saved = {}
    for j,t in enumerate(OFFSETS):
        group = {}
        for kind in ('sensors','targets'):
            key = f'{t}/{kind}'
            model,heads = models[key]
            now = independent_inputs(a,j,kind)
            p = model.predict(*now)
            assert np.all((0<=p)&(p<=1))
            if t<=0:
                np.testing.assert_array_equal(p[:,0],p[:,1])
            stale = np.repeat(now[1][:,:1],2,axis=1)*0
            ignored = model.predict(now[0],stale,now[2])
            np.testing.assert_array_equal(ignored[:,0],ignored[:,1])
            posterior = {'probability':p,'prior':np.full_like(p,.5),'never':np.zeros_like(p),'always':np.ones_like(p),
                         'motor_readback':a['ack'][:,:,j] if t>=0 else np.full_like(p,.5),'stale':ignored}
            poses = {k:mix(a,x) for k,x in posterior.items()}
            for flag in (False,True):
                poses['direct_plan' if flag else 'direct_state'] = direct_predict(heads[flag],a,j,kind,flag)
            errors = {k:projected(v,a['truth']) for k,v in poses.items()}
            metrics = {k:dict(balanced=stat(q.mean(1)),veto=stat(q[:,0]),applied=stat(q[:,1])) for k,q in errors.items()}
            gains = {u+'_vs_'+v:stat((errors[v]-errors[u]).mean(1)) for u,v in [
                ('probability','prior'),('probability','stale'),('probability','always'),('probability','motor_readback'),
                ('direct_plan','direct_state'),('direct_plan','probability'),('probability','direct_state')]}
            predictive = {}
            for k,pr in posterior.items():
                # Ties abstain with half credit; before divergence neither branch is favoured.
                correct = np.where(pr==.5,.5,(pr>.5)==label)
                predictive[k] = dict(brier=stat(((pr-label)**2).mean(1)),accuracy=stat(correct.mean(1)),
                                     p_veto=stat(pr[:,0]),p_applied=stat(pr[:,1]))
            group[kind] = dict(pose=metrics,gains=gains,prediction=predictive,remaining_to_target_ms=80-int(t))
            for k,v in poses.items():
                saved[f'{t}_{kind}_{k}'] = v
            saved[f'{t}_{kind}_p'] = p
        out[str(t)] = group
    dest = dict(families=n,condition='50% applied and 50% hidden veto',results=out)
    (HERE/f'{part}-results.json').write_text(json.dumps(dest,indent=1,allow_nan=False)+'\n')
    np.savez(HERE/f'{part}-forecasts.npz',**saved)


if __name__ == '__main__':
    if sys.argv[1]=='train':
        train()
    else:
        test(sys.argv[1])
