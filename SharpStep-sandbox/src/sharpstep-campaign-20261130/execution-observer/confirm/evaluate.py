from pathlib import Path
import hashlib
import json
import sys
import time

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from study import stat,mix,projected
from observer import direct_predict,independent_inputs
from bank import motion,OFFSETS

CONDITIONS = ('nominal','lat5','lat10','noise','lat5_noise','lat10_noise')


def load_condition(name,keys):
    datasets = []
    draws = 0
    for key in keys:
        src = HERE/'observations'/name/f'{key}.npz'
        while not src.exists():
            time.sleep(2)
        with np.load(src) as f:
            datasets.append(dict(f))
            draws = len(f['past'])
    return [{k:np.stack([f[k][i] if k in ('past','observation','anchor','response') else f[k] for f in datasets])
              for k in ('past','observation','anchor','response','delta','ack','truth')} for i in range(draws)]


def pair(data,cols):
    return {k:x[:,cols] if k in ('observation','ack','truth') else x for k,x in data.items()}


def evaluate():
    design = json.loads((HERE/'design.json').read_text())
    keys = [v['family'] for v in design['families']]
    spec = json.loads((HERE.parent/'frozen.json').read_text())
    source = HERE.parent/'models.joblib'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==spec['sha256']
    models = joblib.load(source)
    for name in CONDITIONS:
        dst = HERE/f'results-{name}.json'
        if dst.is_file():
            continue
        batches = load_condition(name,keys)
        all_results = {}
        for j,t in enumerate(OFFSETS):
            by_interface = {}
            for kind in ('sensors','targets'):
                key = f'{t}/{kind}'
                model,heads = models[key]
                values = {}
                def add(k,v):
                    values.setdefault(k,[]).append(v)
                for data in batches:
                    rows = {}
                    for alias,cols in (('binary',[0,1]),('stress',[2,3])):
                        a = pair(data,cols)
                        older,obs,d = independent_inputs(a,j,kind)
                        prob = model.predict(older,obs,d)
                        blank = model.predict(older,np.zeros_like(obs),d)
                        np.testing.assert_array_equal(blank[:,0],blank[:,1])
                        weights = dict(observer=prob,stale=blank,prior=np.full_like(prob,.5),
                                       always=np.ones_like(prob),never=np.zeros_like(prob),
                                       readback=a['ack'][:,:,j] if t>=0 else np.full_like(prob,.5))
                        predictions = {k:mix(a,p) for k,p in weights.items()}
                        for flag in (False,True):
                            predictions['direct_plan' if flag else 'direct_state'] = direct_predict(heads[flag],a,j,kind,flag)
                        err = {k:projected(v,a['truth']) for k,v in predictions.items()}
                        branches = ('cancel','applied') if alias=='binary' else ('delayed','half')
                        for k,dist in err.items():
                            for i,b in enumerate(branches):
                                add('error/'+b+'/'+k,dist[:,i])
                            if alias=='binary':
                                add('error/balanced/'+k,dist.mean(1))
                        for k,v in weights.items():
                            for i,b in enumerate(branches):
                                add('weight/'+b+'/'+k,v[:,i])
                            if alias=='binary':
                                y = np.array([0.,1.])
                                add('brier/'+k,((v-y)**2).mean(1))
                                add('accuracy/'+k,np.where(v==.5,.5,(v>.5)==y).mean(1))
                        for a1,b1 in [('observer','prior'),('observer','stale'),('observer','always'),('observer','readback'),
                                      ('observer','direct_state'),('direct_plan','direct_state')]:
                            gain = err[b1]-err[a1]
                            for i,b in enumerate(branches):
                                add('gain/'+b+'/'+a1+'_vs_'+b1,gain[:,i])
                            if alias=='binary':
                                add('gain/balanced/'+a1+'_vs_'+b1,gain.mean(1))
                        rows[alias] = (prob,err)
                    if t<40:
                        np.testing.assert_array_equal(rows['binary'][0][:,0],rows['stress'][0][:,0])
                        floor = projected(data['truth'][:,0],data['truth'][:,2])/2
                        mixed = .5*(rows['binary'][1]['observer'][:,0]+rows['stress'][1]['observer'][:,0])
                        assert np.min(mixed-floor)>-1e-5
                        add('delayed_cancel_error_floor',floor)
                by_interface[kind] = {k:stat(np.mean(v,axis=0)) for k,v in values.items()}
            all_results[str(t)] = by_interface
        dst.write_text(json.dumps(dict(condition=name,families=keys,replicates=len(batches),results=all_results),indent=1,allow_nan=False)+'\n')
        print(name,flush=True)
    for key in design['repeats']:
        other = HERE/'repeat'/key
        while not (other/'complete.json').exists():
            time.sleep(2)
        for file in ('actor.npz','physics/trajectory.npz'):
            with np.load(other/file) as b,np.load(HERE/'physical'/key/file) as a:
                assert a.files==b.files and all(np.array_equal(a[k],b[k]) for k in a)
    (HERE/'verification.json').write_text(json.dumps(dict(conditions=CONDITIONS,worlds=len(keys),branches=4,
        reruns=design['repeats'],all_repeat_fields_exact=True,weights_hash=spec['sha256']),indent=1)+'\n')


if __name__ == '__main__':
    evaluate()
