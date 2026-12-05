from pathlib import Path
import json
import time

import numpy as np


HERE = Path(__file__).resolve().parent
METRICS = ['full_db','crop8_db','pose_deg','fallback_deg','valid_pct','tile_rmse','dark_db','bright_db','mse']
SIGN = np.array([1.,1.,-1.,-1.,1.,-1.,1.,1.,-1.])


def mission_summary(rows, light, arm):
    sample = [v['results'][light][arm] for v in rows]
    metrics = np.mean([[*r['quality']['rgb']['db'],r['pose']['error'],r['pose']['fallback'],
                        100*r['pose']['valid'],r['quality']['tile_rmse_p90']] for r in sample],axis=0)
    region = []
    for k in ('dark','bright'):
        n = sum(r['quality'][k+'_n'] for r in sample)
        err = sum(r['quality'][k+'_sse'] for r in sample)
        region.append(10*np.log10(255**2/(err/(3*n))))
    mse = sum(r['quality']['sse'] for r in sample)/(len(rows)*12*216*384*3)
    return np.r_[metrics,region,mse]


def compare(v, alternatives, draws):
    distances = np.stack([(v-b)*SIGN for b in alternatives],1)
    mn = distances.mean(0).min(0)
    boot = np.einsum('ws,sam->wam',draws,distances,optimize=True).min(1)
    ci = np.quantile(boot,[.025,.975],axis=0).T
    return dict(mean=mn.tolist(),ci=ci.tolist())


def main():
    design = json.loads((HERE/'design.json').read_text())
    folds = design['folds']
    tags = sorted(set(folds['train'])|set(folds['holdout']))
    rows = {}
    for mission in tags:
        obs = []
        for start in design['test']:
            dst = HERE/'scores'/mission/f'{start}.json'
            while not dst.is_file():
                time.sleep(2)
            v = json.loads(dst.read_text())
            assert mission not in folds[v['trained']] and v['start']==start and v['mission']==mission
            obs.append(v)
        rows[mission] = obs
    rng = np.random.default_rng(882013)
    draws = np.zeros((12000,8))
    for f in folds.values():
        idx = [tags.index(t) for t in sorted(f)]
        draws[:,idx] = rng.multinomial(4,[.25]*4,12000)/8
    groups = {}
    for l in ('50','200','1000'):
        arms = rows[tags[0]][0]['results'][l]
        a = {k:np.stack([mission_summary(rows[t],l,k) for t in tags]) for k in arms}
        classic = [k for k in a if k.startswith(('raw8','raw12'))]
        practical = classic+['source','procedural','old_cam','burst_rgb']
        groups[l] = dict(means={k:v.mean(0).tolist() for k,v in a.items()},
            by_mission={k:v.tolist() for k,v in a.items()},
            camera={k:compare(a['camera'],[a[arm] for arm in rivals],draws) for k,rivals in
                dict(source=['source'],procedural=['procedural'],n2n=['n2n'],classic=classic,
                     all=practical,burst_rgb=['burst_rgb'],old_cam=['old_cam']).items()},
            n2n_vs_procedural=compare(a['n2n'],[a['procedural']],draws),
            pooled_full_db={k:float(10*np.log10(255**2/v[:,-1].mean())) for k,v in a.items()})
    out = dict(missions=tags,folds=folds,windows=sum(map(len,rows.values())),metrics=METRICS,groups=groups)
    (HERE/'results.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
