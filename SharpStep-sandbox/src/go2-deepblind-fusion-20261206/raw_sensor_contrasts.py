"""Measure the raw sensor contribution with commands absent, using identical strong frames and architecture."""
from collections import defaultdict
import numpy as np

from data import read
from confirmed_pairs import rows
from selection import digest
from study_data import write_rows, save_json


def estimate(root, roster, lock, architecture):
    dest = root / 'raw-sensors' / architecture
    arms = ('rgb', 'path', 'path_sensors')
    weights = lock['seeds']
    files = {(a,s):root/f'{architecture}-{a}-{s}'/'native.csv' for a in arms for s in weights}
    if any(not p.exists() for p in files.values()):return {}
    hashes = {str(p.relative_to(root)):digest(p) for p in files.values()}
    hashes['roster'] = digest(roster)
    if (dest/'gains.csv').exists() and (dest/'sources.json').exists() and read(dest/'sources.json') == hashes:
        return {r['before']:r for r in rows(dest/'gains.csv')}
    def key(r):return r['family'],r['route'],r['frame']
    labels = rows(roster)
    every = {key(r) for r in labels}
    selected = {key(r) for r in labels if r['strong']=='1'}
    if len(labels)!=len(every):raise ValueError('Duplicate frame in roster')
    families = sorted({k[0] for k in selected})
    values = np.empty((len(families),len(weights),len(arms)))
    for j,seed in enumerate(weights):
        for i,arm in enumerate(arms):
            scores = rows(files[arm,seed])
            if len(scores)!=len(every) or {key(r) for r in scores}!=every:raise ValueError((arm,seed,'roster mismatch'))
            grouped=defaultdict(list)
            for r in scores:
                if key(r) in selected:grouped[r['family']].append(float(r['mse']))
            values[:,j,i]=[np.mean(grouped[f]) for f in families]
    rng=np.random.default_rng(126206)
    draw=rng.integers(len(families),size=(20000,len(families)))
    seeds=rng.integers(len(weights),size=(len(draw),len(weights)))
    means=values.mean((0,1))
    sample=values.mean(1)[draw].mean(1)
    crossed=values[draw[:,:,None],seeds[:,None,:]].mean((1,2))
    def gain(x,a,b):return 100*(1-x[...,b]/x[...,a])
    existing=next(r for r in rows(root/'gains.csv') if r['arch']==architecture and r['group']=='strong' and r['comparison']=='trajectory')
    np.testing.assert_allclose([gain(means,0,1),*np.quantile(gain(sample,0,1),(.025,.975))],
                               [float(existing[k]) for k in ('gain','low','high')],rtol=0,atol=1e-9)
    result=[]
    for i,arm in enumerate(arms[:2]):
        low,high=np.quantile(gain(sample,i,2),(.025,.975))
        cl,ch=np.quantile(gain(crossed,i,2),(.025,.975))
        result.append(dict(before=arm,after='path_sensors',frames=len(selected),routes=len({k[1] for k in selected}),
                           families=len(families),seeds=len(weights),mse_ref=means[i],mse_new=means[2],gain=gain(means,i,2),
                           low=low,high=high,crossed_low=cl,crossed_high=ch))
    per_seed=[dict(family=f,seed=s,**dict(zip(arms,values[i,j]))) for i,f in enumerate(families) for j,s in enumerate(weights)]
    write_rows(dest/'family-seed.csv',per_seed);write_rows(dest/'gains.csv',result);save_json(dest/'sources.json',hashes)
    return {r['before']:r for r in rows(dest/'gains.csv')}
