"""Audit the two RGB comparators and measure how much of their quality gap the robot inputs close."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from selection import digest
from study_data import save_json,write_rows
from data import read


def frame_key(row):
    return row['family'],row['route'],int(row['frame'])


def account(root,roster,arch,lock,confirmed):
    """Use one denominator so the two differences sum to the primary gain."""
    best=lock['baseline_rgb']
    if arch==best:return None
    known={r['comparison']:r for r in confirmed if r['arch']==arch}
    if not {'all_vs_best_rgb','all_matched'}<=known.keys():return None
    paths=[[root/f'{model}-{arm}-{s}'/'native.csv' for s in lock['seeds']]
           for model,arm in ((best,'rgb'),(arch,'rgb'),(arch,'full'))]
    dest=root/'rgb-gap'/arch
    inputs={str(p.relative_to(root)):digest(p) for group in paths for p in group}
    inputs['cohort']=digest(roster)
    if (dest/'account.json').is_file():
        saved=read(dest/'account.json')
        if inputs==saved['files']:return saved
    with roster.open() as stream:labels=list(csv.DictReader(stream))
    keys={frame_key(r) for r in labels}
    selected={frame_key(r) for r in labels if r['strong']=='1'}
    families=sorted({k[0] for k in selected})
    if len(keys)!=len(labels) or len(lock['seeds'])!=3:raise ValueError('Invalid confirmation roster')
    means=[]
    for group in paths:
        across=[]
        for path in group:
            with path.open() as stream:
                seen=set();sums=defaultdict(list)
                for row in csv.DictReader(stream):
                    key=frame_key(row)
                    if key in seen:raise ValueError((path,'duplicate frame',key))
                    seen.add(key)
                    if key in selected:sums[key[0]].append(float(row['mse']))
            if seen!=keys:raise ValueError((path,'route mismatch'))
            across.append([sum(sums[f])/len(sums[f]) for f in families])
        means.append(across)
    values=np.asarray(means).transpose(2,1,0)  # families × initializations × RGB variants
    def effects(v):
        b,m,f=v[...,0],v[...,1],v[...,2]
        return dict(rgb_change_pp=100*(b-m)/b,input_change_pp=100*(m-f)/b,net_gain=100*(b-f)/b,
                    input_gain=100*(m-f)/m)
    central=values.mean((0,1))
    point=effects(central)
    np.testing.assert_allclose(point['net_gain'],point['rgb_change_pp']+point['input_change_pp'],atol=1.e-11,rtol=0)
    draws=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)))
    draws=effects(values.mean(1)[draws].mean(1))
    intervals={k:np.quantile(v,(.025,.975)).tolist() for k,v in draws.items()}
    for key,tag in [('net_gain','all_vs_best_rgb'),('input_gain','all_matched')]:
        source=known[tag]
        np.testing.assert_allclose([point[key],*intervals[key]],[float(source[f]) for f in ('gain','low','high')],atol=1.e-9,rtol=0)
    raw=[]
    for i,fam in enumerate(families):
        for j,seed in enumerate(lock['seeds']):
            b,m,f=values[i,j]
            raw.append(dict(family=fam,seed=seed,mse_best_rgb=b,mse_matching_rgb=m,mse_full=f,**effects(values[i,j])))
    write_rows(dest/'family-seed.csv',raw)
    saved=dict(files=inputs,arch=arch,best_rgb=best,frames=len(selected),routes=len({k[1] for k in selected}),
               families=len(families),seeds=lock['seeds'],mse_best_rgb=central[0],mse_matched_rgb=central[1],mse_full=central[2],
               estimates=point,intervals=intervals)
    save_json(dest/'account.json',saved)
    return saved


def explanation(result,num):
    if result is None:return ''
    p=result['estimates']
    def directional(value):
        return ('уменьшил' if value>=0 else 'увеличил')+' ошибку на '+num(abs(value),2)
    return ('<p>Переход между двумя моделями с единственным входом «картинка» '+directional(p['rgb_change_pp'])+
            '% от MSE лучшей RGB-модели. Переход к полному входу при сохранении второй архитектуры '+directional(p['input_change_pp'])+
            '% от той же исходной MSE. Эти изменения учитывают один знаменатель и в сумме дают итоговое снижение MSE '+
            num(p['net_gain'],2)+'%.</p>')
