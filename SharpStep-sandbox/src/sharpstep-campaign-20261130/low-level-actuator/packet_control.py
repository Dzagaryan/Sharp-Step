from pathlib import Path
import hashlib
import itertools
import json
import sys
import numpy as np
from data import HERE,load,ix,features,truth,err
from evaluate import ridge,apply,summary

REG=(2,25,200)
MODES=('previous','emulated','exact')
def rows(phase):
    entries=json.loads((HERE/phase/'design.json').read_text())['clips'][::2]
    all_rows=[]
    for row in entries:
        m,s=load(phase,row['clip_id'])
        group=[]
        for j,t in enumerate(m['time_s']):
            if not .56-1e-8<=t<=1.72+1e-8:continue
            if phase=='confirm' and abs(t-row['fork'])>=1e-8:continue
            i=ix(s['time_s'],t)
            f=features(s,m,j,i,10)
            state=m['actor_input'][j]
            prev=m['previous'][j]
            full=np.r_[state,prev,f['cm'][72:]]
            group.append(dict(id=row['family'],state=state,previous=prev,applied=m['selected'][j],full=full,v=f['v'],
                              event=abs(t-row['fork'])<1e-8,y4=truth(s,i,4),y10=truth(s,i,10)))
        all_rows.append(group)
    return all_rows
def flatten(groups,ids):
    return [r for i in ids for r in groups[i]]
def emulate(data,alpha):
    return ridge([x['state'] for x in data],[x['applied']-x['previous'] for x in data],alpha,True)
def forecast_features(row,mode,emu):
    if mode=='previous':extra=np.zeros(12)
    elif mode=='exact':extra=row['applied']-row['previous']
    else:extra=apply(emu,row['state'])
    return np.r_[row['full'],extra]
def write(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2)+'\n')
def train():
    gs=rows('dev');N=len(gs);ids=list(range(N))
    emu_loss={r:[] for r in REG}
    for i in ids:
        base=flatten(gs,[j for j in ids if j!=i]);r=next(x for x in gs[i] if x['event'])
        for a in REG:
            em=emulate(base,a)
            emu_loss[a].append(np.mean(np.square(r['applied']-r['previous']-apply(em,r['state']))))
    choice=min(REG,key=lambda a:np.mean(emu_loss[a]))
    cache={}
    def learned(excluded):
        key=tuple(sorted(excluded))
        if key not in cache:cache[key]=emulate(flatten(gs,[i for i in ids if i not in key]),choice)
        return cache[key]
    def data_for(fold,mode,h):
        xx=[];yy=[]
        for j in ids:
            if j in fold:continue
            em=learned([*fold,j]) if mode=='emulated' else None
            for r in gs[j]:
                xx.append(forecast_features(r,mode,em));yy.append(r['y'+str(h)]-r['v']*(h/10))
        return xx,yy
    scores={(h,m,a):[] for h,m,a in itertools.product((4,10),MODES,REG)}
    for i in ids:
        r=next(v for v in gs[i] if v['event'])
        for h,mode in itertools.product((4,10),MODES):
            x,y=data_for([i],mode,h);q=forecast_features(r,mode,learned([i]) if mode=='emulated' else None)
            for a in REG:
                pred=r['v']*(h/10)+apply(ridge(x,y,a,True),q)
                scores[h,mode,a].append(err(pred,r['y'+str(h)]))
    array={};chosen={}
    def put(key,pair):
        array[key+'_w'],array[key+'_b']=pair
    put('emulator',learned([]))
    for h,mode in itertools.product((4,10),MODES):
        key=f'{h}_{mode}'
        a=min(REG,key=lambda a:np.mean(scores[h,mode,a]))
        chosen[key]=a
        x,y=data_for([],mode,h)
        put(key,ridge(x,y,a,True))
    dest=HERE/'packet-controls.npz'
    np.savez(dest,**array)
    write('packet-frozen.json',dict(sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),emulator=choice,heads=chosen,
                                    validation_risks={str(k):float(np.mean(v)) for k,v in scores.items()}))
def test():
    groups=rows('confirm');f=json.loads((HERE/'packet-frozen.json').read_text())
    path=HERE/'packet-controls.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==f['sha256']
    with np.load(path) as a:
        def get(key):return a[key+'_w'],a[key+'_b']
        em=get('emulator')
        per={}
        for h in (4,10):
            results=[]
            for g in groups:
                r=next(x for x in g if x['event'])
                out={}
                for mode in MODES:
                    y=r['v']*(h/10)+apply(get(f'{h}_{mode}'),forecast_features(r,mode,em))
                    out[mode]=err(y,r['y'+str(h)])
                out['previous_minus_exact']=out['previous']-out['exact']
                out['emulated_minus_exact']=out['emulated']-out['exact']
                out['previous_q_rmse']=float(np.sqrt(np.mean(np.square(r['applied']-r['previous']))))
                out['emulated_q_rmse']=float(np.sqrt(np.mean(np.square(r['applied']-r['previous']-apply(em,r['state'])))))
                results.append(out)
            per[str(h)]=dict(summary=summary(results),by_family=[dict(id=g[0]['id'],**r) for g,r in zip(groups,results)])
        write('confirm/packet-control.json',per)
if __name__=='__main__':
    train() if sys.argv[1]=='train' else test()
