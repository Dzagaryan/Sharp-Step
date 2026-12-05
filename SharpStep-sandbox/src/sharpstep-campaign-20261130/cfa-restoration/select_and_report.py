from collections import defaultdict
from pathlib import Path
import json
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
LEVELS=('50','200','1000')
COLS=('full_db','crop8_db','chroma_rmse','edge_rmse_first','epe_standard','ret_standard','epe_gaussian','ret_gaussian')
DIRECTION=np.array([1,1,-1,-1,-1,1,-1,1])
def read(stage,kinds,expected):
    by=defaultdict(list)
    for kind,count in zip(kinds,expected):
        ps=sorted((HERE/'scores'/stage/kind).glob('*/*.json'))
        if len(ps)!=count:
            return None
        for path in ps:
            obj=json.loads(path.read_text())
            for l,arms in obj['results'].items():
                for name,row in arms.items():
                    tr=row['tracks']
                    vals=[*row['rgb']['db'],row['chroma_rmse'],row['first_frame_edge_rmse']]
                    vals.extend(tr[a]['all'][m] for a in ('standard','gaussian') for m in ('epe','ret'))
                    by[l,name,obj['route']].append(vals)
    return {k:np.mean(v,axis=0) for k,v in by.items()}
def freeze():
    data=None
    while data is None:
        data=read('val',('classical','bm','small'),(30,30,30))
        if data is None:
            time.sleep(2)
    routes=sorted({k[2] for k in data});methods=sorted({k[1] for k in data})
    table={l:{m:float(np.mean([data[l,m,r][0] for r in routes])) for m in methods} for l in LEVELS}
    candidate=max(('plain','cfa'),key=lambda k:table['50'][k])
    classic=[k for k in methods if k not in ('plain','cfa','prior','spatial')]
    deltas={}
    for l,row in table.items():
        no_bm=[k for k in classic if '_bm' not in k]
        deltas[l]=dict(fast=max(no_bm,key=row.get),all=max(classic,key=row.get),bm=max((k for k in classic if '_bm' in k),key=row.get))
    out=dict(routes=routes,compact=candidate,classical=deltas,full_db=table)
    s=json.dumps(out,indent=1)+'\n';p=HERE/'selection.json'
    if p.exists():
        assert p.read_text()==s
    else:
        tmp=p.with_suffix('.tmp');tmp.write_text(s);tmp.replace(p)
def compare(x,controls,rng):
    a=np.stack([(x-q)*DIRECTION for q in controls],axis=1)
    ids=rng.integers(len(x),size=(12000,len(x)))
    dist=np.concatenate([a[s].mean(1).min(1) for s in np.array_split(ids,100)])
    return dict(mean=a.mean(0).min(0).tolist(),ci=np.quantile(dist,[.025,.975],axis=0).T.tolist())
def report():
    sel=json.loads((HERE/'selection.json').read_text())
    data=None
    while data is None:
        data=read('test',('classical','small','bm','five'),(120,120,60,120))
        if data is None:
            time.sleep(3)
    routes=sorted({k[2] for k in data});methods=sorted({k[1] for k in data});out={}
    classic=[m for m in methods if m not in ('plain','cfa','prior','spatial','five')]
    for l in LEVELS:
        ab={}
        for name in methods:
            units=[r for r in routes if (l,name,r) in data];a=np.stack([data[l,name,r] for r in units])
            ab[name]=dict(routes=len(units),means=a.mean(0).tolist())
        comparisons={}
        for model in {sel['compact'],'cfa','plain','five'}:
            cs={}
            for ref,keys,sub in [('fast_val',[sel['classical'][l]['fast']],routes),('all_fast',[m for m in classic if '_bm' not in m],routes),('all_classical_with_bm',classic,routes[:30]),('all_val',[sel['classical'][l]['all']],routes[:30]),('prior',['prior'],routes),('spatial',['spatial'],routes),('selected_compact',[sel['compact']],routes),('five',['five'],routes)]:
                x=np.stack([data[l,model,r] for r in sub]);controls=[np.stack([data[l,m,r] for r in sub]) for m in keys]
                cs[ref]=compare(x,controls,np.random.default_rng(85537))
            comparisons[model]=cs
        out[l]=dict(methods=ab,comparisons=comparisons)
    (HERE/'results.json').write_text(json.dumps(dict(metrics=COLS,compact=sel['compact'],levels=out),indent=1)+'\n')
if __name__=='__main__':
    (freeze if sys.argv[1]=='select' else report)()
