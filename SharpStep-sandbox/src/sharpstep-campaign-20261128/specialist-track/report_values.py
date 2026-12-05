"""Average windows within native starts and bootstrap independent starts, not corners."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
GROUPS={'all':lambda n:True,'0':lambda n:n==0,'1-5':lambda n:1<=n<=5,'6-11':lambda n:6<=n<=11,'12':lambda n:n==12,'any':lambda n:n>=1}
STAGES={'primary':lambda r:r['primary'],'second':lambda r:not r['primary'],'both':lambda r:True}
SETS=('all','near4','near1','near1_sharp')
CONTROLS=('inverse','photon','shuffled','rgb_inverse','deepgyro','noisy','sharp')
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
def unit_contrast(vals,inds,pt_sign):
    a,b=vals[:,0],vals[:,1];v=pt_sign*(a-b);boot=v[inds].mean(axis=1)
    return dict(candidate=float(a.mean()),control=float(b.mean()),gain=float(v.mean()),positive=int(np.sum(v>1e-12)),
                negative=int(np.sum(v< -1e-12)),interval=np.quantile(boot,[.025,.975]).tolist() if len(v)>1 else None,
                route_differences=v.tolist())
def compute(rows):
    results={}
    for stage,select in STAGES.items():
        st=[r for r in rows if select(r)]
        results[stage]={}
        for label,cond in GROUPS.items():
            group=[r for r in st if cond(r['strong_count'])]
            route=defaultdict(list)
            for r in group:route[r['clip']].append(r)
            group_summary=dict(windows=len(group),units=len(route),strong_frames=sum(r['strong_count'] for r in group),
                               total_frames=len(group)*12,sets={})
            results[stage][label]=group_summary
            for subset in SETS:
                # Exclude only windows with no geometrically eligible corners in this stated subset.
                chosen={rt:[r for r in rr if r['methods']['candidate'][subset] is not None] for rt,rr in sorted(route.items())}
                chosen={rt:rr for rt,rr in chosen.items() if rr}
                detail=dict(routes=list(chosen),n_units=len(chosen),n_windows=sum(map(len,chosen.values())),
                    landmarks=sum(r['methods']['candidate'][subset]['n'] for rr in chosen.values() for r in rr),methods={})
                group_summary['sets'][subset]=detail
                if not chosen:continue
                draw=np.random.default_rng(720061).integers(len(chosen),size=(20000,len(chosen)))
                for comp in CONTROLS:
                    effects={}
                    for met,sign in (('epe',-1.),('held_pct',1.)):
                        vals=np.array([[np.mean([r['methods'][name][subset][met] for r in rr]) for name in ('candidate',comp)] for rr in chosen.values()])
                        effects[met]=unit_contrast(vals,draw,sign)
                    if subset=='all' and comp!='sharp':
                        mse=[[np.concatenate([r['methods'][name]['mse'] for r in rr]) for name in ('candidate',comp)] for rr in chosen.values()]
                        vals=np.array([[np.mean(-10*np.log10(np.array(x)/255**2)) for x in pair] for pair in mse])
                        effects['psnr']=unit_contrast(vals,draw,1.)
                        v=np.array([[np.mean(x) for x in pair] for pair in mse])
                        global_ratio=lambda a:-10*np.log10(a[...,0]/a[...,1])
                        effects['pooled_db']=dict(gain=float(global_ratio(v.mean(axis=0))),
                            interval=np.quantile(global_ratio(v[draw].mean(axis=1)),[.025,.975]).tolist() if len(v)>1 else None)
                    detail['methods'][comp]=effects
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--primary-only',action='store_true');a=p.parse_args()
    files=sorted((HERE/'scores').glob('*.json'))
    rows=[read(p) for p in files]
    if a.primary_only:rows=[r for r in rows if r.get('primary',False)]
    assert len(rows)==(30 if a.primary_only else 60)
    missing=[r for r in rows if r['status']!='complete']
    out=compute([r for r in rows if r['status']=='complete'])
    out['missing']=missing
    write(HERE/('primary-cache.json' if a.primary_only else 'results.json'),out)
