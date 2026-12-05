import json
import sys
import time
import numpy as np
from scipy.stats import binomtest
from core import HERE,PARENT
from confirmation import approved,STARTS,DESIGN,MISSIONS,LEVELS,save_json,sha
sys.path.insert(0,str(PARENT/'competitors'))
from paths import module

def read(p):return json.loads(p.read_text())
def main():
    fixed=approved();kind,step=fixed['choice'].split('-');report=module('paired_camera_statistics',PARENT/'report.py')
    by={};total=0
    for m in MISSIONS:
        rows=[]
        for start in STARTS:
            result={}
            for arm in ('fast','five'):
                p=HERE/'fresh/scores'/arm/m/f'{start}.json'
                while not p.exists():time.sleep(1)
                r=read(p)
                assert [r['mission'],r['start']]==[m,start] and m not in DESIGN['folds'][r['trained']]
                assert r['payload']==sha(HERE/'fresh/raw'/m/f'{start}.npz')
                for l,g in r['results'].items():result.setdefault(l,{}).update(g)
            rows.append(dict(results=result));total+=1
        by[m]=rows
    rng=np.random.default_rng(882013);draw=np.zeros((12000,8))
    for f in DESIGN['folds'].values():
        ix=[MISSIONS.index(m) for m in sorted(f)];draw[:,ix]=rng.multinomial(4,[.25]*4,12000)/8
    groups={}
    for l,_ in LEVELS:
        l=str(l);tags=['anchor','current','history','distilled','bm4','five']
        v={tag:np.stack([report.mission_summary(by[m],l,tag) for m in MISSIONS]) for tag in tags}
        pooled={k:float(10*np.log10(255**2/a[:,-1].mean())) for k,a in v.items()}
        contrast={}
        for tag in tags:
            ref=v[tag];comp=report.compare(v[kind],[ref],draw);d=v[kind][:,0]-ref[:,0];wins=int(sum(d>0))
            comp.update(wins=wins,win_ci=list(binomtest(wins,8).proportion_ci()),pooled_db=pooled[kind]-pooled[tag],per_mission_db=dict(zip(MISSIONS,d.tolist())),
              leave_one_out_db=[float((d.sum()-q)/7) for q in d],pooled_ci=np.quantile(10*np.log10((draw@ref[:,-1])/(draw@v[kind][:,-1])),[.025,.975]).tolist())
            contrast[tag]=comp
        groups[l]=dict(means={tag:a.mean(0).tolist() for tag,a in v.items()},by_mission={tag:a.tolist() for tag,a in v.items()},pooled=pooled,vs=contrast)
    p=HERE/'fresh/endpoint.json'
    while not p.exists():time.sleep(1)
    timing=read(p)['results']['candidate']
    q=groups['50']['vs']['anchor']
    gates=dict(full=q['mean'][0]>=.2,lower=q['ci'][0][0]>0,pooled=q['pooled_db']>0,
      receiver=timing['receipt_p50_p95_p99_ms'][1]<=100/3,full_count=timing['total']==144)
    save_json(HERE/'fresh/results.json',dict(chosen=fixed['choice'],primary_pass=bool(all(gates.values())),gates=gates,history_gain_positive=groups['50']['vs']['current']['mean'][0]>0,
      metrics=report.METRICS,missions=MISSIONS,windows=total,starts=STARTS,groups=groups,timing=timing))
if __name__=='__main__':main()
