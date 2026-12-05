"""Determine the student on old, fully opened windows; fresh windows are inaccessible here."""
from pathlib import Path
import json
import sys
import time
import numpy as np
from api import HERE,PARENT,BASE
sys.path.insert(0,str(PARENT/'competitors'))
from paths import DESIGN,MISSIONS,LEVELS,module,save_json,sha

def read(p):return json.loads(p.read_text())
def main():
    report=module('student_camera_reference_summary',PARENT/'report.py')
    all_rows={};starts=(123,442,636)
    for m in MISSIONS:
        rows=[]
        for start in starts:
            old=read(PARENT/'scores'/m/f'{start}.json')
            for z in ['bm','five']:
                add=read(PARENT/'competitors/scores'/z/m/f'{start}.json')
                for l,g in add['results'].items():old['results'][l].update(g)
            for step in (1600,2400):
                p=HERE/'development'/str(step)/m/f'{start}.json'
                while not p.is_file():time.sleep(1)
                for l,g in read(p)['results'].items():old['results'][l].update({f'{tag}-{step}':v for tag,v in g.items()})
            rows.append(old)
        all_rows[m]=rows
    rng=np.random.default_rng(882013);draw=np.zeros((12000,8))
    for f in DESIGN['folds'].values():
        ix=[MISSIONS.index(m) for m in sorted(f)];draw[:,ix]=rng.multinomial(4,[.25]*4,12000)/8
    groups={}
    for l,_ in LEVELS:
        l=str(l);tags=['camera','camera_bm_four','camera_five']+[f'{k}-{st}' for st in (1600,2400) for k in ('spatial','causal','distilled')]
        a={tag:np.stack([report.mission_summary(all_rows[m],l,tag) for m in MISSIONS]) for tag in tags}
        pooled={k:float(10*np.log10(255**2/z[:,-1].mean())) for k,z in a.items()}
        result={}
        for tag,z in a.items():
            ds=z[:,0]-a['camera'][:,0]
            r=report.compare(z,[a['camera']],draw)
            result[tag]=dict(mean_full_gain=float(np.mean(ds)),paired_ci=r['ci'][0],pooled_gain=pooled[tag]-pooled['camera'],wins=int(np.sum(ds>0)),
                vs_camera=ds.tolist(),mean=z.mean(0).tolist(),pooled=pooled[tag],means_by_mission=z.tolist())
        groups[l]=result
    candidates=[f'{k}-{s}' for s in (1600,2400) for k in ('causal','distilled')]
    rank=lambda a:(-min(groups['50'][a]['mean_full_gain'],groups['50'][a]['pooled_gain']),int(a.split('-')[1]),int(a.startswith('distilled')))
    chosen=sorted(candidates,key=rank)[0];q=groups['50'][chosen]
    gates=dict(dark=q['mean_full_gain']>=.20,pooled=q['pooled_gain']>=.10,missions=q['wins']>=5,
        medium=groups['200'][chosen]['mean_full_gain']>=-.10,bright=groups['1000'][chosen]['mean_full_gain']>=-.10)
    step=int(chosen.split('-')[1]);kind=chosen.split('-')[0]
    weights={f:sha(HERE/'weights'/f/f'{step}-{kind}.pt') for f in DESIGN['folds']}
    save_json(HERE/'development.json',dict(chosen=chosen,step=step,mode=kind,weights=weights,quality_gates=gates,quality_pass=bool(all(gates.values())),metrics=report.METRICS,
        missions=MISSIONS,windows=24,starts=starts,groups=groups))
    print(chosen,gates,flush=True)
if __name__=='__main__':main()
