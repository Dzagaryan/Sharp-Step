import json
import sys
import time
import numpy as np
from core import HERE,PARENT
sys.path.insert(0,str(PARENT/'competitors'))
from paths import DESIGN,MISSIONS,LEVELS,module,save_json,sha

def read(p):return json.loads(p.read_text())
def main():
    report=module('frozen_camera_paired_summary',PARENT/'report.py')
    rows={};corr={m:[] for m in MISSIONS};starts=(123,442,636)
    for m in MISSIONS:
        obs=[]
        for start in starts:
            p=HERE/'development'/m/f'{start}.json'
            while not p.is_file():time.sleep(1)
            r=read(p)
            for tag in ('bm','five'):
                b=read(PARENT/'competitors/scores'/tag/m/f'{start}.json')
                for l,g in b['results'].items():r['results'][l].update(g)
            obs.append(r)
        rows[m]=obs
    draw=np.zeros((12000,8));rng=np.random.default_rng(882013)
    for f in DESIGN['folds'].values():
        ix=[MISSIONS.index(m) for m in sorted(f)];draw[:,ix]=rng.multinomial(4,[.25]*4,12000)/8
    groups={};candidates=[f'{k}-{s}' for s in (1600,3200) for k in ('current','history','distilled')]
    for l,_ in LEVELS:
        l=str(l);tags=['anchor','fixed_linear','camera_bm_four','camera_five']+candidates
        a={tag:np.stack([report.mission_summary(rows[m],l,tag) for m in MISSIONS]) for tag in tags}
        pooled={k:float(10*np.log10(255**2/z[:,-1].mean())) for k,z in a.items()}
        group={}
        for tag,z in a.items():
            ds=z[:,0]-a['anchor'][:,0];summ=report.compare(z,[a['anchor']],draw)
            group[tag]=dict(mean_full_gain=float(np.mean(ds)),paired_ci=summ['ci'][0],pooled_gain=pooled[tag]-pooled['anchor'],
                wins=int(sum(ds>0)),per_mission_full_gain=ds.tolist(),mean=z.mean(0).tolist(),pooled=pooled[tag],means_by_mission=z.tolist())
        oracle=np.stack([[w['results'][l]['oracle_tile']['quality']['rgb']['db'][0] for w in rows[m]] for m in MISSIONS]).mean(1)
        group['oracle_tile']=dict(full_db=float(np.mean(oracle)),full_gain=float((oracle-a['anchor'][:,0]).mean()))
        groups[l]=group
    rank=lambda a:(-min(groups['50'][a]['mean_full_gain'],groups['50'][a]['pooled_gain']),
        int(a.split('-')[1]),int(a.startswith('distilled')),int(not a.startswith('current')))
    chosen=sorted(candidates,key=rank)[0];q=groups['50'][chosen];step=int(chosen.split('-')[1]);kind=chosen.split('-')[0]
    gates=dict(dark=q['mean_full_gain']>=.20,pooled=q['pooled_gain']>=.10,missions=q['wins']>=5,
        medium=groups['200'][chosen]['mean_full_gain']>=-.10,bright=groups['1000'][chosen]['mean_full_gain']>=-.10)
    checks=[v for ms in rows.values() for w in ms for v in w['identity'].values()]
    save_json(HERE/'development.json',dict(chosen=chosen,step=step,mode=kind,weights={f:sha(HERE/'weights'/f/f'{step}-{kind}.pt') for f in DESIGN['folds']},
        quality_gates=gates,quality_pass=bool(all(gates.values())),metrics=report.METRICS,missions=MISSIONS,windows=24,starts=starts,groups=groups,
        identity_color_values=sum(v['identity_color_values'] for v in checks),identity_max=max(v['max_lsb'] for v in checks),
        greatest_archived_parent_psnr_difference=max(abs(v['archived_reference_full_db_difference']) for v in checks)))
    print(chosen,gates,flush=True)
if __name__=='__main__':main()
