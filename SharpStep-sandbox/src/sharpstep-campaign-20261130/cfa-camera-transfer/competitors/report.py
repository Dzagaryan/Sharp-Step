"""Mission-paired comparison against the full tightened camera comparator set."""
import json
import time
import numpy as np
from scipy.stats import binomtest
from paths import BASE,HERE,PARENT,DESIGN,LEVELS,MISSIONS,module,save_json,sha

def read(p):return json.loads(p.read_text())
def summarize():
    primary=module('matched_camera_summary',PARENT/'report.py')
    rows={};cohort_seconds={};actual_dt=[]
    for m in MISSIONS:
        rows[m]=[]
        for s in DESIGN['test']:
            old=read(PARENT/'scores'/m/f'{s}.json')
            layers={}
            for kind in ['bm','five']:
                p=HERE/'scores'/kind/m/f'{s}.json'
                while not p.is_file():time.sleep(2)
                v=read(p)
                assert [v['mission'],v['start'],v['trained']]==[m,s,old['trained']] and m not in DESIGN['folds'][v['trained']]
                assert v['sensor']==sha(PARENT/'data/test'/m/f'{s}.npz')
                if kind=='bm':actual_dt.extend(1000*np.diff(v['centers']))
                for l,q in v['results'].items():
                    layers.setdefault(l,{}).update(q)
                    for tag,sec in v['processing_seconds'][l].items():
                        cohort_seconds.setdefault(tag,[]).append(sec/12)
            for l,g in layers.items():old['results'][l].update(g)
            rows[m].append(old)
    rng=np.random.default_rng(882013);draws=np.zeros((12000,8))
    for f in DESIGN['folds'].values():
        ix=[MISSIONS.index(t) for t in sorted(f)];draws[:,ix]=rng.multinomial(4,[.25]*4,12000)/8
    groups={}
    for l,_ in LEVELS:
        l=str(l)
        tags=sorted(rows[MISSIONS[0]][0]['results'][l])
        vals={k:np.stack([primary.mission_summary(rows[m],l,k) for m in MISSIONS]) for k in tags}
        previous=[k for k in tags if k.startswith(('raw8','raw12')) or k in ('source','procedural','old_cam','burst_rgb')]
        bms=['camera_bm_direct','camera_bm_four'];new=['camera_five']+bms
        sets=dict(previous=previous,bm=bms,five=['camera_five'],all=previous+new)
        checks={};a=vals['camera']
        for name,consider in sets.items():
            ds=np.stack([(a-vals[b])*primary.SIGN for b in consider],1)
            ids=ds.mean(0).argmin(0); rival=consider[ids[0]]
            r=primary.compare(a,[vals[b] for b in consider],draws)
            paired=ds[:,ids[0],0];wins=int(sum(paired>0))
            r.update(best_by_metric=[consider[t] for t in ids],wins=wins,win_ci=list(binomtest(wins,8).proportion_ci()),
                full_deltas=dict(zip(MISSIONS,paired.tolist())),leave_one_minmax=[float(min(ds[np.arange(8)!=i].mean(0).min(0)[0] for i in range(8))),
                float(max(ds[np.arange(8)!=i].mean(0).min(0)[0] for i in range(8)))])
            checks[name]=r
        groups[l]=dict(means={k:a.mean(0).tolist() for k,a in vals.items()},by_mission={k:a.tolist() for k,a in vals.items()},
            pooled={k:10*np.log10(255**2/a[:,-1].mean()) for k,a in vals.items()},contrasts=checks)
    save_json(HERE/'results.json',dict(missions=MISSIONS,windows=sum(map(len,rows.values())),metrics=primary.METRICS,
        capture_interval_ms=dict(min=min(actual_dt),median=np.median(actual_dt),max=max(actual_dt)),groups=groups,
        amortized_seconds_per_frame={k:dict(p50=np.median(v),p95=np.quantile(v,.95),pooled_seconds=sum(v)*12,windows_doses=len(v)) for k,v in cohort_seconds.items()}))
if __name__=='__main__':summarize()
