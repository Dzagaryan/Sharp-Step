"""Family of three sister trajectories provides one paired observation per start."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

METRICS=('epe','retention','full','crop8')

def ci(values):
    x=np.array(values,dtype='f8')
    m=x.mean();half=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return dict(n=len(x),mean=float(m),ci=[float(m-half),float(m+half)])

def summary(src):
    cases={p.stem:json.loads(p.read_text()) for p in sorted(src.glob('*.json'))}
    assert len(cases)==36
    curves={}
    for i in range(1,13):
        route=f'confirm-{i:02}'
        rows=[cases[route+'-'+b] for b in ('hold','positive','negative')]
        curves[route]={op:{k:float(np.mean([r['scores'][op][k] for r in rows])) for k in METRICS}
                      for op in ('F8','raw8','warm','cold')}
    stats={op:{k:ci([r[op][k] for r in curves.values()]) for k in METRICS}
            for op in ('F8','raw8','warm','cold')}
    differences={}
    for a,b in [('warm','F8'),('cold','F8'),('warm','raw8'),('warm','cold')]:
        comparisons={}
        for k in METRICS:
            per={name:((-1 if k=='epe' else 1)*(r[a][k]-r[b][k])) for name,r in curves.items()}
            comparisons[k]=dict(**ci(list(per.values())),per_start=per)
        differences[a+' vs '+b]=comparisons
    gain=differences['warm vs F8']
    limits={'epe':.020,'retention':-.03,'full':-.10,'crop8':-.10}
    eligibility={k:gain[k]['ci'][0]>=v for k,v in limits.items()}
    donors=[slack for r in cases.values() for slack in r['native_previous_ms'][1:]]
    return dict(routes=12,cases=36,primary_frames=432,source_frames=648,warmup_frames=216,
        warmup_internal_eligible=612,history_used=sum(sum(r['allowed']) for r in cases.values()),
        min_native_donor_lead_ms=min(donors),
        candidate_changed=sum(x!=y for r in cases.values() for x,y in zip(r['scores']['F8']['frames_sha'],r['scores']['warm']['frames_sha'])),
        warm_cold_identical_frames=sum(x==y for r in cases.values() for x,y in zip(r['scores']['cold']['frames_sha'],r['scores']['warm']['frames_sha'])),
        support={k:sum(r[k] for r in cases.values()) for k in ('detected','visible','eligible')},
        retained={k:sum(r['scores'][k]['retained'] for r in cases.values()) for k in stats},
        stats=stats,contrasts=differences,gates=eligibility,by_start=curves)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('src',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(summary(a.src),sort_keys=True,indent=2,allow_nan=False)+'\n')
