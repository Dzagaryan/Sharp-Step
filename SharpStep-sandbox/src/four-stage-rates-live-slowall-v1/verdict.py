"""Paired route-level estimates and predeclared phase-specific gates."""
import csv,json,sys
from pathlib import Path
import numpy as np
from scipy.stats import t
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'four-stage-rates-live-v1'))
import summarize,repeat
summarize.H=H
d=json.loads((H/'design.json').read_text())
summarize.d=repeat.d=d
cutoffs=dict(ready_gain=5.,motor_gain=5.,psnr=-.10,psnr_crop=-.10,epe=.020,retention_pp=-3.)
def ci(vals):
    if None in vals:return dict(mean=None,lo=None,hi=None,n=len(vals))
    m=float(np.mean(vals));n=len(vals);margin=float(t.ppf(.975,n-1)*np.std(vals,ddof=1)/np.sqrt(n)) if n>1 else None
    return dict(mean=m,lo=None if margin is None else m-margin,hi=None if margin is None else m+margin,n=n)
def run(cohort,score):
    rows,cases=summarize.collect(cohort,score)
    lookup={r['clip_id']:r['phase'] for r in d['clips']}
    for r in rows:r['phase']=lookup[r['route']]
    stats={}
    for phase in (0,1,'all'):
        for arm in ('B-slowall','V-slowall'):
            rr=[r for r in rows if r['arm']==arm and (phase=='all' or r['phase']==phase)]
            if not rr:continue
            val={k:ci([r[k] for r in rr]) for k in cutoffs}
            passed={k:bool(v['hi'] is not None and (v['hi']<=cutoffs[k] if k=='epe' else v['lo']>=cutoffs[k])) for k,v in val.items()}
            num=8 if phase=='all' else 4
            eng=sum(r['engineering_pair'] for r in rr)
            support=sum(r['supported_windows']>0 for r in rr)
            stats[f'{phase}/{arm}']=dict(n=len(rr),engineering=eng,supported=support,intervals=val,bounds=passed,passes=bool(eng==support==num and len(rr)==num and all(passed.values())),quality_points_pass=sum(all(r[k] is not None and (r[k]<=v if k=='epe' else r[k]>=v) for k,v in cutoffs.items() if k not in ('ready_gain','motor_gain')) for r in rr))
    return dict(routes=rows,cases=cases,phases=stats)
if __name__=='__main__':
    results=run('cases','scores')
    (H/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    if results['routes']:
        with (H/'route-estimates.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=results['routes'][0]);w.writeheader();w.writerows(results['routes'])
    print('| Фаза | Сравнение с A | Пар в темпе / всего | RGB, мс | Мотор, мс | PSNR full, дБ | PSNR crop8 | EPE, px | Удержание, п.п. |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for group,v in results['phases'].items():
        phase,arm=group.split('/')
        seq=[]
        for k,i in v['intervals'].items():
            digits=1 if k in ('ready_gain','motor_gain','retention_pp') else 3
            seq.append('не определено' if i['mean'] is None or i['lo'] is None else f"{i['mean']:.{digits}f} [{i['lo']:.{digits}f}, {i['hi']:.{digits}f}]")
        print('|',phase,'|',arm,'|',f"{v['engineering']}/{v['n']}",'|',' | '.join(seq),'|')
