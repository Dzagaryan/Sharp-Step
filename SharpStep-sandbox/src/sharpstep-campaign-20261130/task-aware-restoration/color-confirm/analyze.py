"""Single pre-specified look, paired on native starts. Retain prefix starts with >=1 frame."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t
HERE=Path(__file__).resolve().parent
METRICS=('psnr','crop8','pooled')
def ci(x,alpha=.05):
    a=np.asarray(x,dtype=float)
    v=t.ppf(1-alpha/2,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)) if len(a)>1 else np.nan
    return dict(mean=float(a.mean()),lo=float(a.mean()-v),hi=float(a.mean()+v),n=len(a))
def analyze():
    keys=[f'{i:03}' for i in range(1,46)]
    for k in keys:assert (HERE/'scores'/f'{k}.json').is_file() and (HERE/'outcomes'/f'{k}.json').is_file()
    rows=[];status={};expected=450;seen=0;total={};gray_ok=True;absences=[]
    for k in keys:
        spec=json.loads((HERE/'outcomes'/f'{k}.json').read_text())
        result=json.loads((HERE/'scores'/f'{k}.json').read_text());status[k]=spec['status']
        rr=result['rows'];assert [r['frame'] for r in rr]==spec['eligible_frames']
        if not rr:absences.append(k);continue
        methods=sorted(rr[0]['methods']);data={};seen+=len(rr)
        for m in methods:
            series=[r['methods'][m] for r in rr];ss=sum(v['sse'] for v in series);n=sum(v['n'] for v in series)
            data[m]={q:float(np.mean([v[q] for v in series])) for q in METRICS[:2]}
            data[m]['pooled']=float(10*np.log10(65025*n/ss))
            if m not in total:total[m]=[0,0]
            total[m][0]+=ss;total[m][1]+=n
        gray_ok &= all(r['methods']['photon']['gray_sha']==r['methods']['proposed']['gray_sha'] for r in rr)
        rows.append(dict(id=k,status=status[k],count=len(rr),methods=data))
    different=[m for m in methods if m not in ('proposed','photon')]
    def paired(m,metric,rr=rows,a=.05):
        return ci([r['methods']['proposed'][metric]-r['methods'][m][metric] for r in rr],a)
    primary={q:paired('photon',q) for q in METRICS}
    complete=[r for r in rows if r['status']=='complete']
    competitors={m:{q:paired(m,q,a=.05/(len(different)*2) if q!='pooled' else .05) for q in METRICS} for m in different}
    result=dict(native_statuses={z:list(status.values()).count(z) for z in sorted(set(status.values()))},assignment_count=len(keys),
                coverage=seen/expected,observations=seen,missing_entire=absences,exact_gray=bool(gray_ok),primary=primary,
                complete_only={q:paired('photon',q,complete) for q in METRICS},comparisons=competitors,
                global_pooled_absolute={m:float(10*np.log10(65025*n/s)) for m,(s,n) in total.items()},
                absolute={m:{q:ci([r['methods'][m][q] for r in rows]) for q in METRICS} for m in methods},
                guard_pass=(seen/expected>=.95 and gray_ok and all(primary[q]['lo']>0 for q in METRICS[:2])),
                missing_frame_break_even_db=(-sum(r['count']*(r['methods']['proposed']['psnr']-r['methods']['photon']['psnr']) for r in rows)/(expected-seen)) if seen<expected else None,
                routes=rows)
    (HERE/'result.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('primary','coverage','native_statuses','guard_pass','comparisons')},indent=1))
if __name__=='__main__':analyze()
