"""Paired effects across exactly eight novel trajectories, with explicitly forecast receipt vs actual actuation."""
from pathlib import Path
import json
from math import sqrt
import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
KEYS=('epe','retention','full_db','crop_db')
PRIMARY=(('B','S'),('B','FP'),('BP','FP'),('BP','S'),('P','S'))
EXTRA=(('BP','B'),('AP','BP'),('FP','S'),('FP','P'),('S','F8_raw'),('S','F8_filter'),('S','F2_raw'),('S','F2_filter'))

def summary(array):
    a=np.asarray([v for v in array if v is not None],dtype=float)
    n=len(a)
    if n<2:return {'n':n,'mean':float(a[0]) if n else None,'ci95':None,'simultaneous_lower95':None}
    mean=float(a.mean());err=float(a.std(ddof=1)/sqrt(n))
    return dict(n=n,mean=mean,ci95=[mean-float(t.ppf(.975,n-1))*err,mean+float(t.ppf(.975,n-1))*err],
                simultaneous_lower95=mean-float(t.ppf(1-.05/20,n-1))*err)

def main():
    rows=[read(p) for p in sorted((HERE/'cases').glob('*.json'))]
    assert len(rows)==8 and len({r['seed'] for r in rows})==8
    policies=list(rows[0]['metrics']);arms={};contrasts={}
    for p in policies:
        arms[p]={k:summary([r['metrics'][p][k] for r in rows]) for k in KEYS}
    support=sum(r['common_eligible']>0 for r in rows)
    for pa,ref in PRIMARY+EXTRA:
        report={}
        for k in KEYS:
            vals=[]
            for r in rows:
                a,b=r['metrics'][pa][k],r['metrics'][ref][k]
                vals.append(None if a is None or b is None else (a-b)*(-1 if k=='epe' else 1))
            report[k]=dict(summary(vals),by_route=vals)
        gates={k:report[k]['simultaneous_lower95'] is not None and report[k]['simultaneous_lower95']>=th for k,th in
               {'retention':-.03,'full_db':-.10,'crop_db':-.10}.items()}
        gates['epe']=report['epe']['simultaneous_lower95'] is not None and report['epe']['simultaneous_lower95']>.020
        contrasts[pa+'-vs-'+ref]=dict(effect=report,gates=gates,primary=(pa,ref) in PRIMARY,
                                     passed=support==8 and all(gates.values()))
    out=dict(seeds=8,window_frames=96,supported=support,total_tracks=sum(r['common_eligible'] for r in rows),
        native_S_matched=sum(r['native_S_full_stream_rgb8_checked'] for r in rows),mismatches=[],
        active_preview_model=True,direct_new_observer_n=sum(r['new_visual_observer'] for r in rows),fallback=sum(len(r['native_S_fallback']) for r in rows),
        expected_arm_shorts={p:sum(s['choices'][p]['ms']==2 for r in rows for s in r['schedule']) for p in ('S','P','B','BP','AP','FP')},
        metrics=arms,comparisons=contrasts,by_route=[{'id':r['route'],'branch':r['branch'],'support':r['common_eligible'],
            'eligible_to_event_ms':r['nearest_event_margin_ms']} for r in rows])
    (HERE/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
