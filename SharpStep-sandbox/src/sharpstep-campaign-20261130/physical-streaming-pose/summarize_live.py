from pathlib import Path
import csv,json
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parent
MODES=('raw','late','light','eager')
def pct(v,p):
    return float(np.percentile(v,p)) if len(v) else None
def stats(v):
    return dict(median=pct(v,50),p95=pct(v,95),mean=float(np.mean(v)) if len(v) else None)
def cluster(rows,col):
    blocks=np.array([[r[col] for r in rows if r['b']==b] for b in range(8)])
    assert len(blocks)==8;v=blocks.mean(1)
    gen=np.random.default_rng(942517)
    means=v[gen.integers(8,size=(20000,8))].mean(1)
    return dict(mean=float(v.mean()),low=pct(means,2.5),high=pct(means,97.5),blocks=v.tolist())
def vector_err(a,b):
    if a is None and b is None:return 0.
    if (a is None)!=(b is None):return 180.
    return float(np.rad2deg((Rotation.from_rotvec(a).inv()*Rotation.from_rotvec(b)).magnitude()))
def save_csv(name,rows):
    with (ROOT/name).open('w') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def submit():
    summary={};windows=[];deadlines=[];blocks=[];parity=[];requests=[];cpu_diag=[];all_data={}
    for stage,num in [('prepared',48),('native',8)]:
        records=[json.loads(p.read_text()) for p in (ROOT/'results'/stage).glob('*/*.json')]
        assert len(records)==num*4,(stage,len(records))
        all_data[stage]={(r['j'],r['mode']):r for r in records}
        by=all_data[stage]
        for m in MODES:
            rows=sorted([r for r in records if r['mode']==m],key=lambda r:(r['b'],r['i']))
            frames=[f for r in rows for f in r['frames']]
            failedraw=[r for r in rows if by[r['j'],'raw']['pose'] is None]
            key=stage+'-'+m
            x=dict(n=num,ok=sum(r['pose'] is not None for r in rows),useful=sum(r['useful'] for r in rows),
                   fallback_calls=len(failedraw),additional=sum(r['useful'] for r in failedraw),
                   failedraw_receipt=stats([r['receipt_ms'] for r in failedraw]),successraw_receipt=stats([r['receipt_ms'] for r in rows if r not in failedraw]),
                   accepted_additional=sum(r['pose'] is not None for r in failedraw),
                   false_additional=sum(r['pose'] is not None and not r['useful'] for r in failedraw),
                   sign_reverse=sum(r['pose'] is not None and r['angle']>=1 and r['inverse']<=r['err'] for r in rows),
                   worse_zero=sum(r['pose'] is not None and r['err']>=r['angle'] for r in rows),
                   err=stats([r['err'] for r in rows]),endpoint=stats([r['receipt_ms'] for r in rows]),
                   age_frame=stats([f['lag'] for f in frames]),processing_frame=stats([f['work'] for f in frames]),
                   endpoint_cpu_frame=stats([r['p_cpu_ms']/37 for r in rows]),
                   drain_cpu_frame=stats([r['p_cpu_drain_ms']/37 for r in rows]),drain_lag=stats([r['drain_ms'] for r in rows]),
                   frames=len(frames),frame_before_next=sum(f['lag']<=f['spacing'] for f in frames),
                   fifo_drops=0,pose_gain=cluster([dict(b=r['b'],v=by[r['j'],'raw']['err']-r['err']) for r in rows],'v'),
                   relative_to_late=stats([vector_err(r['pose'],by[r['j'],'late']['pose']) for r in rows]))
            if stage=='prepared':
                x['preload']=stats([r['preload_ms'] for r in rows])
            else:
                for ch,s in enumerate(('left','right')):
                    xx=[r['source'][ch] for r in rows]
                    x[s]=dict(grabbed=sum(z['grabbed'] for z in xx),returned=sum(z['selected'] for z in xx),
                              age=stats([a for z in xx for a in z['lags']]),cpu=stats([z['thread_cpu_ms']/z['grabbed'] for z in xx]))
            summary[key]=x
            for r in rows:
                windows.append({k:r[k] for k in ['native','b','i','j','mode','path','angle','err','inverse','useful','receipt_ms','p_cpu_ms','p_cpu_drain_ms','drain_ms','period_ms']})
                if stage=='native':
                    old=all_data['prepared'][r['j'],m]
                    parity.append(dict(j=r['j'],mode=m,deg=vector_err(r['pose'],old['pose']),same_path=r['path']==old['path']))
            for b in range(8):
                rr=[r for r in rows if r['b']==b]
                blocks.append(dict(stage=stage,b=b,mode=m,n=len(rr),raw_fails=sum(by[r['j'],'raw']['pose'] is None for r in rr),
                     accepted=sum(r['pose'] is not None for r in rr),useful=sum(r['useful'] for r in rr),mean_err=np.mean([r['err'] for r in rr]),endpoint_p95=pct([r['receipt_ms'] for r in rr],95)))
            for ms in (10.,1000/30,100.,500.):
                timely=[r for r in rows if r['receipt_ms']<=ms];timed={r['j']:r for r in timely}
                deadlines.append(dict(stage=stage,mode=m,ms=ms,n=num,received=len(timely),accepted=sum(r['pose'] is not None for r in timely),
                    useful=sum(r['useful'] for r in timely),rescued_useful=sum(r['useful'] and by[r['j'],'raw']['pose'] is None for r in timely),
                    fallback_mean_deg=np.mean([r['err'] if r['j'] in timed else r['angle'] for r in rows])))
                if m=='eager':
                    compare=cluster([dict(b=r['b'],v=(by[r['j'],'late']['err'] if by[r['j'],'late']['receipt_ms']<=ms else r['angle'])-(r['err'] if r['receipt_ms']<=ms else r['angle'])) for r in rows],'v')
                    requests.append(dict(stage=stage,ms=ms,delta_error_late_minus_eager=compare['mean'],cl_low=compare['low'],cl_high=compare['high']))
    save_csv('windows.csv',windows);save_csv('deadlines.csv',deadlines);save_csv('blocks.csv',blocks);save_csv('parity.csv',parity);save_csv('timely-gains.csv',requests)
    for s in ('prepared','native'):
        pairs=all_data[s]
        for mode in MODES:
            rr=[r for (j,m),r in pairs.items() if m==mode]
            cpu_diag.append(dict(stage=s,mode=mode,all_CPU_per_input_frame_ms=sum(r['p_cpu_drain_ms'] for r in rr)/sum(len(r['frames']) for r in rr),
                total_nominal_two_CPU_load=sum(r['p_cpu_drain_ms'] for r in rr)/sum(2*r['period_ms'] for r in rr),
                largest_frame_cpu_ms=max(f['thread_cpu'] for r in rr for f in r['frames'])))
    save_csv('cpu.csv',cpu_diag);(ROOT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':submit()
