"""Frozen 16-state B–V intersection of six prespecified confidence bounds."""
import csv,json,sys,time,hashlib
import numpy as np
from scipy.stats import t
from receipts import D,H,read,save
CUT={'gain_rgb':5.,'gain_motor':5.,'psnr':-.10,'crop':-.10,'epe':.020,'retention_pp':-3.}
def interval(v):
    if any(x is None for x in v):return dict(mean=None,lo=None,hi=None,n=len(v))
    vals=np.asarray(v,float);mean=float(vals.mean());margin=float(t.ppf(.975,len(v)-1)*vals.std(ddof=1)/np.sqrt(len(v)))
    return dict(mean=mean,lo=mean-margin,hi=mean+margin,n=len(v))
def percent(s):
    b=s['before']['cpus'];a=s['after']['cpus'];out={}
    for k in b:
        v=np.asarray(a[k])-np.asarray(b[k]);total=v[:8].sum()
        if total:out[k]=float(100*(total-v[3]-v[4])/total)
    return out
def run():
    results=[read(H/'scores'/f"{s['clip_id']}.json") for s in D['clips']]
    assert len(results)==16
    route=[];armstats={};audits={}
    for z in results:
        rid=z['route'];v=z['pairs']['B-mid/V-mid'];u={k:v[k] for k in CUT}
        u.update(start=rid,engineering=v['engineering'],window_support=sum(q['common']>0 for q in v['windows']),common_points=sum(q['common'] for q in v['windows']),
            earlier=v['earlier'],same=v['same'],later=v['later'],missing=v['missing'])
        for arm in ('B-mid','V-mid'):
            key=rid+'-'+arm;case=H/'cases'/key;d=z['cases'][arm];rows=list(d['frames'].values())
            actual=sum(x['applied_ms'] is not None and x['applied_ms']<=1000/30+1e-9 for x in rows)
            u[arm+'_timely']=int(actual)
            c=read(case/'station.json')
            kernels=percent(c);reserved=[0,2,4,6,8,9,10,11,12,14,16,17,18,19,20,21,22]
            h=read(case/'events.json');q=[f for f in h['frames'] if f['frame'] in D['primary_frame_ids']]
            ms95=lambda seq:float(np.quantile(seq,.95,method='inverted_cdf'))
            armstats[key]=dict(ready95=d['p95']['ready_ms'],raw95=d['p95']['raw_ms'],motor95=d['p95']['applied_ms'],wait95=d['p95']['sensor_wait_ms'],fresh_raw=d['sensor']['fresh_at_raw'],fresh_final=d['sensor']['fresh_at_cut'],timeouts=d['sensor']['timeout'],selected=d['selected'],assigned=d['assigned'],markers=d['markers'],timely=int(actual),
                timely_with_marker=int(sum(x['marker'] and x['applied_ms']<=1000/30+1e-9 for x in rows if x['applied_ms'] is not None)),engineering=d['engineering'],rtf=d['rtf'],fps=d['fps'],debt95=d['debt95'],terminal_debt=d['terminal_debt'],period95=d['period95'],height_tilt_ok=d['stability'],height=d['min_height'],tilt=d['max_tilt'],resets=d['resets'],
                raw_to_post95=ms95([(f['ready_host']-f['raw_host'])*1000 for f in q]),after_lock_kernel_busy_pct={str(i):kernels.get('cpu'+str(i)) for i in reserved},cpu_pressure_before=c['before']['cpu_pressure'],cpu_pressure_after=c['after']['cpu_pressure'])
            filemeta={}
            for file in ['vision/adc14.npy','vision/frames.npz','vision/warp.npy','vision/motor-rgb.npz','actors.npz','events.json','physics/trajectory.npz','wall-clock.npz','station.json']:
                path=case/file
                with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
                filemeta[file]=dict(path=str(path.relative_to(H)),bytes=path.stat().st_size,sha256=sha)
            audits[key]=filemeta
        route.append(u)
    cis={k:interval([r[k] for r in route]) for k in CUT}
    gates={k:bool(v['lo'] is not None and (v['hi']<=CUT[k] if k=='epe' else v['lo']>=CUT[k])) for k,v in cis.items()}
    engineering=sum(r['engineering'] for r in route);support=sum(r['window_support']>0 for r in route)
    status=dict(confirm=bool(engineering==support==16 and all(gates.values())),n=16,engineering_pairs=engineering,supported_starts=support,intervals=cis,bounds=gates,thresholds=CUT,abs_percentage_gain=interval([(r['B-mid_timely']-r['V-mid_timely'])*100/60 for r in route]),rows=route,cases=armstats)
    save(H/'results.json',status);save(H/'bytes-index.json',audits)
    with (H/'route-results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=route[0]);w.writeheader();w.writerows(route)
    with (H/'table.md').open('w') as f:
        print('| Метрика Б относительно В | Среднее [95% ДИ], 16 стартов | Требование к границе | Прошло |',file=f);print('|---|---:|---:|---|',file=f)
        names={'gain_rgb':'Выигрыш p95 до полного RGB, мс','gain_motor':'Выигрыш p95 до применения 12D, мс','psnr':'PSNR full, дБ','crop':'PSNR crop8, дБ','epe':'EPE, приведённый px192','retention_pp':'Удержание, п.п.'}
        for k,v in cis.items():
            fmt=lambda x:'∞ / н/д' if x is None else f'{x:.3f}'
            print(f"| {names[k]} | {fmt(v['mean'])} [{fmt(v['lo'])}, {fmt(v['hi'])}] | {'≤' if k=='epe' else '≥'}{CUT[k]} | {'да' if gates[k] else 'нет'} |",file=f)
    return status
if __name__=='__main__':run()
