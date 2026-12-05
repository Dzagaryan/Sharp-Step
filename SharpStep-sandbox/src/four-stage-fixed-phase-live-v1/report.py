"""Preregistered within-phase contrasts and absolute motor-tick differences per frame."""
import csv,json,sys,time
from pathlib import Path
import numpy as np
from scipy.stats import t
from receipts import H,D,keys,read,save
cut=dict(gain_rgb=5.,gain_motor=5.,psnr=-.10,crop=-.10,epe=.020,retention_pp=-3.)
def interval(vals):
    a=list(vals)
    if not a or None in a:return dict(n=len(a),mean=None,lo=None,hi=None)
    m=float(np.mean(a));n=len(a);h=float(np.std(a,ddof=1)*t.ppf(.975,n-1)/np.sqrt(n)) if n>1 else None
    return dict(n=n,mean=m,lo=m-h if h is not None else None,hi=m+h if h is not None else None)
def make():
    cases={x['route']:x for x in [read(f) for f in sorted((H/'scores').glob('*.json'))]}
    rows=[];groups={};shift={};phase_summary={}
    for phase in (0,5,10):
        selected=[r for r in cases.values() if r['phase_ms']==phase]
        if not selected:continue
        for a in keys:
            rs=[s['cases'][a] for s in selected]
            phase_summary[f'{phase}/{a}']=dict(starts=len(rs),raw=interval(z['p95']['raw_ms'] for z in rs),wait=interval(z['p95']['sensor_wait_ms'] for z in rs),ready=interval(z['p95']['ready_ms'] for z in rs),motor=interval(z['p95']['applied_ms'] for z in rs),selected=sum(z['selected'] for z in rs),marker=sum(z['markers'] for z in rs),assigned=sum(z['assigned'] for z in rs),engineering=sum(z['engineering'] for z in rs),stability=sum(z['stability'] for z in rs),fresh_all_at_raw=sum(z['sensor']['fresh_at_raw'] for z in rs),timeout=sum(z['sensor']['timeout'] for z in rs))
        for pair in ('A/B-mid','B-mid/V-mid','A/V-mid'):
            rs=[(s['start'],s['pairs'][pair]) for s in selected]
            metrics={k:interval(r[k] for _,r in rs) for k in cut}
            gates={k:bool(v['lo'] is not None and (v['hi']<=cut[k] if k=='epe' else v['lo']>=cut[k])) for k,v in metrics.items()}
            en=sum(r['engineering'] for _,r in rs);support=sum(any(w['common'] for w in r['windows']) for _,r in rs)
            ticks={k:sum(r[k] for _,r in rs) for k in ('earlier','same','later','missing')};n=sum(ticks.values())
            tick_earlier=interval(100*r['earlier']/len(r['ticks_comparator_minus_reference']) for _,r in rs)
            groups[f'{phase}/{pair}']=dict(starts=len(rs),engineering=en,support=support,metrics=metrics,gates=gates,passes=en==support==6 and all(gates.values()),ticks=ticks,pct_earlier_one_tick=tick_earlier)
            for body,r in rs:rows.append(dict(start=body,phase_ms=phase,pair=pair,**{k:r[k] for k in cut},**{k:r[k] for k in ticks},engineering=r['engineering'],supported_windows=sum(w['common']>0 for w in r['windows'])))
    for ph in (5,10):
        for a in keys:
            rr=[]
            for s in sorted({x['start'] for x in cases.values()}):
                n=f'{s}-p{ph:02d}';old=s+'-p00'
                if not {n,old}<=cases.keys():continue
                be=cases[old]['cases'][a];la=cases[n]['cases'][a]
                rawdiff=[];reldiff=[]
                for i in D['primary_frame_ids']:
                    l=be['frames'][str(i)];r=la['frames'][str(i)];x=l['consumed_tick'];y=r['consumed_tick']
                    if x is None or y is None:
                        rawdiff.append(None);reldiff.append(None);continue
                    rawdiff.append(y-x);reldiff.append((y-r['base_tick'])-(x-l['base_tick']))
                counted=lambda s:dict(earlier=sum(v is not None and v<0 for v in s),same=s.count(0),later=sum(v is not None and v>0 for v in s),missing=s.count(None))
                delta=lambda key:None if be['p95'][key] is None or la['p95'][key] is None else be['p95'][key]-la['p95'][key]
                rr.append(dict(start=s,raw=delta('raw_ms'),ready=delta('ready_ms'),motor=delta('applied_ms'),absolute_ticks=counted(rawdiff),relative_to_center_tick=counted(reldiff),absolute_differences=rawdiff))
            shift[f'{ph}/{a}']=dict(n=len(rr),gain_ready=interval(r['ready'] for r in rr),gain_motor=interval(r['motor'] for r in rr),absolute_ticks={k:sum(r['absolute_ticks'][k] for r in rr) for k in ('earlier','same','later','missing')},routes=rr)
    return dict(complete=len(cases)==18,independent_starts=len({s['start'] for s in cases.values()}),assignments=3*len(cases),assigned_ids=sum(v['assigned'] for x in cases.values() for v in x['cases'].values()),groups=groups,within_arm_phase_shifts=shift,arm_phases=phase_summary,route_results=rows)
def fmt(v,dig):
    if v['mean'] is None or v['lo'] is None:return 'н/д'
    return f"{v['mean']:.{dig}f} [{v['lo']:.{dig}f}, {v['hi']:.{dig}f}]"
def table(res):
    print('| Фаза камеры (мс) | Сравнение | RGB (мс) | Применение (мс) | PSNR full (дБ) | PSNR crop8 | EPE (px) | Удержание (п.п.) | Выиграно / одинаковых / потеряно тактов по кадрам¹ |')
    print('|---:|---|---:|---:|---:|---:|---:|---:|---:|')
    for group,v in res['groups'].items():
        ph,pair=group.split('/',1);m=v['metrics'];k=v['ticks']
        print('|',ph,'|',pair,'|',' | '.join(fmt(m[n],dig) for n,dig in [('gain_rgb',1),('gain_motor',1),('psnr',3),('crop',3),('epe',3),('retention_pp',1)]),'|',f"{k['earlier']}/{k['same']}/{k['later']}",'|')
    print('\n¹ Числа кадров с более ранним, тем же, более поздним моторным тактом у левого метода. Пропуски сохраняются отдельно в JSON. Числа кадров не являются независимыми статистическими повторностями.')
if __name__=='__main__':
    if '--wait' in sys.argv:
        while not all((H/'scores'/f"{s['clip_id']}.json").exists() for s in D['clips']) or not (H/'audit.json').is_file():time.sleep(2)
    out=make();save(H/'results.json',out)
    if out['route_results']:
        with (H/'route-estimates.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=out['route_results'][0]);w.writeheader();w.writerows(out['route_results'])
    table(out)
