"""Wait for the complete preregistered set; score clocks, common landmarks, and the six gates."""
import json,subprocess,sys,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;d=json.loads((H/'design.json').read_text())
while not all((H/'cases'/f'{r}-{a}'/'finished.txt').is_file() for r,a in d['assignments']):time.sleep(2)
with (H/'primary.log').open('w') as f:subprocess.run([sys.executable,str(H/'compare_bv.py')],stdout=f,check=True)
while not all((H/'scores'/f'{r}-{a}.json').is_file() for r,a in d['assignments'] if a!='A') or not (H/'audit.json').exists():time.sleep(2)
with (H/'secondary-tables.md').open('w') as f:subprocess.run([sys.executable,str(H/'verdict.py')],stdout=f,check=True)
bb=json.loads((H/'primary-bv.json').read_text());s=json.loads((H/'summary.json').read_text());audit=json.loads((H/'audit.json').read_text())
assert len(bb['routes'])==8 and len(s['cases'])==24 and len(s['routes'])==16 and len(audit)==24
assert all(v['assigned']==60 and len(v['optics'])==2 for v in audit.values())
p=bb['phases']['0']
cuts=dict(ready_gain=5.,motor_gain=5.,psnr=-.10,psnr_crop=-.10,epe=.020,retention_pp=-3.)
gates={k:bool(v[2] is not None and (v[2]<=cuts[k] if k=='epe' else v[1]>=cuts[k])) for k,v in p.items()}
engineering=sum(v['eligible'] for v in bb['routes']);support=sum(any(w['common'] for w in r['windows']) for r in bb['routes'])
timing={a:{} for a in ('A','B-mid','V-mid')}
for a,t in timing.items():
    vs=[v for k,v in s['cases'].items() if k.endswith('-'+a)]
    for key in ('raw_p95','ready_p95','motor_p95','wait_p95','raw_to_rgb_p95','last_row_rel_p95','pre_on_time'):
        samples=[v['timing'][key] for v in vs]
        t[key]=None if any(i is None for i in samples) else float(np.mean(samples))
    t.update(timeouts=sum(v['timing']['timeouts'] for v in vs),marker=sum(v['seen_marker'] for v in vs),selected=sum(v['selected'] for v in vs),assigned=60*len(vs))
conclusion=dict(primary='B versus V',intervals=p,bounds=gates,thresholds=cuts,paired_engineering=engineering,paired_support=support,passes=bool(all(gates.values()) and engineering==support==8),timing=timing,
                totalengineering=sum(v['eng_ok'] for v in s['cases'].values()),totalstability=sum(v['height_tilt_ok'] for v in s['cases'].values()),resets=sum(len(v['resets']) for v in s['cases'].values()),matched_optical_frames=2*len(audit))
(H/'verdict.json').write_text(json.dumps(conclusion,indent=2,allow_nan=False)+'\n')
with (H/'primary-table.md').open('w') as f:
    print('| Показатель | Средняя парная разность [95% ДИ] | Требование к границе ДИ | Выполнено |',file=f)
    print('|---|---:|---:|---|',file=f)
    names={'ready_gain':'p95 до RGB, V−B (мс)','motor_gain':'p95 до применения, V−B (мс)','psnr':'PSNR полного кадра, B−V (дБ)','psnr_crop':'PSNR crop8, B−V (дБ)','epe':'Ближний EPE, B−V (px)','retention_pp':'Удержание, B−V (п.п.)'}
    for k,(mean,lo,hi) in p.items():
        digs=1 if k in ('ready_gain','motor_gain','retention_pp') else 3
        fmt=lambda n:'н/д' if n is None else f'{n:.{digs}f}'
        cut='≤' if k=='epe' else '≥'
        print(f"| {names[k]} | {fmt(mean)} [{fmt(lo)}, {fmt(hi)}] | {cut}{cuts[k]} | {'да' if gates[k] else 'нет'} |",file=f)
subprocess.run(['sha256sum','--quiet','-c','registration.sha256'],cwd=H,check=True)
print(json.dumps(conclusion))
