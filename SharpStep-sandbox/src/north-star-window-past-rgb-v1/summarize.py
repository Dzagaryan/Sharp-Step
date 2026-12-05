from pathlib import Path
from collections import Counter
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def safe(v):return float(v) if v is not None else None
def summary(x):
    s=x['summary'];rows=x['cases']
    h=[r['rgb_history'] for r in rows]
    slacks=[e['slack_ms'] for e in h if e['slack_ms'] is not None]
    ports=Counter(','.join(map(str,e['ids'])) for e in h)
    times=Counter(','.join(map(str,e['ms'])) for e in h)
    return dict(assigned=s['assigned'],supported=s['supported'],routes=s['routes'],changed_vs_sensor=s['changed_vs_sensor'],decisions=s['selection_counts']['adaptive'],
        means={k:s['arms']['adaptive'][k] for k in ('epe','retention','full','crop')},
        gain_s=s['pairs']['sensor_only'],gain_best=s['pairs'][s['strongest']],best=s['strongest'],
        positive=s['pairs']['sensor_only']['epe']['lower95']>0,stronger_gate=s['strict_pass'],mse_vs_sensor=s['mean_mse_difference_rgb_minus_sensor'],
        feature_pairs=len(slacks),slack_ms=dict(min=min(slacks),median=float(np.median(slacks)),max=max(slacks)) if slacks else None,
        frame_pairs=dict(ports),exposure_pairs=dict(times))
if __name__=='__main__':
    r={'train':summary(read(ROOT/'loo.json'))}
    for kind in ('confirm','wall'):
        r[kind]={k:summary(x) for k,x in read(ROOT/(kind+'.json')).items()}
    r['joint_positive']=all(x['positive'] for x in (r['train'],r['confirm']['native_F8'],r['wall']['native_F8']))
    r['train_prior_raw_parity']=sum(read(p)['checked_past_raw'] for p in (ROOT/'training-history').glob('*.json'))
    (ROOT/'summary.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
