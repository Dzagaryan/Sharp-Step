import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

H=Path(__file__).resolve().parent
BASE=('last','velocity','phase')
METHODS=('stock','last','velocity','phase','gyro','gyro_visual','oracle')
EARLY=('early_gyro','early_plan','early_wrong')
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
def vs(vals,method,base,metric):
    a=[];b=[];units=[]
    for unit,window in sorted(vals.items()):
        if any(w[method][metric] is None or w[base][metric] is None for w in window):continue
        a.append(np.mean([w[method][metric] for w in window]));b.append(np.mean([w[base][metric] for w in window]));units.append(unit)
    if not a:return None
    s=-1 if metric in ('epe','jump_epe','jump_pred') else 1
    a=np.array(a);b=np.array(b);v=(a-b)*s
    rng=np.random.default_rng(301105);ix=rng.integers(len(v),size=(20000,len(v)))
    return dict(delta=float(v.mean()),interval=list(np.quantile(v[ix].mean(axis=1),[.025,.975])) if len(v)>1 else None,
                positive=int(sum(v>1e-7)),negative=int(sum(v < -1e-7)),n=len(v),route=list(zip(units,v.tolist())))
def group(stage):
    rows=[read(f) for f in sorted((H/'scores'/stage).glob('*.json'))];assert len(rows)=={'train':40,'validation':10,'transfer':30,'fork':9}[stage]
    methods=METHODS+(EARLY if stage=='fork' else ())
    out={}
    for sched in ('normal','gap'):
        for sub in ('all','near1'):
            units=defaultdict(list);nb=0
            for r in rows:
                for w in r['windows']:
                    if w['schedule']==sched and w['methods']['last'][sub] is not None:
                        units[r['unit']].append({a:w['methods'][a][sub] for a in methods});nb+=w['methods']['last'][sub]['n']
            result=dict(units=len(units),landmark_windows=nb,windows=sum(len(v) for v in units.values()),means={},contrasts={})
            for a in methods:
                result['means'][a]={}
                for k in ('epe','ret','jump_epe','jump_pred','jump_flow'):
                    data=[np.mean([w[a][k] for w in rr if w[a][k] is not None]) for rr in units.values() if any(w[a][k] is not None for w in rr)]
                    result['means'][a][k]=float(np.mean(data)) if data else None
            pairs=[('gyro_visual',b) for b in ('stock',*BASE,'gyro','oracle')]+[('oracle',b) for b in ('stock',*BASE)]
            if stage=='fork':pairs += [('early_plan',b) for b in ('early_gyro','early_wrong','gyro_visual','velocity')]
            for a,b in pairs:
                result['contrasts'][a+'~'+b]={k:vs(units,a,b,k) for k in ('epe','ret','jump_epe','jump_pred','jump_flow')}
            out[sched+'_'+sub]=result
    timings={}
    for p in sorted((H/'traces'/stage).glob('*.npz')):
        with np.load(p) as z:
            for k in z.files:
                if k.endswith('_time'):
                    _,rem=k.split('_',1);schedule,rest=rem.split('_',1);arm=rest[:-5]
                    timings.setdefault((schedule,arm),[]).append(z[k])
    out['timing']={}
    for (schedule,arm),pieces in timings.items():
        t=np.concatenate(pieces)
        out['timing'][schedule+'_'+arm]=dict(pairs=len(t),wall_p50=float(np.median(t[:,0])),wall_p95=float(np.quantile(t[:,0],.95)),
            cpu_p50=float(np.median(t[:,1])),cpu_p95=float(np.quantile(t[:,1],.95)),reported_point_count_p50=float(np.median(t[:,2])))
    return out
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('stage');stage=arg.parse_args().stage
    report=group(stage);write(H/(stage+'-results.json'),report)
    if stage=='train':
        per={s:min(report[s+'_all']['contrasts']['gyro_visual~'+b]['epe']['delta'] for b in BASE) for s in ('normal','gap')}
        selected=max(per,key=per.get)
        write(H/'SELECTION.json',dict(stage='TRAIN only',chosen=selected,score=per,controls=BASE,criterion='maximum worst EPE gain on common all-landmark endpoint over last, velocity and phase; tie to normal'))
