from pathlib import Path
import argparse,json
import numpy as np
from scipy.stats import t
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def save(p,o):p.write_text(json.dumps(o,allow_nan=False,sort_keys=True,indent=1)+'\n')
def stat(v):
    a=np.array(list(v.values()))
    if not len(a):return None
    mu=float(a.mean());h=float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))) if len(a)>1 else None
    return dict(mean=mu,families=v,interval=[mu-h,mu+h] if h is not None else None)
def aggregate(folder):
    cases=[read(p) for p in sorted(folder.glob('*.json'))];assert len(cases)==18
    out={}
    for stage in ['board','natural']:
        chosen=[r for r in cases if r['stage']==stage];families={r['family']:[x for x in chosen if x['family']==r['family']] for r in chosen}
        def summary(method,k):
            by={}
            for f,rows in families.items():
                vals=[s['metrics'][method][k] for s in rows if s['metrics'][method][k] is not None]
                if vals:by[f]=float(np.mean(vals))
            return stat(by)
        modes=sorted(chosen[0]['metrics'])
        measures={m:{k:summary(m,k) for k in ('epe','retention','full','crop8','panel')} for m in modes}
        comparators={}
        for a in modes:
            ms='20' if a.endswith('20') else '8'
            refs=['raw8','photon8','raw20','photon20','GeomH'+ms,'GeomJ'+ms,'GeomR'+ms,'GeomHP'+ms]
            if 'DeepBlind'+ms in modes:refs.append('DeepBlind'+ms)
            for b in refs:
                if a==b:continue
                pair={}
                for k in measures[a]:
                    if not measures[a][k] or not measures[b][k]:continue
                    x,y=measures[a][k]['families'],measures[b][k]['families'];sgn=-1 if k=='epe' else 1;assert x.keys()==y.keys()
                    pair[k]=stat({f:sgn*(x[f]-y[f]) for f in x})
                comparators[a+' vs '+b]=pair
        changes={}
        for key in chosen[0]['changes']:
            v=[r['changes'][key] for r in chosen];cnt=sum(x['components'] for x in v);n=sum(x['changed'] for x in v)
            changes[key]=dict(components=cnt,changed=n,fraction=n/cnt)
            if 'sum_abs' in v[0]:changes[key].update(mean_abs=sum(x['sum_abs'] for x in v)/cnt,maximum=max(x['maximum'] for x in v))
            else:changes[key]['changed_frames']=sum(x['frames_changed'] for x in v)
        times={}
        for k in chosen[0]['timing']:
            values=[v for row in chosen for v in row['timing'][k]]
            times[k]=dict(n=len(values),p50=float(np.median(values)),p95=float(np.percentile(values,95)))
        checks={}
        for k,pair in comparators.items():
            if not all(x in pair for x in ('epe','retention','full','crop8')):continue
            checks[k]=bool(pair['epe']['mean']>=.02 and pair['epe']['interval'][0]>0 and pair['retention']['mean']>=-.03 and pair['full']['mean']>=-.1 and pair['crop8']['mean']>=-.1)
        out[stage]=dict(support={r['clip']:r['support'] for r in chosen},methods=measures,contrasts=comparators,gates=checks,changes=changes,timing=times)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('out',type=Path);a=p.parse_args();save(a.out,aggregate(a.folder))
