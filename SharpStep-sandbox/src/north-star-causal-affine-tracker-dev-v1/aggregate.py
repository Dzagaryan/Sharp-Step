from itertools import product
from pathlib import Path
import argparse,json
import numpy as np
from scipy.stats import t
D=Path(__file__).resolve().parent
def rd(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=1,sort_keys=True,allow_nan=False)+'\n')
def stat(v):
    a=np.array(list(v.values()));assert len(a)==3
    m=float(a.mean());w=float(t.ppf(.975,2)*a.std(ddof=1)/np.sqrt(3));return dict(mean=m,interval=[m-w,m+w],families=v)
def paired(a,b,sign):return stat({f:sign*(a['families'][f]-b['families'][f]) for f in a['families']})
def aggregate(src):
    data=[rd(p) for p in sorted(src.glob('*.json'))];assert len(data)==9
    by={x['family']:[r for r in data if r['family']==x['family']] for x in data};out={}
    for group in ['all','panel']:
        single={};contrasts={}
        for s in data[0]['cases']:
            for m in ('original_LK','local_affine'):
                key=s+'_'+m;v={}
                for k in ('epe','retention','mean_step_epe'):
                    v[k]=stat({f:float(np.mean([q['cases'][s]['methods'][m]['metrics'][group][k] for q in rows])) for f,rows in by.items()})
                for k in ('n','retained','lost','fallback','affine','lost_steps'):
                    v[k]=sum(q['cases'][s]['methods'][m]['metrics'][group][k] for q in data)
                for k in ('full','crop8'):
                    if s!='sharp':v[k]=stat({f:float(np.mean([q['cases'][s]['PSNR'][k] for q in rows])) for f,rows in by.items()})
                single[key]=v
        pairlist=[(s+'_local_affine',s+'_original_LK') for s in data[0]['cases']]
        pairlist+=[(p+'_'+m,b+'_'+m) for m in ('original_LK','local_affine') for p in ('P','T68','T94','S') for b in ('S','photon8','raw8') if p!=b]
        gains={}
        for a,b in pairlist:
            dif={}
            for k,sign in [('epe',-1),('mean_step_epe',-1),('retention',1),('full',1),('crop8',1)]:
                if k in single[a] and k in single[b]:dif[k]=paired(single[a][k],single[b][k],sign)
            gains[a+' vs '+b]=dif
        inter={}
        for k in ('epe','retention','full','crop8'):
            a=gains['P_local_affine vs S_local_affine'][k];b=gains['P_original_LK vs S_original_LK'][k];inter[k]=paired(a,b,1)
        primary=gains['photon8_local_affine vs photon8_original_LK']
        out[group]=dict(methods=single,pairs=gains,interaction_P_vs_S=inter,primary=dict(point_epe=bool(primary['epe']['mean']>=.02),positive_lower=bool(primary['epe']['interval'][0]>0),retention=bool(primary['retention']['mean']>=-.03)))
    changed=0
    for q in data:
        a,b=q['cases']['S'],q['cases']['P'];changed+=sum(x!=y for x,y in zip(a['schedule'],b['schedule']))
        assert all((i==j)==(x==y) for i,j,x,y in zip(a['schedule'],b['schedule'],a['RGB_sha'],b['RGB_sha']))
    return dict(groups=out,coverage=dict(families=3,cases=9,unique_initial_xyz=81,num_initial_queries=sum(len(q['targets']) for q in data),panels=78,frames=108,diverging_S_P_RGB=changed,
                                        individual_query_composition_checks=2*sum(len(q['probes']) for q in data),modified_future_prefix_checks=9*7))
def time_report(src):
    a=[rd(p) for p in sorted(src.glob('*.json'))];out={}
    for st in a[0]:
        out[st]={}
        for met in a[0][st]:
            frame=[v for s in a for v in s[st][met][1:]];first=[s[st][met][0] for s in a];assert len(frame)==99
            out[st][met]=dict(updates=len(frame),p50=float(np.median(frame)),p95=float(np.percentile(frame,95)),init_p95=float(np.percentile(first,95)),maximum=max(frame))
    return out
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('src',type=Path);a.add_argument('dest',type=Path);a.add_argument('--time',type=Path);s=a.parse_args();save(s.dest,aggregate(s.src));
    if s.time:save(D/'timing.json',time_report(s.time))
