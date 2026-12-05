from itertools import combinations
import argparse,json
from pathlib import Path
import numpy as np
from scipy.stats import t
def rd(p):return json.loads(p.read_text())
def desc(values):
    a=np.array(list(values.values()));n=len(a)
    if n<1:return dict(n=0,mean=None,interval=None,families=values)
    m=float(np.mean(a));w=float(t.ppf(.975,n-1)*np.std(a,ddof=1)/np.sqrt(n)) if n>1 else None
    return dict(n=n,mean=m,interval=[m-w,m+w] if w is not None else None,families=values)
def aggregate(src):
    cases=[rd(p) for p in sorted(src.glob('*.json'))];assert len(cases)==9
    families={x['family']:[r for r in cases if r['family']==x['family']] for x in cases}
    modes=list(cases[0]['full']['methods']);sumr={};geom={};div={}
    for period in ['full','early']:
        summary={};pairs={};g={}
        for mode in modes:
            def vals(r):
                q=r[period]['methods'][mode]
                return dict(epe=q['common']['epe'] if q['common'] else None,retention=q['common']['retention'] if q['common'] else None,
                      epe_all_visible=q['visible']['epe'] if q['visible'] else None,full=q['full']['mean_db'],crop8=q['crop8']['mean_db'],
                      pooled_full=q['full']['pooled_db'],pooled_crop=q['crop8']['pooled_db'])
            vals_by={}
            for k in vals(cases[0]):
                units={}
                for fam,rows in families.items():
                    v=[vals(r)[k] for r in rows if vals(r)[k] is not None]
                    if v:units[fam]=float(np.mean(v))
                vals_by[k]=desc(units)
            summary[mode]=vals_by
        checks=[(f'{a}{ms}',comp) for ms in [8,20] for a in ('HP','truth','H') for comp in ['photon8','raw8','photon'+str(ms),'H'+str(ms),'HP'+str(ms)] if f'{a}{ms}'!=comp]
        for a,b in checks:
            key=a+' vs '+b;pairs[key]={}
            for k,q in summary[a].items():
                va=q['families'];vb=summary[b][k]['families'];assert va.keys()==vb.keys()
                s=-1 if k in ('epe','epe_all_visible') else 1
                pairs[key][k]=desc({fam:(v-vb[fam])*s for fam,v in va.items()})
        for ms in ['8','20']:
            g[ms]={}
            for metric in ['w2_mse','ordered_mse','centroid_mse']:
                per={}
                for mode in ['H','HP']:
                    family={}
                    for fam,rows in families.items():
                        z=[w['exposure'][ms]['geometry'][mode][metric] for r in rows for w in r['frames'] if period=='full' or w['before_sensor']]
                        family[fam]=float(np.sqrt(np.mean(z)))
                    per[mode]=desc(family)
                per['gain']=desc({f:v-per['HP']['families'][f] for f,v in per['H']['families'].items()});g[ms][metric]=per
        coverage=dict(assigned=len(cases),supported=sum(r[period]['eligible']>0 for r in cases),detected=sum(r[period]['detected'] for r in cases),
                   visible=sum(r[period]['visible'] for r in cases),eligible=sum(r[period]['eligible'] for r in cases),excluded=[r['clip'] for r in cases if not r[period]['eligible']],
                   frames=sum(len(r['frames']) if period=='full' else r['early_frames'] for r in cases))
        sumr[period]=dict(coverage=coverage,methods=summary,contrasts=pairs)
        geom[period]=g
    for fam,rows in families.items():
        div[fam]={}
        for ms in ['8','20']:
            counts={}
            for k in range(12):
                x=[r['frames'][k] for r in rows];outputs=[v['exposure'][ms]['outputs'] for v in x]
                if all(v['before_sensor'] for v in x):
                    assert len({a['H']['pose'] for a in outputs})==1
                    assert len({str(v['latest']) for v in x})==1
                counts[k+48]=dict(sensor_poses=len(set(o['H']['pose'] for o in outputs)),plan_poses=len(set(o['HP']['pose'] for o in outputs)),before_sensor=all(v['before_sensor'] for v in x))
            div[fam][ms]=counts
    gates={}
    for ms in [8,20]:
        for b in ['H'+str(ms),'photon8','raw8']:
            key='HP'+str(ms)+' vs '+b;row=sumr['full']['contrasts'][key];gates[key]={}
            for k,v in dict(epe=.02,retention=-.03,full=-.10,crop8=-.10).items():gates[key][k]=dict(point=row[k]['mean']>=v,lower=row[k]['interval'][0]>=v)
    return dict(windows=sumr,geometry=geom,case_frontiers={r['clip']:r['first_sensor_s'] for r in cases},sibling_pose_hashes=div,gates=gates)
def time_summary(src):
    data=[rd(p) for p in sorted(src.glob('*.json'))];assert len(data)==9
    rows=[v for r in data for v in r['times']];out={}
    for ms in (8,20):
        for arm in ('H','HP','truth'):
            x=[v for v in rows if v['ms']==ms and v['arm']==arm];assert len(x)==108
            out[arm+str(ms)]={k:dict(p50=float(np.median([u[k] for u in x])),p95=float(np.percentile([u[k] for u in x],95))) for k in ('forecast_ms','map_ms','pre_ms','post_ms','until_open_ms','until_close_ms')}
            out[arm+str(ms)].update(n=len(x),by_open=sum(v['pre_ms']<=v['until_open_ms'] for v in x),by_close=sum(v['pre_ms']<=v['until_close_ms'] for v in x))
    return dict(cpus=sorted({r['cpu'] for r in data}),methods=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('out',type=Path);p.add_argument('--timing',action='store_true');a=p.parse_args()
    a.out.write_text(json.dumps((time_summary if a.timing else aggregate)(a.inputs),sort_keys=True,indent=1,allow_nan=False)+'\n')
