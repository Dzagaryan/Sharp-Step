import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
from scipy.stats import t
D=Path(__file__).resolve().parent;R=D.parent;C=R/'north-star-common-landmark-preview-map-dev-v1';N=R/'north-star-fast-turn-preview-map-transfer-dev-v1'
def rd(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,sort_keys=True,indent=1,allow_nan=False)+'\n')
def stats(by):
    v=np.array(list(by.values()));assert len(v)==3
    mu=v.mean();h=t.ppf(.975,2)*v.std(ddof=1)/np.sqrt(3)
    return dict(mean=mu,interval=[mu-h,mu+h],families=by)
def result(src):
    rows=[rd(p) for p in sorted(src.glob('*.json'))];old={r['clip']:rd(C/'scores'/(r['clip']+'.json')) for r in rows}
    motion=rd(N/'results.json')['geometry']
    fam={r['family']:[s for s in rows if s['family']==r['family']] for r in rows};assert len(rows)==9 and len(fam)==3
    modes=[h+str(ms) for h in ('B','BP','A','AP') for ms in (8,20)]
    arm_clock={}
    for sizes in [8,20]:
        start=48;times=[]
        for f,lines in fam.items():
            a=[s['history'][i] for s in lines for i in range(12)]
            times+=a
            assert len(set(d['joint_sha'] for d in a if d['frame']==48))==1
            assert len(set(d['pred']['B'+str(sizes)]['pose'] for d in a if d['frame']==48))==1
        arm_clock=dict(sim_age_ms=dict(min=float(min(1000*(r['cutoff']-r['latest_motor']) for r in times)),max=float(max(1000*(r['cutoff']-r['latest_motor']) for r in times))),
                       same_tick_skipped=sum(r['equal_tick_excluded'] for r in times),external_preview_frames=len(times),
                       minimum_target_application_precedes_sample_host_ms=min((r['host_at_sample']-r['latest_target_host'])*1000 for r in times),
                       pending_changes={h:sum(r['pred'][h+str(sizes)]['pose']!=r['pred'][h+'P'+str(sizes)]['pose'] for r in times) for h in ('A','B')},
                       changed_frames={s['clip']:[v['frame'] for v in s['history'] if v['pred']['B'+str(sizes)]['pose']!=v['pred']['BP'+str(sizes)]['pose']] for s in rows})
    out={}
    for period,g in product(('full','early'),('all','board')):
        n=12 if period=='full' else 2;meas={}
        for m in modes+list(old[rows[0]['clip']]['metrics'][period].keys()):
            source=lambda r:r['metrics'][period][m] if m in modes else old[r['clip']]['metrics'][period][m]
            def value(case,k):
                v=source(case);return v[g][k] if k in ('epe','retention') else v[k]
            x={k:stats({f:float(np.mean([value(s,k) for s in ls])) for f,ls in fam.items()}) for k in ('epe','retention','full','crop8')}
            if m in modes:
                x['w2']=stats({f:float(np.sqrt(np.mean([h['pred'][m]['w2_mse'] for s in ls for h in s['history'][:n]]))) for f,ls in fam.items()})
            elif m in ('H8','HP8','H20','HP20'):
                a='HP' if m.startswith('HP') else 'H';ms=m[len(a):]
                x['w2']=motion[period][ms]['w2_mse'][a]
            meas[m]=x
        pairs={};gates={}
        for m in modes:
            ms='20' if m.endswith('20') else '8'
            for other in dict.fromkeys(['H'+ms,'HP'+ms,'truth'+ms,'S','raw8','photon8','A'+ms,'B'+ms,'AP'+ms,'BP'+ms]):
                if other==m:continue
                key=m+' vs '+other;v={}
                for k in meas[m]:
                    if k not in meas[other]:continue
                    e=-1 if k in ('epe','w2') else 1
                    v[k]=stats({f:float(e*(meas[m][k]['families'][f]-meas[other][k]['families'][f])) for f in fam})
                pairs[key]=v
                gate={}
                for test,threshold in [('noninfer',-.020),('improve',.020)]:
                    g1={k:{'point':bool(v[k]['mean']>=lim),'lower':bool(v[k]['interval'][0]>=lim)} for k,lim in [('epe',threshold),('retention',-.03),('full',-.10),('crop8',-.10)]}
                    gate[test]=dict(by_metric=g1,all_point=all(t['point'] for t in g1.values()),all_lower=all(t['lower'] for t in g1.values()))
                gates[key]=gate
        out[period+'_'+g]=dict(methods=meas,contrasts=pairs,gates=gates)
    return dict(periods=out,clock=arm_clock,coverage=dict(families=3,branches=9,frames=108,early_frames=18,unique_xyz=81,board_xyz=78,branch_xyz=243))
def clocks(src):
    raw=[r for p in sorted(src.glob('*.json')) for r in rd(p)];out={}
    for tag in sorted({r['mode'] for r in raw}):
        rows=[r for r in raw if r['mode']==tag];assert len(rows)==108
        ans={k:dict(p50=float(np.median([r[k] for r in rows])),p95=float(np.percentile([r[k] for r in rows],95))) for k in ('forecast_ms','pre_ms','post_ms')}
        for p in ('open','close'):ans['before_'+p]=sum(r['pre_ms']<=r[p+'_ms'] for r in rows)
        out[tag]=ans
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('src',type=Path);p.add_argument('out',type=Path);p.add_argument('--time',type=Path);a=p.parse_args()
    write(a.out,result(a.src))
    if a.time:write(D/'timing.json',clocks(a.time))
