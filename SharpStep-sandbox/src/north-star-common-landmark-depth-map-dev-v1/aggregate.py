from collections import defaultdict
from itertools import product
import argparse,json
from pathlib import Path
import numpy as np
from scipy.stats import t
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=1,allow_nan=False)+'\n')
def stat(values):
    a=np.array(list(values.values())); assert len(a)==3
    u=float(a.mean());h=float(a.std(ddof=1)/np.sqrt(3)*t.ppf(.975,2));return dict(mean=u,interval=[u-h,u+h],families=values)
def stat_groups(groups,func):
    return stat({f:float(np.mean([func(r) for r in rows])) for f,rows in groups.items()})
def summarize(src):
    cases=[read(p) for p in sorted(src.glob('*.json'))];assert len(cases)==9
    groups={r['family']:[x for x in cases if x['family']==r['family']] for r in cases}
    result={}
    for period,mask in product(('full','early'),('all','board')):
        stats={};pairs={};gates={};n=12 if period=='full' else 2
        methods=cases[0]['metrics'][period].keys()
        for label in methods:
            met={}
            for k in ('epe','retention','full','crop8','panel_psnr'):
                def metric(case):
                    rec=case['metrics'][period][label];return rec[mask][k] if k in ('epe','retention') else rec[k]
                met[k]=stat_groups(groups,metric)
            stats[label]=met
        for m in methods:
            if '_' not in m:continue
            arm,key=m.split('_');ms='20' if arm.endswith('20') else '8';head=arm[:-len(ms)]
            cs=['raw8','photon8','S',arm+'_far',arm+'_near',arm+'_Z','H'+ms+'_'+key,'HP'+ms+'_'+key]
            for c in dict.fromkeys(cs):
                if m==c:continue
                gain={}
                for k in stats[m]:
                    s=-1 if k=='epe' else 1
                    ga=stats[m][k]['families'];gb=stats[c][k]['families']
                    gain[k]=stat({f:s*(ga[f]-gb[f]) for f in groups})
                p=m+' vs '+c;pairs[p]=gain
                checks={k:{'point':bool(gain[k]['mean']>=v),'lower':bool(gain[k]['interval'][0]>=v)} for k,v in [('epe',.02),('retention',-.03),('full',-.1),('crop8',-.1)]}
                gates[p]=dict(metrics=checks,point=all(v['point'] for v in checks.values()),lower=all(v['lower'] for v in checks.values()))
        proj={}
        for ms in (8,20):
            proj[str(ms)]={}
            for arm,depth in product(('O','H','HP'),('1.5','0.7','centerZ','trueXYZ')):
                for support in ('all','eligible'):
                    vals={}
                    for f,rows in groups.items():
                        # Same point count in the three branches of each physical family; metric averages over geometry first.
                        q=[p['projections'][arm][depth][support] for r in rows for p in r['profiles'] if p['ms']==ms and p['frame']<48+n]
                        vals[f]=float(np.sqrt(np.mean(q)))
                    proj[str(ms)].setdefault(arm,{}).setdefault(depth,{})[support]=stat(vals)
        cover={}
        for ms in (8,20):
            q=[p for r in cases for p in r['profiles'] if p['ms']==ms and p['frame']<48+n]
            cover[str(ms)]={k:sum(v[k] for v in q) for k in ('point_subposes','point_visible','all_pixel_subposes','valid_pixel_subposes','board_pixel_subposes','board_visible')}
            cover[str(ms)].update(min_anchor_z=min(v['min_anchor_z'] for v in q),max_anchor_z=max(v['max_anchor_z'] for v in q),centers=len(q))
        result[period+'_'+mask]=dict(methods=stats,contrasts=pairs,gates=gates,trajectory_projection_rmse_px192=proj,coverage=cover)
    return result
def timing(src):
    logs=[v for p in sorted(src.glob('*.json')) for v in read(p)];vals=defaultdict(list)
    for v in logs:
        for k in ('post_ms','base_ms','near_ms','dense_pair_ms','total_ms'):
            if k in v: vals[(v['mode'],v['ms'],k)].append(v[k])
    return {a+'_'+str(m)+'_'+k:{'n':len(v),'p50':np.median(v),'p95':np.percentile(v,95)} for (a,m,k),v in vals.items()}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scores',type=Path);p.add_argument('out',type=Path);p.add_argument('--timing',type=Path);a=p.parse_args();write(a.out,summarize(a.scores))
    if a.timing:write(D/'timing.json',timing(a.timing))
