"""Route-paired descriptive stats, signed gains and full input coverage."""
import argparse,json
from pathlib import Path
from itertools import product
import numpy as np
from scipy.stats import t

def read(path):
    return json.loads(path.read_text())

def save(path,value):
    path.write_text(json.dumps(value,allow_nan=False,sort_keys=True,indent=1)+'\n')

def describe(by_family):
    values=np.array(list(by_family.values()))
    assert len(values)==3
    mean=values.mean()
    half=t.ppf(.975,2)*values.std(ddof=1)/np.sqrt(3)
    return dict(mean=mean,interval=[mean-half,mean+half],families=by_family)

def summarize(directory,board):
    cases=[read(p) for p in sorted(directory.glob('*.json'))]
    assert len(cases)==9
    families=sorted({r['family'] for r in cases})
    all_points={f:len(next(r for r in cases if r['family']==f)['points']) for f in families}
    assert list(all_points.values())==[19,16,46]
    out={}
    for period,group in product(('full','early'),('all','board')):
        field='common' if group=='all' else 'board'
        observed={}
        for r in cases:
            family=r['family'];branch=r['branch']
            foil=board['families'][family]['routes'][branch]
            data={}
            for key,q in r['metrics'][period].items():
                data[key]=dict(epe=q[group]['epe'],retention=q[group]['retention'],full=q['full'],crop8=q['crop8'])
            if period=='full':
                for key in ('raw2','photon2','raw10','photon10','P'):
                    q=foil['groups'][field][key];s=foil['photo'][key]
                    data[key]=dict(epe=q['epe'],retention=q['retention'],full=s['full'],crop8=s['crop8'])
            observed.setdefault(family,[]).append(data)
        modes=list(data)
        assert all(len(v)==3 for v in observed.values())
        methods={k:{n:describe({f:float(np.mean([case[k][n] for case in rows])) for f,rows in observed.items()}) for n in ('epe','retention','full','crop8')} for k in modes}
        pairs={}
        for a in ('HP8','HP20','H8','H20','truth8','truth20'):
            for b in modes:
                if a==b:continue
                pairs[a+' vs '+b]={}
                for n in methods[a]:
                    aa,bb=methods[a][n]['families'],methods[b][n]['families'];sign=-1 if n=='epe' else 1
                    pairs[a+' vs '+b][n]=describe({f:sign*(aa[f]-bb[f]) for f in families})
        predefined=['S','raw8','photon8','H8','H20']
        ranking=sorted(predefined,key=lambda m:methods[m]['epe']['mean'])
        extras=['raw2','photon2','raw10','photon10','raw20','photon20']
        pool=predefined+extras if period=='full' else predefined
        broad=sorted(pool,key=lambda m:methods[m]['epe']['mean'])
        gates={}
        for ms in ('8','20'):
            for c in {'H'+ms,'photon8','raw8','S',ranking[0]}:
                key='HP'+ms+' vs '+c;p=pairs[key]
                gates[key]={m:{'point':bool(p[m]['mean']>=v),'lower_ci':bool(p[m]['interval'][0]>=v)} for m,v in [('epe',.020),('retention',-.03),('full',-.10),('crop8',-.10)]}
        out[period+'_'+group]=dict(methods=methods,contrasts=pairs,registered_comparators_rank_by_epe=ranking,extended_comparators_rank_by_epe=broad,gates=gates)
    coverage={'per_family':all_points,'unique_xyz':sum(all_points.values()),'point_branch':sum(all_points.values())*3,'board_only_xyz':sum(x['surface_id']==7 for f in families for x in board['families'][f]['points']),'all_branches':len(cases),'full_centers':len(cases)*12,'early_centers':len(cases)*2}
    return dict(coverage=coverage,periods=out)

def time_summary(src):
    t=[e for p in sorted(src.glob('*.json')) for e in read(p)]
    out={}
    for ms,a in product((8,20),('H','HP','truth')):
        rows=[v for v in t if v['arm']==a and v['ms']==ms]
        assert len(rows)==108
        pp={}
        for key in ('pre_ms','post_ms'):
            vals=[r[key] for r in rows];pp[key]=dict(p50=np.median(vals),p95=np.percentile(vals,95))
        offsets=[((r['frame']+.5)/30)-np.floor(((r['frame']+.5)/30-.020)*200+1e-8)/200 for r in rows]
        for which,s in [('by_open',-1),('by_close',1)]:pp[which]=sum(r['pre_ms']<=(o*1000+s*ms/2) for r,o in zip(rows,offsets)).item()
        out[a+str(ms)]=pp
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('output',type=Path);p.add_argument('--timing',type=Path);a=p.parse_args()
    board=read(Path('../north-star-common-landmark-optics-dev-v1/results.json'))
    save(a.output,summarize(a.directory,board))
    if a.timing:save(Path('timing.json'),time_summary(a.timing))
