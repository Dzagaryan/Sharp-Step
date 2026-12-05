"""Paired group inference. Families, never frames, are the independent units."""
import argparse, math
from pathlib import Path
import numpy as np
from scipy.stats import t,binomtest
from shared import H,D,BRANCH,read,write
def desc(a):
    a=np.asarray(a,dtype='f8');n=len(a)
    if not n:return None
    r=np.random.default_rng(261126577);boot=a[r.integers(n,size=(20000,n))].mean(axis=1)
    m=float(a.mean());h=t.ppf(.975,n-1)*a.std(ddof=1)/np.sqrt(n) if n>1 else None
    return dict(n=n,mean=m,t95=[float(m-h),float(m+h)] if h is not None else None,boot95=np.quantile(boot,[.025,.975]).tolist(),
                zero=int(np.sum(a==0)),positive=int(np.sum(a>0)),negative=int(np.sum(a<0)),
                sign_two_sided=float(binomtest(int(np.sum(a>0)),int(np.sum(a!=0)),.5).pvalue) if np.any(a!=0) else 1.,
                leave_one_mean=[float((a.sum()-x)/(n-1)) for x in a] if n>1 else [],values=a.tolist())
def run(src):
    families=read(H/'physics.json')['families'];rows={}
    for name,plan in families.items():
        cases=[read(src/(name+'-'+b+'.json')) for b in BRANCH]
        details={'windows':plan['early'],'qualified':plan['qualified'],'geometry':{},'photo':{},'rays':{},'separability':[]}
        if not plan['qualified']:
            rows[name]=details;continue
        for i,f in enumerate(plan['early']):
            vals=[c['rows'][i] for c in cases]
            before=[(v['lock']<plan['cut']-1e-9 and v['received_s']<=v['lock']+1e-9) for v in vals];assert all(before)
            for s in ('imu','stance','joint'):assert len({v['channels'][s]['sha'] for v in vals})==1
            assert len({v['forecast_sha']['H'] for v in vals})==1
            details['separability'].append(dict(f=f,heads={k:len({v['forecast_sha'][k] for v in vals}) for k in ('H','HP','J')},
                 all_sensor_histories_equal=True,joint_issued_histories=len({v['channels']['target']['sha'] for v in vals})))
        for ms in ('8','20'):
            details['geometry'][ms]={};details['photo'][ms]={}
            for period,ids in [('all',range(len(plan['early']))),('first',[0]),('last',[len(plan['early'])-1])]:
                vv=[c['rows'][i]['exposures'][ms] for c in cases for i in ids];geom={};photos={}
                for flavour in ['canonical','visible']:
                    geom[flavour]={}
                    for m in ('w2_mse','shape_mse','centroid_mse'):
                        scores={}
                        for head in ('H','HP','J','truth'):
                            weights=[(v['geometry'][head][flavour][m],v['valid_rays'] if flavour=='visible' else 63) for v in vv if v['geometry'][head][flavour] is not None]
                            scores[head]=float(np.sqrt(np.average([x for x,_ in weights],weights=[w for _,w in weights]))) if weights else None
                        geom[flavour][m]=scores
                for head in ('raw','photon','H','HP','J','truth'):
                    photos[head]={p:float(np.mean([v['photo'][head][p] for v in vv])) for p in ('full','crop8')}
                details['geometry'][ms][period]=geom;details['photo'][ms][period]=photos
                if period=='all':details['rays'][ms]=dict(observed=sum(v['valid_rays'] for v in vv),possible=len(vv)*63,empty=sum(v['valid_rays']==0 for v in vv))
        rows[name]=details
    qualified=[r for r in rows.values() if r['qualified']];summary={};phot={}
    for ms in ('20','8'):
        summary[ms]={};phot[ms]={}
        for epoch in ('all','first','last'):
            at=[r['geometry'][ms][epoch] for r in qualified]
            summary[ms][epoch]={}
            for f in ('canonical','visible'):
                summary[ms][epoch][f]={}
                for metric in ('w2_mse','shape_mse','centroid_mse'):
                    x=[r[f][metric] for r in at if r[f][metric]['H'] is not None]
                    val={k:desc([v[k] for v in x]) for k in ('H','HP','J','truth')}
                    for a,b in [('H','HP'),('J','HP'),('H','J')]:
                        val[a+'-'+b]=desc([v[a]-v[b] for v in x])
                    summary[ms][epoch][f][metric]=val
            p={}
            for arm in ['raw','photon','H','HP','J','truth']:
                p[arm]={k:desc([v['photo'][ms][epoch][arm][k] for v in qualified]) for k in ('full','crop8')}
            for a,b in [('HP','H'),('HP','J'),('HP','photon')]:
                p[a+'-'+b]={k:desc([v['photo'][ms][epoch][a][k]-v['photo'][ms][epoch][b][k] for v in qualified]) for k in ('full','crop8')}
            phot[ms][epoch]=p
    primary=summary['20']['all']['canonical']['w2_mse']['H-HP']
    centered=summary['20']['all']['canonical']['shape_mse']['H-HP']
    slope=dict(n=len(qualified),assigned=len(families),original_PRE=bool(len(qualified)==9 and primary['t95'][0]>0),
               lower_over_020=bool(primary['t95'][0]>.020),centered_shape=bool(len(qualified)==9 and centered['t95'][0]>0))
    return dict(families=rows,geometry=summary,photo=phot,decisions=slope)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scores',type=Path);p.add_argument('out',type=Path);a=p.parse_args();write(a.out,run(a.scores))
