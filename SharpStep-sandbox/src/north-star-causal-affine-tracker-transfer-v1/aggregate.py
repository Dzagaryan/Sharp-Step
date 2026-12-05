from pathlib import Path
import argparse,json
import numpy as np
from scipy.stats import t
D=Path(__file__).resolve().parent
def rd(f):return json.loads(f.read_text())
def wr(f,obj):f.write_text(json.dumps(obj,sort_keys=True,indent=1,allow_nan=False)+'\n')
def desc(x):
    a=np.array([v for v in x.values() if v is not None],dtype=float);n=len(a)
    mean=float(a.mean()) if n else None
    w=t.ppf(.975,n-1)*a.std(ddof=1)/np.sqrt(n) if n>1 else None
    return dict(families=x,n=n,mean=mean,ci=None if w is None else [mean-w,mean+w],positive=int((a>0).sum()))
def dif(a,b,k):
    direction=-1 if k in ('epe','penalized_epe') else 1
    a=a['families'];b=b['families'];return desc({f:None if a[f] is None or b[f] is None else direction*(a[f]-b[f]) for f in a})
def summarize(src):
    result={}
    for w in ('natural','board'):
        rows=[rd(f) for f in sorted((src/'scores'/w).glob('*.json'))];assert len(rows)==27
        fs=sorted({q['family'] for q in rows});assert len(fs)==9
        def avg(fn):
            families={}
            for fam in fs:
                v=[fn(r) for r in rows if r['family']==fam];v=[k for k in v if k is not None];families[fam]=float(np.mean(v)) if v else None
            return desc(families)
        result[w]={}
        for grp,ck in [('own','own_qualified'),('common','common')]:
            eligible=[r for r in rows if r['support'][ck]>0];support={k:sum(r['support'][k] for r in rows) for k in rows[0]['support']}
            states={r['name']:r['support'] for r in rows};stats={};gains={}
            for s in rows[0]['methods']:
                stats[s]={};gains[s]={}
                for m in ('original_LK','local_affine'):
                    ss={}
                    for k in ('epe','retention','penalized_epe','penalized_retention'):
                        ss[k]=avg(lambda r:r['methods'][s][grp][m][k])
                    for k in ('full','crop8'):ss[k]=avg(lambda r:r['methods'][s]['photo'][k])
                    for k in ('n','retained','loss_fb','accepted','fallback','lost_steps'):ss[k]=sum(r['methods'][s][grp][m][k] for r in rows)
                    stats[s][m]=ss
                for k in ('epe','retention','penalized_epe','penalized_retention','full','crop8'):gains[s][k]=dif(stats[s]['local_affine'][k],stats[s]['original_LK'][k],k)
            compar={}
            for m in ('original_LK','local_affine'):
                z={}
                bases=('raw8','photon8','S','H8_near','H8_far','photon2','raw2')
                best=min(bases,key=lambda b:(stats[b][m]['epe']['mean'],-stats[b][m]['retention']['mean'],b))
                for s in ('secondary68','primary94','S'):
                    zz={}
                    for b in bases:
                        zz[b]={k:dif(stats[s][m][k],stats[b][m][k],k) for k in ('epe','retention','full','crop8')}
                    group=sorted(set([best,'photon8','raw8','S']))
                    z[s]=dict(delta=zz,best=best,guard=group,joint_point=all(zz[b][k]['mean']>=low for b in group for k,low in [('epe',.02),('retention',-.03),('full',-.10),('crop8',-.10)]))
                compar[m]=z
            p=gains['photon8'];rqual=bool(p['epe']['mean']>=.02 and p['epe']['ci'][0]>0 and p['retention']['mean']>=-.03);full=(len(eligible)==27 and p['epe']['n']==9)
            result[w][grp]=dict(support=support,routes=len(eligible),families=p['epe']['n'],missing=[r['name'] for r in rows if not r['support'][ck]],per_route=states,
                              stats=stats,tracker_gains=gains,camera_comparisons=compar,gate=dict(on_supported=rqual,coverage=full,whole=rqual and full))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('src',type=Path);p.add_argument('out',type=Path);a=p.parse_args();wr(a.out,summarize(a.src))
