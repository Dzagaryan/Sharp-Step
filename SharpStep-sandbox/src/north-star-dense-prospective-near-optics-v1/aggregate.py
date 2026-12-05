"""Summarise entire routes, preserving missing data and giving each independent start one vote."""
from pathlib import Path
import argparse,json,math,statistics
from scipy.stats import binomtest,t
H=Path(__file__).resolve().parent
ARMS=['old_lk','old_affine','new_lk','new_affine']
KEYS=['epe','retention','full','crop8']
THRESH={'epe':.020,'retention':-.03,'full':-.10,'crop8':-.10}
METHODS={k:(k,k.rsplit('_',1)[1]) for k in ARMS}
for path in ARMS:
    other='affine' if path.endswith('_lk') else 'lk'
    METHODS[path+'__'+other]=(path,other)
PAIRS=[('old_lk','new_lk'),('old_affine','new_affine'),('old_lk','new_affine'),('new_lk','new_affine'),('old_lk','old_affine'),
       ('old_lk','old_lk__affine'),('old_lk__affine','new_affine'),
       ('old_lk__affine','old_affine'),('old_lk','old_affine__lk'),
       ('new_lk','new_lk__affine'),('new_affine__lk','new_affine'),('old_affine__lk','old_affine'),
       ('old_affine__lk','new_affine__lk'),('old_lk__affine','new_lk__affine')]
def stats(seq):
    n=len(seq)
    if not n:return dict(n=0,mean=None,ci=None)
    m=statistics.mean(seq);h=t.ppf(.975,n-1)*statistics.stdev(seq)/math.sqrt(n) if n>1 else None
    return dict(n=n,mean=m,ci=None if h is None else [m-h,m+h])
def read(p):return json.loads(p.read_text())
def write(p,o):p.write_text(json.dumps(o,sort_keys=True,indent=1,allow_nan=False)+'\n')
def route(row,scale,scope):
    rr={}
    for label,(name,track) in METHODS.items():
        arm='ready-'+name;ev=[];rv=[]
        for w in row['windows']:
            o=w['paths'][arm];refs=o['eligible'];measurement=o['streams']['post'][track]['scales'][scale];keep=w['common'] if scope=='common' else [True]*len(refs)
            pe=[];pr=[]
            for e,r,ok,take in zip(measurement['endpoint'],measurement['kept'],refs,keep,strict=True):
                if take:
                    good=bool(ok and o['all_receipts']);pe.append(e if good else 2);pr.append(bool(good and r))
            if pe:ev.append(statistics.mean(pe));rv.append(statistics.mean(pr))
        ps=row['photo'][arm]['post'];assert len(ps['full'])==len(ps['crop8'])==60
        rr[label]=dict(epe=statistics.mean(ev) if ev else None,retention=statistics.mean(rv) if rv else None,full=statistics.mean(ps['full']),crop8=statistics.mean(ps['crop8']))
    return rr
def main(folder,out):
    rows={p.stem:read(p) for p in sorted(folder.glob('*.json'))};assert len(rows)==6 and all(len(r['windows'])==5 for r in rows.values())
    coverage={}
    for k,r in rows.items():
        coverage[k]=dict(initial=sum(len(w['common']) for w in r['windows']),common=sum(sum(w['common']) for w in r['windows']),
                         common_windows=sum(any(w['common']) for w in r['windows']),empty_initial=[w['first'] for w in r['windows'] if not w['common']],
                         empty_common=[w['first'] for w in r['windows'] if not any(w['common'])],
                         primary_received={a:sum(i<60 for i in v) for a,v in r['receipts'].items()},
                         own_qualified={a:sum(sum(w['paths'][a]['eligible']) for w in r['windows']) for a in r['receipts']})
    groups={}
    for scale in ('width192','calibrated'):
        groups[scale]={}
        for scope in ('common','all_assigned'):
            values={k:route(r,scale,scope) for k,r in rows.items()}
            abs_={m:{key:stats([v[m][key] for v in values.values() if v[m][key] is not None]) for key in KEYS} for m in METHODS}
            contrasts={}
            for old,new in PAIRS:
                delta={}
                for key in KEYS:
                    by={k:(v[old][key]-v[new][key] if key=='epe' else v[new][key]-v[old][key])
                        for k,v in values.items() if v[old][key] is not None and v[new][key] is not None}
                    s=stats(list(by.values()));nz=[x for x in by.values() if x!=0]
                    delta[key]={**s,'by_route':by,'positive':sum(x>0 for x in by.values()),
                                'sign_p':binomtest(sum(x>0 for x in nz),len(nz)).pvalue if nz else None}
                contrasts[new+' vs '+old]=dict(metrics=delta,passes=all(delta[key]['ci'] is not None and delta[key]['ci'][0]>=lim for key,lim in THRESH.items()))
            groups[scale][scope]=dict(absolute=abs_,comparisons=contrasts,route_values=values)
    write(out,dict(routes=6,primary_windows=30,scope=coverage,groups=groups))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dir',type=Path);p.add_argument('out',type=Path);args=p.parse_args();main(args.dir,args.out)
