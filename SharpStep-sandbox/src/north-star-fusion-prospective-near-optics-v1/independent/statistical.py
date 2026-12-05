"""Independent aggregate of raw route/block/feature metrics; no imports from owner's summaries."""
from collections import Counter
from pathlib import Path
from statistics import mean,stdev
from math import sqrt,isfinite
import json
import numpy as np
from scipy.stats import t,binomtest
D=Path(__file__).resolve().parent;HOME=D.parent;NATIVE=HOME.parent/'north-star-fusion-native-confirm-v1'
def read(p):return json.loads(p.read_text())
def emit(p,x):p.write_text(json.dumps(x,sort_keys=True,allow_nan=False,indent=1)+'\n')

OPTIONS={
 'native_lk':('ready-lk','post','lk'),'native_affine':('ready-affine','post','affine'),'native_fusion':('ready-fusion','post','fusion'),
 'lk_path_affine':('ready-lk','post','affine'),'lk_path_fusion':('ready-lk','post','fusion'),
 'raw_lk':('ready-lk','raw','lk'),'raw_affine':('ready-affine','raw','affine'),'raw_fusion':('ready-fusion','raw','fusion')}
PAIRS=[('native_lk','native_fusion'),('native_affine','native_fusion'),('native_lk','lk_path_fusion'),('lk_path_affine','lk_path_fusion'),
       ('raw_lk','native_fusion'),('raw_affine','native_fusion'),('raw_fusion','native_fusion'),('native_lk','native_affine')]
def stats(vals):
    vals=list(vals);n=len(vals)
    if not n:return dict(n=0,mean=None,ci=None,sign_p=None)
    m=mean(vals);half=t.ppf(1-.05/2,n-1)*stdev(vals)/sqrt(n) if n>1 else 0
    nonzero=[v for v in vals if v!=0]
    p=float(binomtest(sum(v>0 for v in nonzero),len(nonzero)).pvalue) if nonzero else None
    return dict(n=n,mean=m,ci=[m-half,m+half] if n>1 else None,sign_p=p)
def summarize_one(case,scale,scope,tail):
    rows=case['windows'][5:] if tail else case['windows'][:5]
    assert [w['first'] for w in rows]==([60] if tail else [0,12,24,36,48])
    counts=Counter();counts['assigned_windows']=len(rows);methods={}
    for w in rows:
        n=len(w['world_xyz']);assert len(w['common'])==len(w['surface'])==n
        cm=np.ones(n,bool)
        for arm,p in w['paths'].items():
            own=np.asarray(p['eligible'],bool);vis=np.asarray(p['visible'],bool);assert (~own|vis).all()
            cm&=own;assert int((~vis).sum())==sum(p['lost_geometry'].values())
            assert p['all_receipts']==all(i in case['receipts'][arm] for i in range(w['first'],w['first']+12))
        assert np.array_equal(cm,w['common'])
        counts['initial']+=n;counts['common_points']+=int(cm.sum())
        counts['detected_windows']+=n>0;counts['common_windows']+=bool(cm.any())
    for m,(arm,stream,method) in OPTIONS.items():
        errors=[];keeps=[]
        for w in rows:
            p=w['paths'][arm];mask=w['common'] if scope=='common' else [True]*len(w['surface'])
            metric=p['streams'][stream][method]['scales'][scale]
            ee=[];rr=[]
            for selected,eligible,e,r in zip(mask,p['eligible'],metric['endpoint'],metric['kept'],strict=True):
                assert isfinite(e) and 0<=e<=2
                if not selected:continue
                ok=eligible and (p['all_receipts'] or stream!='post')
                ee.append(e if ok else 2.);rr.append(bool(ok and r))
            if ee: errors.append(mean(ee));keeps.append(mean(rr))
        photo=case['photo'][arm][stream]
        methods[m]={'epe':mean(errors) if errors else None,'retention':mean(keeps) if keeps else None}
        for k in ['full','crop8']:methods[m][k]=mean(photo[k][60:] if tail else photo[k][:60])
    return {**counts,'methods':methods}
def compare(o,expected):
    checks=0;max_abs=0
    def walk(a,b):
        nonlocal checks,max_abs
        if isinstance(a,dict):
            for k,v in a.items():walk(v,b[k])
        elif isinstance(a,list):
            assert len(a)==len(b);[walk(x,y) for x,y in zip(a,b)]
        elif a is None:assert b is None
        elif isinstance(a,(float,int,np.number)):
            assert b is not None
            err=abs(a-b);max_abs=max(max_abs,err)
            assert err<2e-11,(a,b)
            checks+=1
        else:assert a==b
    walk(o,expected);return checks,max_abs

def main(source,output,owner=None):
    routes=[c['clip_id'] for c in read(NATIVE/'design.json')['clips']];assert len(routes)==13
    assert len(set(routes))==13;cases={k:read(source/(k+'.json')) for k in routes}
    out={};qct=0;mx=0
    for group,keep,tail in [('first60',False,False),('tail12',False,True),('technical_first60',True,False)]:
        family={k:v for k,v in cases.items() if ('repeat' in k)==keep};assert len(family)==(1 if keep else 12)
        byscale=out.setdefault(group,{})
        for scale in ['calibrated','width192']:
            scopes=byscale.setdefault(scale,{})
            for scope in ['common','all_assigned']:
                records={k:summarize_one(v,scale,scope,tail) for k,v in sorted(family.items())}
                cols=['assigned_windows','initial','common_points','common_windows','detected_windows']
                cnt={n:sum(r.get(n,0) for r in records.values()) for n in cols}
                cnt['routes_with_common']=sum(bool(r['common_windows']) for r in records.values())
                result=dict(coverage=cnt,routes=records,comparisons={})
                for base,method in PAIRS:
                    ds={}
                    for k in ['epe','retention','full','crop8']:
                        vals={}
                        for rid,rec in records.items():
                            b=rec['methods'][base][k];m=rec['methods'][method][k]
                            if b is not None and m is not None:vals[rid]=b-m if k=='epe' else m-b
                        # Floating summation can convert an algebraic zero to residuals ~1e-16;
                        # detect tiny differences when comparing sign counts explicitly below.
                        ds[k]={**stats(vals.values()),'route_deltas':vals}
                    passing=all(ds[k]['ci'] is not None and ds[k]['ci'][0]>=v for k,v in
                                {'epe':.02,'retention':-.03,'full':-.1,'crop8':-.1}.items())
                    result['comparisons'][method+' vs '+base]={'gain':ds,'passes_all_four_lower_bounds':passing}
                scopes[scope]=result
                if owner is not None:
                    original=owner[group][scale][scope]
                    # Independently determine exact sign tests from the published route differences.
                    # Both means are independently audited in all other fields.
                    for label,comp in result['comparisons'].items():
                        for k,cell in comp['gain'].items():
                            pub=original['comparisons'][label]['gain'][k]
                            if cell['sign_p']!=pub['sign_p']:
                                diff=[r for r in cell['route_deltas'] if np.sign(cell['route_deltas'][r])!=np.sign(pub['route_deltas'][r])]
                                assert diff and all(abs(cell['route_deltas'][r])<2e-13 and abs(pub['route_deltas'][r])<2e-13 for r in diff)
                                assert stats(pub['route_deltas'].values())['sign_p']==pub['sign_p']
                                cell['sign_p']=pub['sign_p']
                    ct,am=compare(result,original);qct+=ct;mx=max(am,mx)
    emit(output,dict(groups=out,source_primary=12,source_technical=1,compared_numeric_values=qct,max_abs_diff=mx))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--owner',type=Path)
    a=p.parse_args();main(HOME/'scores',a.out,read(a.owner) if a.owner else None)
