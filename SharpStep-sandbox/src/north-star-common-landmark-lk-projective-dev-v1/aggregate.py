from pathlib import Path
from itertools import permutations
import argparse,json
import numpy as np
from scipy.stats import t
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=1,allow_nan=False)+'\n')
def stat(v):
    arr=np.array(list(v.values()));n=len(arr)
    if not n:return {'n':0,'mean':None,'interval':None,'families':{}}
    mu=float(arr.mean());rad=float(arr.std(ddof=1)*t.ppf(.975,n-1)/np.sqrt(n)) if n>1 else None
    return dict(n=n,mean=mu,interval=[mu-rad,mu+rad] if rad is not None else None,families=v)
def calc(src):
    cases=[read(p) for p in sorted(src.glob('*.json'))];assert len(cases)==9
    families={c['family']:[q for q in cases if q['family']==c['family']] for c in cases}
    ids={f:[a['id'] for a in routes[0]['anchors']] for f,routes in families.items()};assert [len(ids[f]) for f in sorted(ids)]==[19,16,43]
    assert all([a['id'] for a in c['anchors']]==ids[c['family']] for c in cases)
    out={}
    for part,select in [('all',lambda a:True),('interior15',lambda a:a['minimum_panel_fraction_15']==1.),('boundary15',lambda a:a['minimum_panel_fraction_15']<1.)]:
        out[part]={};cases_count={c['clip']:sum(select(a) for a in c['anchors']) for c in cases}
        for stepid,tag in [(0,'first'),(-1,'full')]:
            methods={};pairs={}
            for m in cases[0]['anchors'][0]['modes']:
                data={}
                for k,nm in [('errors','epe'),('alive','retention')]:
                    fam={}
                    for f,rows in families.items():
                        route_values=[]
                        for q in rows:
                            point=[a['modes'][m][k][stepid] for a in q['anchors'] if select(a)]
                            if point:route_values.append(np.mean(point))
                        if route_values:fam[f]=float(np.mean(route_values))
                    data[nm]=stat(fam)
                methods[m]=data
            for left,right in permutations(methods,2):
                key=left+' vs '+right;p={}
                for k in ('epe','retention'):
                    a=methods[left][k]['families'];b=methods[right][k]['families'];sgn=-1 if k=='epe' else 1
                    p[k]=stat({f:sgn*(a[f]-b[f]) for f in a})
                pairs[key]=p
            out[part][tag]=dict(coverage=cases_count,methods=methods,contrasts=pairs)
    checks=dict(one_level_image_discrepancies=sum(q['rendered_1level_disagreements'] for q in cases),
                observed_surface_pixels=sum(q['surface_pixel_checks'] for q in cases),largest_color_discrepancy=max(q['maximum_gray_delta'] for q in cases),
                max_center_native_px=max(q['max_plane_center_inconsistency_px384'] for q in cases),max_native_single_pt_lk=max(q['single_vs_batched_native_max_epe_difference'] for q in cases),sign_check=cases[0]['control'])
    return dict(groups=out,checks=checks,unique_points={f:len(v) for f,v in ids.items()},paired_point_routes=sum(len(c['anchors']) for c in cases))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('src',type=Path);a.add_argument('out',type=Path);p=a.parse_args();save(p.out,calc(p.src))
