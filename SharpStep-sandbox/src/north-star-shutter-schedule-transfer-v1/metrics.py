from pathlib import Path
import sys,argparse,os
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np
from scipy.stats import t
from render_geometry import H,P,D,read,write,load
from score_board import reference_tracks,points,reproject,calibrated,track_metric
BASES=['raw2','raw8','photon2','photon8','S','H8_far','H8_near']
POLICIES=['primary94','secondary68']
MET=('epe','retention','full','crop8')
AT={'epe':.020,'retention':-.03,'full':-.10,'crop8':-.10}
def one(job):
    spec,world,source,geom,out,cpu=job;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    sup=read(geom/world/(world+'-support.json'))[spec['family']];name=spec['clip_id'];path=source/world/(name+'.npz')
    base=load(spec,geom/world);sharp=np.load(geom/world/'images'/name/'sharp.npy')
    xy,det,_=reference_tracks(base['gray']['sharp'][0],base['depth'],base['pos'],base['rot'],max_depth=1.)
    mask=calibrated(base['gray'],xy);assert int(mask.sum())==sup['own'][spec['branch']]['eligible']
    _,worldpoints,id0=points(base);all_uv,vis=reproject(base,worldpoints,id0);sel=np.zeros(len(worldpoints),bool)
    for pt in sup['points']:
        j=pt['id'];assert vis[j] and id0[j]==pt['surface_id'];np.testing.assert_allclose(worldpoints[j],pt['xyz'],atol=1e-12,rtol=0);sel[j]=True
    tru=all_uv[:,vis];wanted=sel[vis];assert wanted.sum()==sup['common']
    z=np.load(path);m={}
    for label in BASES+POLICIES:
        rgb=z[label];gray=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in rgb];sq=(rgb.astype('f8')-sharp)**2
        photo={k:float(np.mean(10*np.log10(255**2/arr.mean(axis=(1,2,3))))) for k,arr in [('full',sq),('crop8',sq[:,8:-8,8:-8])]}
        m[label]=dict(photo=photo,own=track_metric(gray,xy,mask),common=track_metric(gray,tru,wanted))
    dest=out/world;dest.mkdir(parents=True,exist_ok=True)
    write(dest/(name+'.json'),dict(family=spec['family'],name=name,branch=spec['branch'],determined=det,m=m))
    return name
def desc(values):
    arr=np.array([q for q in values.values() if q is not None],'f8');n=len(arr)
    if not n:return dict(mean=None,n=0,ci=None,sim_lower=None)
    mean=float(arr.mean());se=arr.std(ddof=1)/np.sqrt(n) if n>1 else None
    half=t.ppf(.975,n-1)*se if n>1 else None
    return dict(mean=mean,n=n,ci=[float(mean-half),float(mean+half)] if n>1 else None,sim_lower=float(mean-t.ppf(1-.05/224,n-1)*se) if n>1 else None,
                families=values,positive=int((arr>0).sum()))
def aggregate(rows,scope):
    families=sorted({r['family'] for r in rows});modes=BASES+POLICIES
    def summary(arm):
        out={}
        for k in MET:
            vs={}
            for fam in families:
                a=[r['m'][arm][scope if k in ('epe','retention') else 'photo'][k] for r in rows if r['family']==fam]
                a=[v for v in a if v is not None];vs[fam]=float(np.mean(a)) if a else None
            out[k]=desc(vs)
        return out
    stats={k:summary(k) for k in modes}
    def best(k):
        v=stats[k];return (v['epe']['mean'] if v['epe']['mean'] is not None else np.inf,-(v['retention']['mean'] or 0),-v['full']['mean'],-v['crop8']['mean'],k)
    ref=min(BASES,key=best)
    contests={}
    for policy in POLICIES:
        p=stats[policy];scores={}
        for k in BASES:
            z=stats[k];delta={}
            for m in MET:
                direction=-1 if m=='epe' else 1
                a=p[m].get('families',{});b=z[m].get('families',{})
                x={f:direction*(a[f]-b[f]) if a.get(f) is not None and b.get(f) is not None else None for f in families}
                delta[m]=desc(x)
            scores[k]=dict(deltas=delta,
                           passes_point=all(delta[m]['mean'] is not None and delta[m]['mean']>=AT[m]-1.e-12 for m in MET),
                           passes_95=all(delta[m]['n']==9 and delta[m]['ci'] and delta[m]['ci'][0]>=AT[m]-1.e-12 for m in MET),
                           passes_simultaneous=all(delta[m]['n']==9 and delta[m]['sim_lower'] is not None and delta[m]['sim_lower']>=AT[m]-1.e-12 for m in MET))
        group=sorted({ref,'photon8','raw8','S'})
        qualifies={k:all(scores[a][k] for a in group) for k in ('passes_point','passes_95','passes_simultaneous')}
        contests[policy]=dict(comparators=scores,full_guard_set=group,full_guard=qualifies)
    supported=[r['name'] for r in rows if r['m']['S'][scope]['eligible']]
    return dict(supported_routes=supported,n_route=len(supported),n_family=stats['S']['epe']['n'],route_points=sum(r['m']['S'][scope]['eligible'] for r in rows),
                reference=ref,stats=stats,tests=contests,all_routes=len(rows),missing=sorted(set(r['name'] for r in rows)-set(supported)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('geom',type=Path);p.add_argument('out',type=Path);p.add_argument('result',type=Path);p.add_argument('--cpus',default='13,15,17');a=p.parse_args()
    cs=list(map(int,a.cpus.split(',')));jobs=[(s,w,a.data.resolve(),a.geom.resolve(),a.out.resolve(),cs[i%len(cs)]) for w in ['natural','board'] for i,s in enumerate(D['clips'])]
    with ProcessPoolExecutor(len(cs)) as ex:list(ex.map(one,jobs))
    result={}
    for w in ['natural','board']:
        rows=[read(x) for x in sorted((a.out/w).glob('*.json'))];assert len(rows)==27
        result[w]={k:aggregate(rows,k) for k in ('own','common')}
    traces=[read(x) for x in sorted((a.data/'traces').glob('*.json'))];assert len(traces)==27
    result['physical']=dict(paths=27,centers=sum(map(len,traces)),per_route_sensor_exposure=[sum(f['S'] for f in x) for x in traces],
       actual_pattern_vs_public_differences=sum([f['primary_ms'],f['secondary_ms']]!=f['public_ms'] for x in traces for f in x),
       physical_integrals_per_scene=sum(len(f['shutters']) for x in traces for f in x))
    write(a.result,result)
