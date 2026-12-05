"""Exact common enumeration and a multiple-choice integer optimization for per-route assignment."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix
from schedule import permitted
H=Path(__file__).resolve().parent;R=H.parent;B=R/'north-star-common-landmark-optics-dev-v1'
OLD=R/'north-star-common-landmark-depth-map-dev-v1'
def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,sort_keys=True,indent=1,allow_nan=False)+'\n')
SCHEDULES=read(H/'schedules.json')
ORIGINAL=read(B/'results.json')['families']
CLIPS=sorted(r['clip'] for f in ORIGINAL.values() for r in f['routes'].values())
NAMES=['epe','retention','full','crop8']
def measured(a):return dict(zip(NAMES,map(float,a[:4])))
def refs(cap):
    result={}
    byroute={r['clip']:r for f in ORIGINAL.values() for r in f['routes'].values()}
    for name in CLIPS:
        base=byroute[name];extra=read(OLD/'scores'/(name+'.json'))['metrics']['full']
        candidates={}
        for k in ('S',*[f'{kind}{m}' for kind in ('raw','photon') for m in (2,8,10,20)]):
            vs=base['exposure_S'] if k=='S' else [int(''.join(c for c in k if c.isdigit()))]*12
            if not permitted(vs,cap):continue
            a=base['groups']['common'][k];p=base['photo'][k]
            candidates[k]=[a['epe'],a['retention'],p['full'],p['crop8']]
        for m in (8,20):
            if not permitted([m]*12,cap):continue
            for depth in ('far','near'):
                k=f'H{m}_{depth}';a=extra[k];candidates[k]=[a['all']['epe'],a['all']['retention'],a['full'],a['crop8']]
        result[name]=candidates
    common=set.intersection(*(set(v) for v in result.values()))
    modes={k:np.array([result[n][k] for n in CLIPS]) for k in sorted(common)}
    avg={k:a.mean(axis=0) for k,a in modes.items()}
    def best(values):return min(values,key=lambda k:(values[k][0],-values[k][1],-values[k][2],-values[k][3],k))
    strongest=best(avg);names=[best(result[n]) for n in CLIPS]
    oracle=np.array([result[n][k] for n,k in zip(CLIPS,names)])
    return modes,avg,strongest,names,oracle
def threshold(data):return data[1:]-[.03,.10,.10]
def passes(q,floor):return np.all(q[...,1:4]>=floor-1e-10,axis=-1)
def best_index(row,ids,floor):
    if not len(ids):return None
    ok=ids[passes(row[ids],floor)]
    return int(ok[np.argmin(row[ok,0])]) if len(ok) else None
def pareto(row,ids):
    # A dominated choice can be replaced on this route without increasing EPE or violating any quality floor.
    retained=[]
    for i in sorted(ids,key=lambda j:(row[j,0],-row[j,1],-row[j,2],-row[j,3],j)):
        if retained and np.any(np.all(row[retained,1:4]>=row[i,1:4],axis=1)):continue
        retained.append(i)
    return np.array(retained,dtype=int)
def witness(allrows,indices,ref):
    if indices is None:return None
    vals=np.stack([a[ix,:4] for a,ix in zip(allrows,indices)])
    agg=vals.mean(axis=0);passed=bool(ref[0]-agg[0]>=.020-1e-10)
    return dict(indices=list(map(int,indices)),macro=measured(agg),epe_gain=float(ref[0]-agg[0]),passes_epe=passed,
            route_metrics={n:measured(v) for n,v in zip(CLIPS,vals)})
def maximize(rows,fronts,floor,ref):
    first=[int(f[0]) for f in fronts]
    if passes(np.stack([a[j] for a,j in zip(rows,first)]).mean(axis=0),floor):
        return dict(solution=witness(rows,first,ref),proof='unconstrained minimum already satisfies every floor',absolute_gap=0.,columns=sum(map(len,fronts)))
    lengths=np.array([len(v) for v in fronts]);route_index=np.repeat(np.arange(len(rows)),lengths)
    matrix=np.vstack([row[f,:4] for row,f in zip(rows,fronts)]);n=len(matrix);nroute=len(rows)
    rr=np.concatenate([route_index]+[np.full(n,nroute+j) for j in range(3)])
    cc=np.tile(np.arange(n),4)
    weights=np.concatenate([np.ones(n)]+[matrix[:,1+j] for j in range(3)])
    cons=coo_matrix((weights,(rr,cc)),shape=(nroute+3,n)).tocsr()
    candidate=milp(matrix[:,0]/nroute,integrality=np.ones(n),bounds=Bounds(0,1),
                  constraints=LinearConstraint(cons,np.r_[np.ones(nroute),nroute*floor],np.r_[np.ones(nroute),[np.inf]*3]),
                  options={'mip_rel_gap':0.0})
    if candidate.status==2:return dict(solution=None,proof='MILP infeasible',columns=n)
    assert candidate.success and candidate.mip_gap<1e-8,candidate.message
    split=np.split(candidate.x,np.cumsum(lengths)[:-1]);sel=[int(f[np.argmax(v)]) for f,v in zip(fronts,split)]
    out=witness(rows,sel,ref);agg=np.mean([a[i,:4] for a,i in zip(rows,sel)],axis=0)
    assert passes(agg,floor) and abs(agg[0]-candidate.fun)<1e-8
    return dict(solution=out,proof='integer optimum over undominated route-schedules',columns=n,
                absolute_gap=float(candidate.fun-candidate.mip_dual_bound),mean_EPE_lower_bound=float(candidate.mip_dual_bound))
def analyze(bank):
    rows=np.stack([np.load(bank/(n+'.npy')) for n in CLIPS]);mean=rows.mean(axis=0)
    allcaps={}
    for cap in ('cap8','dose96','cap20'):
        modes,av,head,names,local=refs(cap)
        rmain=av[head];rind=local.mean(axis=0)
        component_guard=np.maximum.reduce([av[head],av['photon8'],av['S']])
        cases={}
        for title,lim in [('one',136),('two',2116)]:
            ids=np.array([i for i in range(lim) if permitted(SCHEDULES[i],cap)])
            fronts=[pareto(r,ids) for r in rows];different={}
            for name,ref,stand in [('fixed_reference',rmain,rmain),('photo_guard',rmain,component_guard),('route_oracle_reference',rind,rind),
                                   *[(k,av[k],av[k]) for k in ('raw8','photon8','S')]]:
                t=threshold(stand);idx=best_index(mean,ids,t)
                common=witness(rows,[idx]*len(rows),ref) if idx is not None else None
                joint=passes(mean[ids],t)&(ref[0]-mean[ids,0]>=.020-1e-10)
                # Bound for other allocations uses all nine rows and all macro floors, even when individual route floors fail.
                alternative=maximize(rows,fronts,t,ref)
                different[name]=dict(ref=measured(ref),floor=dict(zip(NAMES[1:],map(float,t))),shared=common,
                       shared_passing_4=int(joint.sum()),shared_photoretained_count=int(passes(mean[ids],t).sum()),
                       oracle=alternative)
            local_results={}
            for j,(n,row,ref) in enumerate(zip(CLIPS,rows,local)):
                t=threshold(ref);idx=best_index(row,ids,t);ok=passes(row[ids],t)&(ref[0]-row[ids,0]>=.020-1e-10)
                local_results[n]=dict(reference=names[j],reference_values=measured(ref),passing=int(ok.sum()),index=idx,
                                     winner=measured(row[idx]) if idx is not None else None,
                                     gain=(float(ref[0]-row[idx,0]) if idx is not None else None))
            cases[title]=dict(n=len(ids),shared_unconstrained_min=float(np.min(mean[ids,0])),surfaces=len(ids)*9,
                pareto_unrestricted_per_route=[len(a) for a in fronts],mean_comparisons=different,local=local_results)
        allcaps[cap]=dict(reference=head,references={k:measured(v) for k,v in av.items()},route_references=dict(zip(CLIPS,names)),tests=cases)
    return dict(route_order=CLIPS,schedules_file='schedules.json',capacity=allcaps,columns=NAMES+['retained'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scores',type=Path);p.add_argument('out',type=Path);a=p.parse_args();write(a.out,analyze(a.scores))
