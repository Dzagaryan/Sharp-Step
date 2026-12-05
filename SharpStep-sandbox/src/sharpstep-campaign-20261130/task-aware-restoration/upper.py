"""Exact route-weighted joint image/task oracle on old, open data only."""
import numpy as np
from scipy.optimize import milp,linprog,LinearConstraint,Bounds
from analyze import HERE,load,CANDIDATES,SIMPLE,write,stats

def solve(rows,names,scope):
    n=len(rows);m=len(names);total=n*m
    weight=np.ones(n)/n
    elig=[r['methods']['photon'][scope] is not None for r in rows]
    ids=sorted({r['id'] for i,r in enumerate(rows) if elig[i]})
    tw=np.zeros(n)
    for key in ids:
        which=[i for i,r in enumerate(rows) if r['id']==key and elig[i]]
        tw[which]=1/len(ids)/len(which)
    x=[]
    for i,r in enumerate(rows):
        b=r['methods']['photon']
        sub=[]
        for k in names:
            v=r['methods'][k]
            e=b[scope]['epe']-v[scope]['epe'] if elig[i] else 0
            h=v[scope]['held']-b[scope]['held'] if elig[i] else 0
            sub.append([e*tw[i],h*tw[i],(v['psnr']-b['psnr'])*weight[i],(v['crop8']-b['crop8'])*weight[i]])
        x.extend(sub)
    effects=np.array(x).T
    eq=np.kron(np.eye(n),np.ones((1,m)));eps=np.array([3.,.10,.10])
    integral=milp(-effects[0],integrality=np.ones(total),bounds=Bounds(np.zeros(total),np.ones(total)),
        constraints=[LinearConstraint(eq,1,1),LinearConstraint(-effects[1:],-np.inf,eps)],
        options={'mip_rel_gap':1e-8,'time_limit':60})
    relaxed=linprog(-effects[0],A_eq=eq,b_eq=np.ones(n),A_ub=-effects[1:],b_ub=eps,bounds=(0,1),method='highs')
    assert integral.x is not None and relaxed.success
    choose=np.argmax(integral.x.reshape(n,m),axis=1)
    selected=np.zeros((n,m));selected[np.arange(n),choose]=1
    score=effects@selected.ravel()
    assert np.all(score[1:]>=-eps-1e-7) and -relaxed.fun>=score[0]-1e-7
    return dict(eligible_routes=len(ids),eligible_windows=sum(elig),epe=float(score[0]),held=float(score[1]),psnr=float(score[2]),
                crop8=float(score[3]),lp_upper_epe=float(-relaxed.fun),mip_gap=float(integral.mip_gap),status=str(integral.message),
                choices={f"{r['id']}-{r['start']}":names[int(j)] for r,j in zip(rows,choose)})
def main():
    out={}
    for split in ('train','val'):
        rows=load(split,True);base=['photon',*CANDIDATES,'local']
        full=base+['noisy','candidate','deepgyro',*['simple_'+k for k in SIMPLE]]
        out[split]={s:{name:solve(rows,options,s) for name,options in [('trained_family',base),('all_real_colors',full)]} for s in ('all','near1','near1_sharp')}
    write(HERE/'global-oracles.json',out)
    for s,d in out.items():
        print(s,[(k,tuple(round(v['all_real_colors'][f],5) for f in ('epe','lp_upper_epe','psnr'))) for k,v in d.items()],flush=True)
if __name__=='__main__':main()
