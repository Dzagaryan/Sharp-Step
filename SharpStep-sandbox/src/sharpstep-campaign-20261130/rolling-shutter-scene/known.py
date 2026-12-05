from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scipy.stats import t
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
H,W=216,384;F=276.;C=np.array([(W-1)*.5,(H-1)*.5]);DEP=(.7,1.5,5.,20.)
GRID=np.stack(np.meshgrid(np.linspace(12,W-13,15),np.linspace(10,H-11,11)),axis=-1).reshape(-1,2)
def rays(x):return np.column_stack((np.ones(len(x)),(C-x)/F))
def xy(q):return C-F*q[:,1:]/q[:,:1]
def ci(x):
    x=np.asarray(x);mu=float(x.mean());d=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return dict(mean=mu,lo=mu-d,hi=mu+d,n=len(x))
def evaluate(pos,ori,center,z):
    cam=ori([center]);p=pos([center]);world=p+cam.apply(rays(GRID)*z)
    omega=(ori([center-.001]).inv()*ori([center+.001])).as_rotvec()[0]/.002
    point=GRID.copy()
    for i in range(14):
        dt=np.clip((point[:,1]-C[1])*.032/(H-1),-.016,.016)
        rs=ori(center+dt);origin=pos(center+dt);local=rs.inv().apply(world-origin);nxt=xy(local)
        diff=np.linalg.norm(point-nxt,axis=1);point=nxt
    valid=(point[:,0]>=0)&(point[:,0]<W)&(point[:,1]>=0)&(point[:,1]<H)&(local[:,0]>.1)&(diff<.01)
    dt=(point[:,1]-C[1])*.032/(H-1)
    angle=Rotation.from_rotvec(omega[None,:]*dt[:,None])
    direction=rays(point)
    known=(cam.inv()*rs).apply(direction)
    full=cam.inv().apply((origin-p)+rs.apply(direction*local[:,:1]))
    methods=dict(gs=point,constant=xy(angle.apply(direction)),integrated=xy(known),se3_depth=xy(full))
    return {m:float(np.linalg.norm(v[valid]-GRID[valid],axis=1).mean()*.5) for m,v in methods.items()},int(valid.sum())
def analytic():
    zero=lambda tt:np.zeros((len(tt),3))
    static=lambda tt:Rotation.from_rotvec(np.zeros((len(tt),3)))
    const=lambda tt:Rotation.from_rotvec(np.asarray(tt)[:,None]*np.array([.1,-.8,1.]))
    a,_=evaluate(zero,static,.6,1.5);b,_=evaluate(zero,const,.6,1.5)
    assert max(a.values())<1e-8 and max(b[k] for k in ('constant','integrated','se3_depth'))<1e-7 and b['gs']>.1
    return dict(static=a,constant_rotation=b)
def run():
    checks=analytic();row=[]
    for k in range(41,51):
        p=ROOT/'runs/go2-gs-corpus-v1/motion'/f'{k}.npz'
        with np.load(p) as q:
            ts=q['time_s'];rot=Slerp(ts,Rotation.from_quat(q['camera_orientation_wxyz'][:,[1,2,3,0]]));xyz=q['camera_position_m']
            centers=q['reference_s'][np.arange(7,150,15)]
        def pos(tq):return np.column_stack([np.interp(tq,ts,a) for a in xyz.T])
        for c in centers:
            for z in DEP:
                measure,n=evaluate(pos,rot,c,z);row.append(dict(id=k,center=c,depth=z,n=n,metrics=measure))
    def agg(arr):
        g={m:np.array([np.mean([v['metrics'][m] for v in arr if v['id']==k]) for k in range(41,51)]) for m in row[0]['metrics']}
        return dict(absolute={m:ci(x) for m,x in g.items()},integrated_vs_gs=ci(g['gs']-g['integrated']),integrated_vs_constant=ci(g['constant']-g['integrated']))
    out=dict(checks=checks,counts=sum(r['n'] for r in row),all=agg(row),depth={z:agg([r for r in row if r['depth']==z]) for z in DEP},rows=row)
    (HERE/'known.json').write_text(json.dumps(out,indent=1)+'\n')
    print(out['all'],out['counts'])
if __name__=='__main__':run()
