"""Recompute paired camera trajectory effects from saved per-frame MSE."""
import csv, json, sys
from pathlib import Path
import numpy as np
root=Path.cwd();sys.path.insert(0,str(root))
from metrics import bootstrap
E=(10,20,30,40);I=(5,40);C=(5,20,50)
def stats(a):
    reps=bootstrap(len(a))@a
    return dict(mean=float(a.mean()),lo=float(np.percentile(reps,2.5)),hi=float(np.percentile(reps,97.5)))
ids=None
for exp in E:
    with np.load(f'rates/ids-{exp}.npz') as t: ix=list(zip(t['route'],t['center']))
    if ids is None:ids=ix
    else:assert ix==ids
families=np.asarray([int(r[:2]) for r,t in ids])
assert len(ids)==len(set(ids))==808 and len(set(families))==12
specs=json.load(open('rates/grid.json'));data={};G={};cells={}
for i,s in enumerate(specs):
    e,t,c=s['exp'],s['imu'],s['cmd']
    if (s['tag']!='grid' or s['phase']!=0 or e not in E or t not in I or c not in C):continue
    assert (s['enc'],s['foot'])==(20,10)
    k=(e,t,c)
    with np.load(f'rates/{i:03}.npz') as z:
        a=z['mse'][list(z['models']).index('plan-film'),:,:,2]; n=z['counts']
    per=np.stack([np.sqrt(a[:,families==f].astype(float).mean(1)) for f in np.unique(families)])
    G[k]=per[:,0]-per[:,1];cells[k]=dict(id=i,exp=e,imu=t,cmd=c,sensors=float(per[:,0].mean()),commands=float(per[:,1].mean()),gain=stats(G[k]),imu0=float(np.mean(n[:,1]==0)),imu_new=float(n[:,1].mean()),motor_new=float(n[:,15].mean()))
    data[k]=a
for e in E:
    for t in I:
        np.testing.assert_array_equal(data[e,t,5][0],data[e,t,20][0]);np.testing.assert_array_equal(data[e,t,20][0],data[e,t,50][0])
assert len(cells)==24
def avg(items):return np.stack(list(items)).mean(0)
V={};contrasts={}
def contrast(name,v):
    V[name]=v;contrasts[name]=stats(v)
contrast('avgIMU',avg(G[e,40,c]-G[e,5,c] for e in E for c in C))
contrast('avgCmd',avg(G[e,t,50]-G[e,t,20] for e in E for t in I))
contrast('avgExp',avg(G[40,t,c]-G[10,t,c] for t in I for c in C))
for e in E:
    for c in C:contrast(f'imu_{e}_{c}',G[e,40,c]-G[e,5,c])
    for t in I:
        contrast(f'cmd20to50_{e}_{t}',G[e,t,50]-G[e,t,20]);contrast(f'cmd5to50_{e}_{t}',G[e,t,50]-G[e,t,5])
for t in I:
    for c in C:contrast(f'exp_{t}_{c}',G[40,t,c]-G[10,t,c])
# Identical family resamples across the entire displayed grid.
def simultaneous(vect):
    mat=np.column_stack(list(vect));m=mat.mean(0);boot=bootstrap(len(mat))@mat
    se=boot.std(0,ddof=1);crit=np.percentile(np.max(np.abs((boot-m)/se),axis=1),95)
    return list(zip(m-crit*se,m+crit*se))
for k,(lo,hi) in zip(V,simultaneous(V.values())):contrasts[k].update(simlo=float(lo),simhi=float(hi))
for k,(lo,hi) in zip(G,simultaneous(G.values())):cells[k]['gain'].update(simlo=float(lo),simhi=float(hi))
for k in sorted(cells):
    r=cells[k];g=r['gain']
    print(k,'%.5f %.5f %+.5f [%+.5f,%+.5f] simultaneous [%+.5f,%+.5f] 0IMU %.1f%% motor %.3f'%(r['sensors'],r['commands'],g['mean'],g['lo'],g['hi'],g['simlo'],g['simhi'],r['imu0']*100,r['motor_new']))
for k,v in contrasts.items():print(k,*[round(x,5) for x in v.values()])
j=dict(cells=list(cells.values()),contrasts=contrasts,frames=len(ids),families=len(set(families)))
(Path(__file__).parent/'clock.json').write_text(json.dumps(j,indent=2))
