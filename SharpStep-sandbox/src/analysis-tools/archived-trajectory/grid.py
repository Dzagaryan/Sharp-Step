from pathlib import Path
import numpy as np,sys,json,csv
from scipy.spatial.transform import Rotation,Slerp
from scipy.stats import t as stud
from collections import defaultdict
R=Path(__file__).resolve().parents[2] / 'projects/SharpStep-sandbox/runs'
root=R/'sharpstep-campaign-20261128/forecast-confirm'; sys.path.insert(0,str(root.parent/'fast-imu'))
import motion
D=Path(__file__).parent
records={}
with (root/'frames.csv').open() as f:
 for r in csv.DictReader(f):
  if r['mode'] in ['sensor','plan']:records[r['clip'],int(r['frame']),r['phase'],r['mode']]=r
heads=motion.load_heads(); design=motion.read(root/'design.json')
u,v=np.meshgrid(np.linspace(-75,75,9),np.linspace(-41,41,7))
xy=np.column_stack((u.ravel(),v.ravel()))
def rays(xy):
 return np.column_stack((np.ones(len(xy)),-xy/138.))
grid=rays(xy)
def proj(p):
 assert np.all(p[:,0]>0);return -138*p[:,1:]/p[:,:1]
# Use full 384 x 216 readout, reporting distances at half scale. v= (y384-107.5)/2.
def dt(y):return .020*(2*y)/215
def interp(nodes,off):return np.stack([np.interp(off,motion.NODES,col) for col in nodes.T],axis=1)
def view_of(ray,pp):
 return Rotation.from_rotvec(pp[:,3:]).inv().apply(ray-pp[:,:3])
def rectify(uv,pp):
 direction=Rotation.from_rotvec(pp[:,3:]).apply(rays(uv))
 return proj(pp[:,:3]+direction*((1-pp[:,0])/direction[:,0])[:,None])
def meanpos(a):return float((a*a).sum(-1).mean())
out=[]
for spec in design['clips']:
 cid=spec['clip_id'];src=root/'physical'/cid
 data=motion.load_streams(src/'physics/trajectory.npz',0); rec=motion.packet(src)
 ids=[spec['first_frame'],spec['first_frame']+1]; centers=(np.array(ids)+.5)/30
 rot=Slerp(data['time_s'],Rotation.from_quat(data['camera_orientation_wxyz'][:,[1,2,3,0]]))
 def position(ts):return np.column_stack([np.interp(ts,data['time_s'],col) for col in data['camera_position_m'].T])
 poses={}
 for phase in ('pre','close'):
  cut=motion.cutoffs(centers,phase);ready=motion.features(data,centers,cut,'fast')
  reg,cor,gains=heads['fast',phase];poses[phase,'sensor']=motion.sensor(ready,reg,gains)
  poses[phase,'plan']=poses[phase,'sensor']+motion.evaluate_head(motion.plan_features(centers,cut,ready[2],rec),cor)
 for j,(f,c) in enumerate(zip(ids,centers)):
  c0=position([c])[0];r0=rot(c)
  def truth(off):return np.column_stack([r0.inv().apply(position(c+off)-c0),(r0.inv()*rot(c+off)).as_rotvec()])
  # fixed point solution determines observed RS row for every landmark from its true trajectory.
  rs=xy.copy()
  for _ in range(20):
   new=proj(view_of(grid,truth(dt(rs[:,1]))))
   if np.max(abs(rs-new))<1e-10:break
   rs=new
  assert abs(rs).max(axis=0)[0]<95 and abs(rs[:,1]).max()<53.75
  off=dt(rs[:,1]);gold=truth(off)
  assert np.max(abs(rectify(rs,gold)-xy))<1e-8
  timed=((np.arange(48)+.5)/48-.5)*.020
  ref48=truth(timed);refnodes=truth(motion.NODES)
  for phase in ('pre','close'):
   for model in ('sensor','plan'):
    nodes=poses[phase,model][j]
    per48=interp(nodes,timed)
    pix1=np.stack([proj(Rotation.from_rotvec(n[3:]).inv().apply(grid-n[:3])) for n in per48])
    pix2=np.stack([proj(Rotation.from_rotvec(n[3:]).inv().apply(grid-n[:3])) for n in ref48])
    archived=records[cid,f,phase,model]
    np.testing.assert_allclose(meanpos(pix1-pix2),float(archived['ordered_mse']),atol=1e-10,rtol=1e-8)
    translation=meanpos((nodes[:,:3]-refnodes[:,:3])*1000.)
    angle=float(np.mean(np.rad2deg((Rotation.from_rotvec(nodes[:,3:]).inv()*Rotation.from_rotvec(refnodes[:,3:])).magnitude())**2))
    pred=rectify(rs,interp(nodes,off))
    out.append(dict(fam=spec['family'],clip=cid,frame=f,phase=phase,model=model,mm=translation,deg=angle,raw=meanpos(rs-xy),corrected=meanpos(pred-xy),oracle=meanpos(rectify(rs,gold)-xy),ordered=meanpos(pix1-pix2),w2=float(archived['w2_mse'])))
def band(val):
 m=np.mean(val);d=stud.ppf(.975,len(val)-1)*np.std(val,ddof=1)/np.sqrt(len(val))
 return [float(x) for x in (m,m-d,m+d)]
summary={}
for phase in ('pre','close'):
 for k in ('mm','deg','raw','corrected','oracle','ordered','w2'):
  cols={}
  for n in ('sensor','plan'):
   families=defaultdict(list)
   for r in out:
    if r['phase']==phase and r['model']==n:families[r['fam']].append(r[k])
   assert len(families)==18 and set(map(len,families.values()))=={6}
   cols[n]=np.array([np.sqrt(np.mean(families[f])) for f in sorted(families)])
  diff=cols['sensor']-cols['plan'];summary[phase+'-'+k]={'sensor':float(cols['sensor'].mean()),'plan':float(cols['plan'].mean()),'gain':band(diff),'positive':int((diff>0).sum())}
reference=motion.read(root/'results.json')['estimates']['all']
for phase in ('pre','close'):
 for k in ('w2','ordered'):
  for model in ('sensor','plan'):np.testing.assert_allclose(summary[phase+'-'+k][model],reference[phase+'-'+k+'_mse'][model],atol=1e-10)
print(json.dumps(summary,indent=1));(D/'grid.json').write_text(json.dumps(summary))
with (D/'grid-frames.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
