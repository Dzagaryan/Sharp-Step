from pathlib import Path
import numpy as np,sys,json,csv
from scipy.spatial.transform import Rotation,Slerp
from scipy.stats import t as student
import torch
torch.set_num_threads(1)
D=Path(__file__).parent
P=Path(__file__).resolve().parents[2] / 'projects/SharpStep-sandbox/runs/go2-deepblind-command-20261205'
sys.path.insert(0,str(P));import motion
from data import baseline
from collections import defaultdict
reg=motion.Predictor('feature',-1)
def records():
 ref={}
 for r in csv.DictReader((P/'geometry-results/fresh.csv').open()):
  if r['strong']=='1' and r['method']=='feature' and r['condition'] in ('sensors','commands'):
   ref[r['route'],int(r['frame']),r['condition']]=float(r['ray_mse_px384'])
 return ref
archive=records();out=[];u,v=np.meshgrid(np.linspace(-75,75,9),np.linspace(-41,41,7))
xy=np.column_stack((u.ravel(),v.ravel())); grid=np.column_stack((np.ones(len(xy)),-xy/138.))
def proj(p):return -138*p[:,1:]/p[:,:1]
def correct(rs,t,r):
 direction=r.apply(np.column_stack((np.ones(len(rs)),-rs/138.)))
 return proj(t+direction*((1-t[:,0])/direction[:,0])[:,None])
for route in json.loads((P/'routes.json').read_text()):
 with np.load(P/'dataset'/route['key']/'features.npz') as z:
  s,c,g,truth,ids=[z[k] for k in ('s','c','gyro','truth','ids')]
 with np.load(route['motion']) as z:
  times=z['time_s']; pos=z['camera_position_m'][0]; Q=z['camera_orientation_wxyz'][0]
 rot=Slerp(times,Rotation.from_quat(Q[:,[1,2,3,0]]))
 def p_at(t):return np.stack([np.interp(t,times,col) for col in pos.T],-1)
 paths={k:reg(s,c,g,flags) for k,flags in [('sensors',(0,0,0)),('commands',(1,1,1))]}
 gold=2*baseline.projected_pixels(truth,1.)
 errors={k:np.square(2*baseline.projected_pixels(x,1.)-gold).sum(-1).mean((1,2)) for k,x in paths.items()}
 for i,f in enumerate(ids):
  if (route['key'],f,'sensors') not in archive:continue
  t0=(f+.5)/30;p0=p_at(t0);r0=rot(t0)
  def relative(off):return r0.inv().apply(p_at(t0+off)-p0), r0.inv()*rot(t0+off)
  rs=xy.copy()
  for _ in range(20):
   t,r=relative(rs[:,1]*.040/215)
   obs=proj(r.inv().apply(grid-t))
   if np.max(abs(rs-obs))<1e-10:break
   rs=obs
  assert abs(rs).max(axis=0)[0]<95 and abs(rs[:,1]).max()<53.75
  off=rs[:,1]*.040/215;t,r=relative(off)
  assert np.max(abs(correct(rs,t,r)-xy))<1e-8
  for k,allnodes in paths.items():
   nodes=allnodes[i];np.testing.assert_allclose(errors[k][i],archive[route['key'],f,k],atol=5e-5,rtol=3e-4)
   path=np.column_stack([np.interp(off,np.linspace(-.01,.01,5),col) for col in nodes.T])
   p=correct(rs,path[:,:3],Rotation.from_rotvec(path[:,3:]))
   ang=np.rad2deg((Rotation.from_rotvec(nodes[:,3:]).inv()*Rotation.from_rotvec(truth[i,:,3:])).magnitude())
   out.append(dict(fam=route['family'],route=route['key'],frame=f,k=k,
        ray=archive[route['key'],f,k],mm=np.square((nodes[:,:3]-truth[i,:,:3])*1000).sum(-1).mean(),
        deg=np.square(ang).mean(),corrected=np.square(p-xy).sum(-1).mean(),raw=np.square(rs-xy).sum(-1).mean()))
assert len(out)==2*927
summary={}
for metric in ('ray','mm','deg','corrected','raw'):
 cols={}
 for model in ('sensors','commands'):
  fam=defaultdict(list)
  for r in out:
   if r['k']==model:fam[r['fam']].append(r[metric])
  assert len(fam)==18
  cols[model]=np.sqrt([np.mean(fam[s]) for s in sorted(fam)])
 diff=cols['sensors']-cols['commands']; m=diff.mean();hw=student.ppf(.975,17)*diff.std(ddof=1)/np.sqrt(18)
 summary[metric]=dict(sensor=cols['sensors'].mean(),plan=cols['commands'].mean(),gain=[m,m-hw,m+hw])
print(summary)
(D/'deep.json').write_text(json.dumps(summary,default=float))
with (D/'deep-frames.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
