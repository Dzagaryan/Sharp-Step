from pathlib import Path
import numpy as np, cv2, sys, json
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parents[2] / 'projects/SharpStep-sandbox/runs/four-stage-rates-optics-v1'
sys.path.insert(0,str(P))
from geometry_audit import oracle_map,source,X,Y,psnr,flow,Profile,StreamPredictor,ROW,H
from pipeline import BORDER,ROW as grid_dt
cv2.setNumThreads(1)
def run(route):
 v=source(route); pr=StreamPredictor(route);profile=Profile()
 rows=[]
 with np.load(P/'acquisitions'/f'{route}.npz') as raw:
  a={k:raw[k] for k in ('sharp','rowsharp','depth','time','p','r')}
 for i,c in enumerate(a['time']):
  def exact(dep):return oracle_map(v,c,a['p'][i],a['r'][i],dep)
  gt=exact(a['depth'][i]); maps={'raw':(X,Y),'true_2m':exact(np.full_like(a['depth'][i],2.)),'true_depth':gt}
  for label in ('A','B'):
   twist,_=pr.predict(label,c+.014,c,profile)
   # Integrate the same estimated constant twist with true 6D rigid-body motion, and
   # send all camera pose samples through the very same nonlinear projection as truth.
   from scipy.spatial.transform import Rotation
   fturn=Rotation.from_rotvec(ROW[:,None]*twist[None,3:]).as_matrix()
   rot=a['r'][i]; pos=a['p'][i]
   # Exponential of the time-scaled body twist; left Jacobian of SO(3).
   w=twist[3:].astype('f8');vel=twist[:3].astype('f8');n=np.linalg.norm(w)
   if n>1.e-6:
    shift=ROW[:,None]*vel+(2*np.sin(n*ROW/2)**2/n**2)[:,None]*np.cross(w,vel)+((n*ROW-np.sin(n*ROW))/n**3)[:,None]*np.cross(w,np.cross(w,vel))
   else:shift=ROW[:,None]*vel
   class Proxy:
    def poses(self,t):
     assert np.max(abs(t-c-ROW))<1e-10
     return pos+shift@rot.T,rot@fturn
   base=np.full_like(a['depth'][i],2.)
   maps[label]=oracle_map(Proxy(),c,pos,rot,base)
   dx,dy=flow(twist); dt=grid_dt/(1-(.008/(H-1))*dy)
   maps[label+'arch']=(X+dx*dt,Y+dy*dt)
  rec={}
  for k,(x,y) in maps.items():
   im=cv2.remap(a['rowsharp'][i],x,y,cv2.INTER_LINEAR,borderMode=BORDER)
   err=np.hypot((x-gt[0])[8:-8,8:-8],(y-gt[1])[8:-8,8:-8]).mean(dtype='f8')
   rec[k]=[float(err),psnr(im,a['sharp'][i])[0]]
  rows.append(rec)
 return route,{k:np.mean([r[k] for r in rows],axis=0).tolist() for k in rows[0]}
if __name__=='__main__':
 import os
 with ProcessPoolExecutor(4) as pool: vault=dict(pool.map(run,range(51,61)))
 means={k:np.mean([r[k] for r in vault.values()],axis=0).tolist() for k in vault[51]}
 archived=json.loads((P/'geometry-audit.json').read_text())['means']
 for k,old in [('raw','zero'),('Aarch','A'),('Barch','B'),('true_depth','oracle_pose_and_depth')]:
  np.testing.assert_allclose(means[k],[archived[old][2],archived[old][0]],rtol=0,atol=2e-6)
 print(means,flush=True)
 (Path(__file__).parent/'rgb.json').write_text(json.dumps({'means':means,'routes':vault}))
