"""Check registered RGB, depth and labels against the existing GS96 reference route."""
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

HERE=Path(__file__).resolve().parent;STAND=HERE.parents[1];sys.path.insert(0,str(STAND/'control_gs'))
from concurrent_camera import ConcurrentIntegrator,vector_camera_kernel
from render import Renderer,to_uint8,write_json

raw=STAND/'runs/north-star-servo-dev-v1/raw-0/physics/trajectory.npz'
with np.load(raw) as z:
 t=z['time_s'];p=z['camera_position_m'][0];rot=Slerp(t,Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]))
centers=(np.arange(72)+.5)/30
positions=lambda q:np.stack([np.interp(q,t,x) for x in p.T],axis=-1)
args=positions(centers[0]),rot(centers[0]).as_matrix(),1264201,True
orig=Renderer.from_pose(*args);fast=Renderer.from_pose(*args);from gather_launcher import load
fast.call=load()
base=ConcurrentIntegrator(orig,6);opt=ConcurrentIntegrator(fast,6)
errors={n:[] for n in (24,48)};max_diff=0.;max_depth=0.;neq_ids=0;times=[[],[]]
for c in centers:
 pos=positions(c);R=rot(c).as_matrix()
 for j,item in enumerate((orig,fast) if int(c*30)%2==0 else (fast,orig)):
  tic=time.perf_counter_ns();item.paint(pos,R);times[0 if item is orig else 1].append((time.perf_counter_ns()-tic)/1e6)
 max_diff=max(max_diff,float(np.max(abs(orig.linear-fast.linear))));max_depth=max(max_depth,float(np.max(abs(orig.depth-fast.depth))));neq_ids+=int(np.sum(orig.ids!=fast.ids))
 def image(n,which):
  s=c+((np.arange(n)+.5)/n-.5)*.020
  return to_uint8(which.radiance(positions(s),rot(s).as_matrix())).astype(np.int16)
 ref=image(96,base)
 for n in errors:
  diff=np.abs(image(n,opt)-ref);errors[n].append([float(diff.mean()),float(np.quantile(diff,.99))])
base.pool.shutdown();opt.pool.shutdown()
result=dict(all_frames=len(centers),all_center_linear_max_abs=max_diff,all_center_depth_max_abs=max_depth,centers_total_unequal_ids=neq_ids,
 allowed_N=[n for n,rows in errors.items() if all(a<=.25 and b<=2 for a,b in rows)],
 max_error_by_N={n:np.max(rows,axis=0).tolist() for n,rows in errors.items()},reference_N=96,median_native_subframe_ms=[float(np.median(x)) for x in times])
write_json(HERE/'gather-equivalence.json',result);print(result)
