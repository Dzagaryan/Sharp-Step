"""Sensor/register audits independent of the supervised prediction outputs."""
import os,numpy as np
from scipy.spatial.transform import Rotation as R
from signals import H,DES,grand,jeplo,read,write
from forecast import data
def angles(q):return np.rad2deg(np.linalg.norm(q,axis=1))
def main():
 o={}
 for ds in ('jeplo','grandtour'):
  for part in ('train','validation','holdout'):
   for name in DES[ds][part]:
    p=data(name,5);hist=p['cmd'];d=np.abs(hist[:,-1]-hist[:,0]);offset=np.linalg.norm(p['lever'])
    v=dict(group=part,n=len(hist),recent_abs_gt_005=(np.abs(hist[:,-1])>.05).sum(0).tolist(),axis_delta_100ms_gt_01=(d>=.1).sum(0).tolist(),deadzone_any_gt005=int((abs(hist[:,-1])>.05).any(1).sum()),
        command_unique=len(np.unique(hist[:,-1],axis=0)),transfer_rotation_deg=float(np.rad2deg(np.linalg.norm(p['y'][:,2,3:],axis=1)).mean()),lever_m=float(offset))
    if ds=='grandtour' and part=='train':
     s=grand(name);idx=np.arange(100,len(s['pt'])-60,100);i0=idx-10;i1=idx+10;vel=(s['pos'][i1]-s['pos'][i0])/(s['pt'][i1]-s['pt'][i0])[:,None]
     r=s['pr'][idx];pub=s['v'][idx];v['twist_frame_source_check_mps']={k:float(np.median(np.linalg.norm(x-pub,axis=1))) for k,x in {'base':r.inv().apply(vel),'world':vel,'wrong_sign':-r.inv().apply(vel)}.items()}
    if ds=='jeplo':
     s=jeplo(name);cut=src=s['st'];v['header_to_ros_ms']=np.quantile((s['srx']-s['st'])*1000,[0,.5,.95,.99,1.]).tolist()
     out=H/'outcomes'/ds/(name+'-paths.npz')
     if out.exists():
      from scipy.spatial.transform import Rotation
      with np.load(out) as z:
       # Camera and motion-capture target are rigid, so transform both prediction and truth to the observed physical LiDAR center.
       off=s['original_lidar_in_base']-s['lever'];v['qualisys_lidar_center_100ms_mm']={}
       for mode in ('hardware','mocap_past_speed'):
        truth=z[mode+'/y'][:,2].astype('f8');q=R.from_rotvec(truth[:,3:]);ltrue=truth[:,:3]+q.apply(off)-off
        vals={}
        for m in ['physics','sensor','current','stale','shuf']:
         pred=z[mode+'/'+m][:,2].astype('f8');lp=pred[:,:3]+R.from_rotvec(pred[:,3:]).apply(off)-off;vals[m]=np.linalg.norm(lp-ltrue,axis=1).mean()*1000
        v['qualisys_lidar_center_100ms_mm'][mode]=vals
    o[name]=v
 write(H/'source-and-excitation.json',o)
if __name__=='__main__':main()
