"""Independent check of the scale and short-term agreement of the two released LIO tracks."""
import h5py,numpy as np
from scipy.spatial.transform import Rotation as R,Slerp
from source import HERE,CACHE,read,write
from analyze_physical import stats,difference
def main():
    with h5py.File(CACHE/'short/data.h5') as h:
        lo=h['ouster/odom/t'][:];hi=h['ouster/hf_odom/t'][:];l=h['ouster/odom/map_T_lidart'][:];f=h['ouster/hf_odom/map_T_lidart'][:]
        lv=h['ouster/odom/lin_vel'][:];sections={k:list(h[k].keys()) for k in ['ouster/odom','ouster/hf_odom']}
    valid=(lo>hi[0])&(lo<hi[-1]);t=lo[valid];la=l[valid];ip=lambda pp,t,hh:np.column_stack([np.interp(t,hh,col) for col in pp.T]);fh=ip(f[:,:3,3],t,hi)
    rot=Slerp(hi,R.from_matrix(f[:,:3,:3]))(t);rl=R.from_matrix(la[:,:3,:3]);dc=(rot.inv()*rl).magnitude();keydiff=fh-la[:,:3,3]
    full=np.diff(f[:,:3,3],axis=0);flow=np.linalg.norm(full,axis=1)/np.diff(hi);low=np.linalg.norm(np.diff(l[:,:3,3],axis=0),axis=1)/np.diff(lo)
    design=read(HERE/'design.json');ref=read(HERE/'references.json');rows=[]
    for w in design['short']['windows']:
        k=w['id'];rr=ref['short/'+k]
        a,b=rr['lidar100'],rr['lidar10']
        pred=read(HERE/'records/short'/(k+'.json'))['methods']['grid']['est']['chain'];row=dict(k=k,hz=w['hz'],valid=pred['ok'],high_mm=np.linalg.norm(a['center'])*1000,low_mm=np.linalg.norm(b['center'])*1000)
        if pred['ok']:
            row.update(pred_mm=1000*np.linalg.norm(pred['translation']),err_high_mm=1000*np.linalg.norm(np.subtract(a['center'],pred['translation'])),err_low_mm=1000*np.linalg.norm(np.subtract(b['center'],pred['translation'])))
        rows.append(row)
    doc=dict(channels=sections,common_keyframes=len(t),global_key_diff_mm=stats(np.linalg.norm(keydiff,axis=1)*1000),global_key_diff_deg=stats(dc*180/np.pi),
      relative_lidar_translation_differences_between_low_keyframe_pairs_mm=stats(1000*np.linalg.norm(np.diff(keydiff,axis=0),axis=1)),
      speed_mps_low=stats(low),speed_mps_high=stats(flow),speed_mps_reported_low=stats(np.linalg.norm(lv,axis=1)),
      high_vs_low_instantaneous_camera_shift_mm=None,window_measures=rows)
    for stat in ('high_mm','low_mm','pred_mm','err_high_mm','err_low_mm'):
        doc['short100_'+stat]=stats([w[stat] for w in rows if w['hz']==100 and stat in w])
    write(HERE/'reference-scale.json',doc)
if __name__=='__main__':main()
