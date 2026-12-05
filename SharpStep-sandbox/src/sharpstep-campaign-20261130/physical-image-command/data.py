from pathlib import Path
import sys,os,tarfile,json,cv2,numpy as np
from scipy.spatial.transform import Rotation
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent
PROJECT=P.parents[2];AUD=P.parent/'physical-task-audit'
sys.path.insert(0,str(AUD))
from sensors import CACHE,read,frame,SPEC,FEET
DES={**SPEC['train'],**SPEC['holdout']};ordered=list(DES);tsplit=['train']*4+['test']*4
def write(dst,v):
    dst.parent.mkdir(exist_ok=True,parents=True);tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=1,allow_nan=False,default=lambda v:v.item())+'\n');tmp.replace(dst)
def parse(dst):return json.loads(dst.read_text())
def bind(i):os.sched_setaffinity(0,{(2,4,6,7)[i%4]});cv2.setNumThreads(1)
def quant(x):return np.quantile(x,[0,.5,.95,1]).tolist()
def pack(tag):
    bind(ordered.index(tag));folder=CACHE/tag;dst=P/'sensors'/(tag+'.npz');dst.parent.mkdir(exist_ok=True)
    stream=['hdr_front','stim320_imu','anymal_imu','anymal_state_state_estimator','anymal_command_twist'];fields=[['sequence_id'],['ang_vel'],['ang_vel','lin_acc'],['joint_positions','joint_velocities','twist_lin','twist_ang',*[f+'_wrench_force' for f in FEET],*[f+'_state' for f in FEET]],['linear','angular']]
    out={};inv={}
    for s,k,code in zip(stream,fields,['cam','ext','body','st','cmd']):
        a,raw=read(folder,s,['timestamp',*k]);stamp=raw['timestamp'];t0=stamp[0] if code=='cam' else t0
        ts=stamp-t0;pin=(ts>=8)&(ts<=72)
        if code=='cam':pin[:]=True
        t=ts[pin];out[code+'_t']=t;inv[code]=dict(hz=1/np.median(np.diff(t)),dt_ms=quant(1000*np.diff(t)),coverage_s=[t.min(),t.max()])
        for name in k:out[code+'_'+name]=raw[name][pin]
        if code=='cam':
            ca=a;out['k']=np.array(a['camera_info']['K']).reshape(3,3);out['k'][:2]/=4;out['k'][:2,2]-=.375;out['d']=np.array(a['camera_info']['D'])
        if code=='ext':out['axes']=(frame(ca)*frame(a).inv()).as_matrix()
    keys=[m.name for m in tarfile.open(folder/'hdr_frames.tar').getmembers()]
    indices=np.sort([int(Path(k).stem) for k in keys if k.endswith('.jpeg')]);assert np.array_equal(indices,np.arange(100,701))
    pts=out['cam_t'][102:701]-.055;j=np.searchsorted(out['cmd_t'],pts,'right')-1
    v=out['cmd_linear'][:,:2];w=out['cmd_angular'][:,2];jj=np.searchsorted(out['cmd_t'],pts-.25,'right')-1
    inv['images']=dict(n=len(indices),first=int(indices.min()),last=int(indices.max()),seq_breaks=int((np.diff(out['cam_sequence_id'][100:701])!=1).sum()),dt_ms=quant(1000*np.diff(out['cam_t'][100:701])))
    inv['command']=dict(change_250=int(((np.linalg.norm(v[j]-v[jj],axis=1)>=.08)|(abs(w[j]-w[jj])>=.12)).sum()),source_age_ms=quant((pts-out['cmd_t'][j])*1000),ranges=[*np.ptp(v,axis=0),np.ptp(w)])
    if (folder/'anymal_state_actuator.tar').exists():
        names=[f'{i:02d}_{name}' for i in range(12) for name in ('command_position','command_velocity','command_joint_torque','state_joint_position','state_joint_velocity','state_joint_torque','command_mode')]
        _,a=read(folder,'anymal_state_actuator',['timestamp',*names]);t=a['timestamp']-t0;sel=(t>=8)&(t<=72)
        out['act_t']=t[sel]
        for name in ('command_position','command_velocity','command_joint_torque','state_joint_position','state_joint_velocity','state_joint_torque','command_mode'):out['act_'+name]=np.column_stack([a[f'{i:02d}_{name}'][sel] for i in range(12)])
        inv['actuator']=dict(hz=1/np.median(np.diff(t)),modes=np.unique(out['act_command_mode']).tolist(),ranges={k:np.ptp(out['act_'+k],axis=0).tolist() for k in ('command_position','command_velocity','command_joint_torque')})
    np.savez(dst,**out);write(P/'clock'/(tag+'.json'),inv)
def main():
    with ProcessPoolExecutor(4) as q:list(q.map(pack,ordered))
    comp={f.name:{name:(f/(name+'.tar')).exists() for name in ('hdr_frames','hdr_front','stim320_imu','anymal_command_twist','anymal_state_actuator','anymal_state_state_estimator')} for f in sorted(CACHE.iterdir()) if f.is_dir()}
    earlier=parse(P.parent/'physical-twist-forecast/design.json')['grandtour'];write(P/'inventory.json',dict(mission_files=comp,earlier=earlier,image_split=dict(zip(ordered,tsplit)),clock={tag:parse(P/'clock'/(tag+'.json')) for tag in ordered}))
if __name__=='__main__':main()
