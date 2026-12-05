"""Generate regular camera frames on unchanged native walks; isolate target outcome and causal observations."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import os
import sys
import numpy as np
H=Path(__file__).resolve().parent;M=H.parent/'preview-motor'
sys.path.insert(0,str(M))
from controller import MID,F,read,view,pose_query,frame_indices,images,visual_pair
from roi import follow
from authority import score_pt
from observations import mirror_at,rays
def save(p,v):p.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
def grid():return (np.arange(150)+.5)/30
def phase(which):
    if which=='dev':return read(M/'confirmation/design.json'),M/'confirmation/runs'
    return read(H/which/'design.json'),H/which/'runs'
def make(spec,which,src):
    key=spec['clip_id'];out=H/which/'frames'/(key+'.npz')
    if out.exists():return
    p=src/key/'zero';b=spec['packet']['apply_sim_s'];centers=grid();goal=int(np.argmin(abs(centers-(b+.035))));target=centers[goal]
    with np.load(p/'physics/trajectory.npz') as z:
        t=z['time_s'];gyro=z['imu'][0,:,:3];imu=z['imu'][0];joint=z['joints'][0];fo=z['contacts_n'][0]
        query=pose_query(t,z['camera_position_m'][0],z['camera_orientation_wxyz'][0]);ct=z['body_command_issued_s'];cmd=z['body_command_m_s_rad_s'][0]
    cam=view(spec,query,b);doc=read(p/'decision.json');r=doc['readout'];start=int(r['anchor_id'])
    with np.load(p/'optical-prefix.npz') as zz:bank={int(k[5:]):zz[k] for k in zz.files}
    for j in range(start-1,goal+1):
        if j not in bank:bank[j]=images(cam,query,centers[j],j,spec['scene_seed']+411223)
    uv0,old,live=visual_pair(bank[start-1],bank[start]);eligible=np.flatnonzero(live);eligible=eligible if len(eligible) else np.arange(len(live))
    ii=int(eligible[np.argmin(((uv0[eligible]-MID)**2).sum(1))]);uv=uv0[ii:ii+1];np.testing.assert_array_equal(uv[0],r['anchor_xy'])
    pos,rot=query(centers[start:start+1]);cam.paint(pos[0],rot[0]);world=(rays(uv)*mirror_at(cam.depth,uv)[:,None])@rot[0].T+pos[0]
    ref,visible=score_pt(world,cam,query,target)
    loc=[old[ii],uv[0]];seen=[bool(live[ii])]*2
    for j in range(start+1,goal):
        nxt,ok=follow(bank[j-1],bank[j],np.array([loc[-1]]));loc.append(nxt[0]);seen.append(seen[-1] and bool(ok[0]))
    keep=(t>=centers[start-1]-.06)&(t<=target+.006);kk=ct<=target+.006
    times=np.array([v['sim_s'] for v in read(p/'wire.json')['events'] if v['kind']=='observer']);assert len(times)==1
    out.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out,first=start-1,goal=goal,onset=b,target=target,receipt=times[0],future_u=spec['packet']['yaw_rad_s'],old_u=spec['prefix_yaw_rad_s'],
              frames=np.stack([bank[j] for j in range(start-1,goal+1)]),track=np.array(loc),good=seen,
              t=t[keep],imu=imu[keep],joints=joint[keep],forces=fo[keep],cmd_t=ct[kk],cmd=cmd[kk],
              truth_uv=ref[0],truth_visible=visible[0])
def worker(payload):
    core,phase_name,src,specs=payload;os.sched_setaffinity(0,{core})
    for s in specs:make(s,phase_name,src)
if __name__=='__main__':
    w=sys.argv[1];d,src=phase(w);cores=[2,4,6,7]
    with ProcessPoolExecutor(4) as e:list(e.map(worker,[(c,w,src,d['clips'][j::4]) for j,c in enumerate(cores)]))
    print('regular observed inputs and protected future exposures recorded',len(d['clips']))
