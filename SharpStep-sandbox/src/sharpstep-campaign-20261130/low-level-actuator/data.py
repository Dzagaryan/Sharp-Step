from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
PIXELS=np.array([[d,-(u-96)*d/120,-(v-54)*d/120] for d in (1,3,6) for u in (32,64,96,128,160) for v in (24,54,84)])
OFFSET=np.array([.15,0,.15])

def read_np(path):
    with np.load(path) as a:
        return {k:a[k] for k in a}
def load(phase,key):
    p=HERE/phase/'captures'/key
    assert (p/'done').exists(),p
    return read_np(p/'motor.npz'),read_np(p/'physics/trajectory.npz')
def ix(times,t):
    near=np.argmin(abs(times-t))
    assert abs(times[near]-t)<1e-8,(t,times[near])
    return near
def rotation(s,index):
    return Rotation.from_quat(s['camera_orientation_wxyz'][0,index][[1,2,3,0]])
def truth(s,i,h):
    r0=rotation(s,i)
    return np.r_[r0.inv().apply(s['camera_position_m'][0,i+h]-s['camera_position_m'][0,i]),
                 (r0.inv()*rotation(s,i+h)).as_rotvec()]
def coords(d):
    v=Rotation.from_rotvec(d[3:]).inv().apply(PIXELS-d[:3])
    return np.column_stack((96-120*v[:,1]/v[:,0],54-120*v[:,2]/v[:,0]))
def err(a,b):
    return np.linalg.norm(coords(a)-coords(b),axis=1).mean()
def features(s,m,j,i,h):
    dt=.005*h
    state=m['actor_input'][j].astype(float)
    imu=s['imu'][0]; joints=s['joints'][0]
    forces=s['contacts_n'][0]
    contact=np.clip(forces[i]/55.,0,1)
    smoothed=np.clip(forces[i-3:i+1].mean(0)/55.,0,1)
    xyz=s['foot_position_b_m'][0,i]
    d=(m['previous'][j]-m['proposal'][j]).astype(float)
    dleg=d.reshape(3,4)
    velocity=np.r_[state[:3]+np.cross(imu[i,:3],OFFSET),imu[i,:3]]*dt
    past=-truth(s,i,-4)*dt/.02
    common=np.r_[state[:48],m['proposal'][j],d,contact,smoothed,
                 imu[i],imu[i-2],imu[i-4],imu[i-8],joints[i-4],xyz.ravel()]
    full=np.r_[common,state[48:]]
    diff={}
    diff['word']=d
    diff['support']=np.r_[d,(dleg*contact).ravel(),(dleg*smoothed).ravel()]
    side=np.array([1,-1,1,-1]); front=np.array([1,1,-1,-1])
    subsets=(np.ones(4),side,front,side*front)
    compressed=np.stack([np.sum(dleg*(.2+.8*smoothed)*sg,axis=1) for sg in subsets]).ravel()
    diff['body']=compressed
    diff['both']=np.r_[d,compressed]
    return dict(v=velocity,past=past,cm=common,full=full,diff=diff)
def group(phase):
    records=json.loads((HERE/phase/'design.json').read_text())['clips']
    out=[]
    for row in records[::2]:
        key=row['family']; t=row['fork']
        mp,p=load(phase,key+'-policy')
        mh,held=load(phase,key+'-hold')
        i=ix(p['time_s'],t);j=ix(mp['time_s'],t)
        for k in ['actor_input','action','previous','proposal']:
            np.testing.assert_array_equal(mp[k][:j+1],mh[k][:j+1])
        np.testing.assert_array_equal(mp['selected'][:j],mh['selected'][:j])
        np.testing.assert_array_equal(mp['selected'],mp['proposal'])
        np.testing.assert_array_equal(mh['selected'][j],mh['previous'][j])
        nb=np.arange(len(mp['time_s']))!=j
        np.testing.assert_array_equal(mh['selected'][nb],mh['proposal'][nb])
        for a in (mp,mh):
            np.testing.assert_array_equal(a['apply_word'],np.repeat(a['selected'],4,axis=0))
        for k in ['camera_position_m','camera_orientation_wxyz','joints','imu','contacts_n','foot_position_b_m','joint_target_rad','command']:
            np.testing.assert_array_equal(p[k][:,:i+1],held[k][:,:i+1],err_msg=key+k)
        np.testing.assert_array_equal(p['body_command_m_s_rad_s'],held['body_command_m_s_rad_s'])
        np.testing.assert_array_equal(p['command'],held['command'])
        ordinary={};events={}
        for h in (4,10):
            ordinary[h]=[]
            for jj,tt in enumerate(mp['time_s']):
                if .56-1e-8<=tt<=1.72+1e-8:
                    ii=ix(p['time_s'],tt)
                    ordinary[h].append((features(p,mp,jj,ii,h),truth(p,ii,h)))
            events[h]=(features(p,mp,j,i,h),truth(p,i,h),truth(held,i,h))
        out.append(dict(id=key,terrain=row['surface'],ordinary=ordinary,events=events,qdiff=mp['previous'][j]-mp['proposal'][j]))
    dest=HERE/phase
    for target in ('motor.npz','physics/trajectory.npz'):
        a=read_np(dest/'repeat'/(phase+'-001-policy')/target)
        b=read_np(dest/'captures'/(phase+'-001-policy')/target)
        for k in a: np.testing.assert_array_equal(a[k],b[k],err_msg=target+k)
    return out
