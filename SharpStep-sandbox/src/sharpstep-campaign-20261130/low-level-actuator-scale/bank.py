from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'low-level-actuator'
sys.path.insert(0,str(OLD))
import data as original

def arrangement(s,m,j,i):
    q=s['joints'][0,:,:12];dq=s['joints'][0,:,12:]
    imu=s['imu'][0];force=s['contacts_n'][0];foot=s['foot_position_b_m'][0]
    state=m['actor_input'][j]
    records=[]
    for mirror in (False,True):
        sg=np.array([1.,-1.,1.]) if mirror else np.ones(3)
        gyro=-sg if mirror else sg
        idx=[1,0,3,2] if mirror else list(range(4))
        sign=np.array([-1.,1.,1.])[:,None] if mirror else np.ones((3,1))
        def joint(x):
            return (x.reshape(3,4)[:,idx]*sign).ravel()
        def xyz(x):return (x[idx]*sg).ravel()
        def actor(st):
            cmd=st[9:12]*([1,-1,-1] if mirror else [1,1,1])
            return np.r_[st[:3]*sg,st[3:6]*gyro,st[6:9]*sg,cmd,joint(st[12:24]),joint(st[24:36]),joint(st[36:48])]
        contacts=force[i,idx]
        sm=np.clip(force[i-3:i+1].mean(0)[idx]/55,0,1)
        current=actor(state)
        p=joint(m['proposal'][j]);prev=joint(m['previous'][j])
        co=np.r_[current,p,prev,np.log1p(contacts),sm,xyz(foot[i]),imu[i,:3]*gyro,imu[i,3:]*sg]
        history=[]
        for k in (1,2,4,8,12,16):
            history.extend((imu[i-k,:3]*gyro,imu[i-k,3:]*sg,joint(q[i-k]),joint(dq[i-k]),np.log1p(force[i-k,idx]),xyz(foot[i-k])))
        for k in (1,2,3,5,8):
            st=m['actor_input'][j-k]
            history.extend((st[:3]*sg,st[3:6]*gyro,joint(m['proposal'][j-k])))
        heights=state[48:]
        grid=heights.reshape(11,17)
        if mirror:grid=grid[::-1]
        terrain=np.r_[np.percentile(heights,[5,25,50,75,95]),heights.mean(),heights.std(),grid.ravel(),m['time_s'][j]]
        velocity=np.r_[state[:3]*sg+np.cross(imu[i,:3]*gyro,original.OFFSET),imu[i,:3]*gyro]
        geom=np.r_[joint(q[i]),joint(dq[i]),xyz(foot[i]),p,prev,force[i,idx],force[i-3:i+1].mean(0)[idx],force[i-7:i-3].mean(0)[idx],imu[i,:3]*gyro]
        up=-current[6:9];up=up/max(np.linalg.norm(up),1e-8)
        ex=np.array([1.,0.,0.])-up*up[0];ex=ex/max(np.linalg.norm(ex),1e-8);ey=np.cross(up,ex)
        feet=xyz(foot[i]).reshape(4,3);step=((feet-xyz(foot[i-2]).reshape(4,3))/.01
                                             +np.cross(current[3:6],feet)+current[:3])
        gx=np.clip((feet@ex+.8)*10,0,15.99999);gy=np.clip((feet@ey+.5)*10,0,9.99999)
        tx,ty=gx.astype(int),gy.astype(int);fx,fy=gx-tx,gy-ty
        ground=(1-fy)*((1-fx)*grid[ty,tx]+fx*grid[ty,tx+1])+fy*((1-fx)*grid[ty+1,tx]+fx*grid[ty+1,tx+1])
        height=ground+.5+feet@up-.022
        vz=step@up
        duty=(force[i-15:i+1,idx]>10).mean(0)
        impact20=np.clip(1-(height+.02*vz)/.035,0,1);impact50=np.clip(1-(height+.05*vz)/.035,0,1)
        moment=np.cross(feet,contacts[:,None]*up)
        phys=np.r_[height,vz,duty,impact20,impact50,moment.ravel()]
        geom=np.r_[geom,phys,up]
        records.append((np.r_[co,np.concatenate(history),terrain,phys],velocity,geom))
    return list(map(np.stack,zip(*records)))

def source(split):
    if split=='partial':return HERE/'train'
    if split=='old18':return OLD/'dev'
    if split=='old36':return OLD/'confirm'
    return HERE/split

def extract(split):
    if split=='test':assert (HERE/'frozen.json').exists()
    src=source(split);spec=json.loads((src/'design.json').read_text())['clips'][::2]
    if split=='partial':
        assigned=json.loads((HERE/'train-sanity-assignment.json').read_text());spec=[r for r in spec if r['family'] in assigned]
    allx=[];allv=[];allg=[];ally=[];allj=[];allz=[]
    for row in spec:
        key=row['family']
        def load(arm):
            p=src/'captures'/(key+'-'+arm)
            assert (p/'done').exists(),p
            return original.read_np(p/'motor.npz'),original.read_np(p/'physics/trajectory.npz')
        m,s=load('policy');n,held=load('hold')
        t=row['fork'];i=original.ix(s['time_s'],t);j=original.ix(m['time_s'],t)
        for k in ('actor_input','action','previous','proposal'):
            np.testing.assert_array_equal(m[k][:j+1],n[k][:j+1])
        np.testing.assert_array_equal(m['selected'],m['proposal'])
        np.testing.assert_array_equal(n['selected'][:j],m['selected'][:j])
        np.testing.assert_array_equal(n['selected'][j],n['previous'][j])
        nb=np.arange(len(n['selected']))!=j
        np.testing.assert_array_equal(n['selected'][nb],n['proposal'][nb])
        for a in (m,n):np.testing.assert_array_equal(a['apply_word'],np.repeat(a['selected'],4,axis=0))
        for k in ('imu','joints','contacts_n','foot_position_b_m','camera_position_m','camera_orientation_wxyz','joint_target_rad','command'):
            np.testing.assert_array_equal(s[k][:,:i+1],held[k][:,:i+1])
        np.testing.assert_array_equal(s['body_command_m_s_rad_s'],held['body_command_m_s_rad_s'])
        np.testing.assert_array_equal(s['command'],held['command'])
        xx=[];vv=[];gg=[];yy=[]
        for ii in range(112,345,4):
            jj=original.ix(m['time_s'],float(s['time_s'][ii]))
            x,v,g=arrangement(s,m,jj,ii);xx.append(x);vv.append(v);gg.append(g)
            yy.append(np.stack([original.truth(s,ii,h) for h in (4,10)]))
        allx.append(xx);allv.append(vv);allg.append(gg);ally.append(yy);allj.append((i-112)//4)
        allz.append(np.stack([original.truth(held,i,h) for h in (4,10)]))
    for k in (() if split=='partial' else ('motor.npz','physics/trajectory.npz')):
        key=spec[0]['clip_id']
        a=original.read_np(src/'captures'/key/k);b=original.read_np(src/'repeat'/key/k)
        for field in a:np.testing.assert_array_equal(a[field],b[field])
    dest=HERE/'bank';dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/(split+'.npz'),x=np.asarray(allx,dtype='f4'),v=np.asarray(allv,dtype='f4'),g=np.asarray(allg,dtype='f4'),
                        y=np.asarray(ally),event=allj,held=allz,id=[v['family'] for v in spec],terrain=[v['surface'] for v in spec])
    print(split,len(spec),np.shape(allx),flush=True)
if __name__=='__main__':extract(sys.argv[1])
