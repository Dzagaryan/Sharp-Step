"""Causal rotation, prior optical flow and measured robot state in calibrated image coordinates."""
from data import *
from scipy.spatial import cKDTree
PARAMS={'pre50':(.050,.005),'delay20':(.050,.020),'pre25':(.025,.005),'pre75':(.075,.005),'late_imu':(-.022,0.)}
def lookup(t,v,query,age):
    j=np.searchsorted(t,query,'right')-1;use=j.clip(0,len(t)-1);a=query-t[use];valid=(j>=0)&(a<=age)
    return np.where(valid[...,None],v[use],0),valid,a
class Gyro:
    def __init__(self,z):
        self.k=z['k'];self.d=z['d'];self.t=z['ext_t'];self.w=z['ext_ang_vel']@z['axes'].T
        dt=np.diff(self.t);self.ms=np.zeros((len(self.t),3,3));self.ms[0]=np.eye(3)
        inc=Rotation.from_rotvec(self.w[:-1]*dt[:,None]).as_matrix()
        for i in range(len(dt)):self.ms[i+1]=self.ms[i]@inc[i]
    def at(self,time):
        x=np.atleast_1d(time);j=np.searchsorted(self.t,x,'right')-1;assert j.min()>=0 and j.max()<len(self.t)
        return self.ms[j]@Rotation.from_rotvec(self.w[j]*(x-self.t[j])[:,None]).as_matrix()
    def rays(self,p):
        u=cv2.fisheye.undistortPoints(p[:,None].astype('f8'),self.k,self.d)[:,0]
        return np.concatenate([u,np.ones((len(u),1))],axis=1)
    def shift(self,rays,a,b,p):
        m=np.swapaxes(b,-1,-2)@a
        q=np.einsum('nij,nj->ni',m,rays)
        pix=cv2.fisheye.projectPoints(q[:,None],np.zeros(3),np.zeros(3),self.k,self.d)[0][:,0]
        return (pix-p).clip(-160,160)
def basis(xy,res):
    x=(xy[:,0]-239.5)/240;y=(xy[:,1]-159.5)/160
    return np.column_stack((np.ones(len(x)),x,y,x*x-1/3,x*y,y*y-1/3,res.clip(-12,12)/4)).astype('f4')
def coeff(b,target,valid,robust=True):
    if valid.sum()<8:return np.zeros((b.shape[1],2),'f4')
    z=b[valid].astype('f8');y=target[valid].clip(-48,48).astype('f8');w=np.ones(len(z));reg=np.eye(z.shape[1])*.35
    for _ in range(2 if robust else 1):
        p=np.linalg.solve(z.T@(w[:,None]*z)+reg,z.T@(w[:,None]*y));w=np.minimum(1,2.0/np.maximum(np.linalg.norm(z@p-y,axis=1),.01))
    return p.astype('f4')
def features(tag,mode):
    dest=P/'inputs'/mode/(tag+'.npz')
    if dest.exists():return
    with np.load(P/'sensors'/(tag+'.npz')) as file:z=dict(file)
    with np.load(P/'labels'/(tag+'.npz')) as file:v={k:file[k] for k in ('xy','prev','past','has')}
    gy=Gyro(z);h,guard=PARAMS[mode];ids=np.arange(101,700);prior=z['cam_t'][ids-1];now=z['cam_t'][ids];end=now+.100
    if mode.startswith('event'):
        cmd=z['cmd_t'];ev=np.searchsorted(cmd,now+.0215,'right').clip(0,len(cmd)-1)
        event_ok=(cmd[ev]>now+.0215)&(cmd[ev]+guard<=end-.0215-.005)
        event_cut=np.where(event_ok,cmd[ev],end-.055);decision=event_cut+guard
        cut=event_cut+(.015 if mode=='event20fast' else 0.)
    else:
        decision=end-h;cut=decision-guard;event_ok=np.ones(len(now),bool)
    cf=(now+.0215+guard<=decision+1e-8)&event_ok
    hist=cut[:,None]+np.array([-.150,-.075,-.030,0])[None,:]
    ext,ve,agex=lookup(gy.t,gy.w,hist,.006)
    bx,vb,ageb=lookup(z['body_t'],np.column_stack((z['body_ang_vel'],z['body_lin_acc'])),hist,.020)
    state=np.column_stack([z['st_joint_positions'],z['st_joint_velocities'],z['st_twist_lin'],z['st_twist_ang'],*[z['st_'+f+'_wrench_force'] for f in FEET],*[z['st_'+f+'_state']==1 for f in FEET],*[z['st_'+f+'_state']==2 for f in FEET]])
    st,vs,ages=lookup(z['st_t'],state,hist,.025)
    u=np.column_stack([z['cmd_linear'][:,:2],z['cmd_angular'][:,2]])
    curr,vc,ac=lookup(z['cmd_t'],u,hist,.200);old,vo,ao=lookup(z['cmd_t'],u,hist-.250,.200)
    delay=1.+2*((ids*1103515245+349171)%2147483647)/2147483647.
    perm,vp,ap=lookup(z['cmd_t'],u,hist-delay[:,None],.200)
    change=vc[:,-1]&vo[:,-1]&((np.linalg.norm(curr[:,-1,:2]-old[:,-1,:2],axis=1)>=.08)|(abs(curr[:,-1,2]-old[:,-1,2])>=.12))
    after=vc[:,-1]&(cut-(z['cam_t'][ids]+.0215)>ac[:,-1])
    cv=[];gyro=[];base=[];bs=[];gfeat=[]
    for i,(p,q,past) in enumerate(zip(v['xy'],v['prev'],v['past'])):
        row=lambda y:(4*y+1.5-640)*.000025
        tp=prior[i]+row(q[:,1]);ts=now[i]+row(p[:,1]);te=end[i]+row(p[:,1])
        rr=gy.rays(p);rc=gy.at(ts);rp=gy.at(tp)
        if mode=='late_imu':re=gy.at(te)
        else:
            assert max(ts)<cut[i] or not cf[i]
            w,iok,_=lookup(gy.t,gy.w,np.array([cut[i]-.008,cut[i]-.004,cut[i]]),.006)
            re=gy.at(cut[i])[0]@Rotation.from_rotvec(w.mean(0)[None,:]*(te-cut[i])[:,None]).as_matrix()
        pg=gy.shift(rr,rc,rp,p);fg=gy.shift(rr,rc,re,p)
        # Displacement of source point to prior, relative to rotational prediction. Negate for future.
        residual=p+pg-q
        if past.any():
            neigh=cKDTree(p[past]).query(p,k=min(4,int(past.sum())))[1];fill=np.median(residual[past][neigh].reshape(len(p),-1,2),axis=1)
            prevflow=np.median((p-q)[past][neigh].reshape(len(p),-1,2),axis=1)
        else:fill=prevflow=np.zeros_like(p)
        residual=np.where(past[:,None],residual,fill);trans=np.where(past[:,None],p-q,prevflow)
        b=basis(p,residual);common=fg+.7*residual
        prior_fit=coeff(b,trans,past).ravel();rel_fit=coeff(b,residual,past).ravel()
        visual=np.r_[prior_fit,rel_fit,np.median(trans[past],axis=0) if past.any() else [0,0],past.sum()/max(1,v['has'][i].sum())]
        cv.append(trans);gyro.append(fg);base.append(common);bs.append(b);gfeat.append(visual)
    def command(a,ok,age):return np.column_stack((a.reshape(len(ids),-1),ok,np.minimum(age,.22)/.2)).astype('f4')
    xstate=np.column_stack((ext.reshape(len(ids),-1),bx.reshape(len(ids),-1),st.reshape(len(ids),-1),ve,vb,vs)).astype('f4')
    data=dict(xstate=xstate,xvis=np.array(gfeat,'f4'),cmd=command(curr,vc,ac),old=command(old,vo,ao),shuf=command(perm,vp,ap),
              valid=cf&ve.all(1)&vb.all(1)&vs.all(1),coverage=cf,hascmd=vc[:,-1],change=change,after=after,age=ac[:,-1],
              base=np.array(base,'f4'),gyro=np.array(gyro,'f4'),cv=np.array(cv,'f4'),basis=np.array(bs,'f4'))
    if 'act_t' in z:
        a,check,_=lookup(z['act_t'],z['act_command_position'],hist,.015);ak,_,_=lookup(z['act_t'],np.column_stack((z['act_state_joint_position'],z['act_state_joint_velocity'],z['act_state_joint_torque'])),hist,.015)
        data.update(joint_cmd=a.reshape(len(ids),-1).astype('f4'),act_state=ak.reshape(len(ids),-1).astype('f4'))
    dest.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest,**data)
def lane(tag):
    bind(ordered.index(tag))
    import time
    p=P/'labels'/(tag+'.npz')
    while not (P/'working-rgb'/(tag+'.npy')).exists():time.sleep(.4)
    for m in PARAMS:features(tag,m)
if __name__=='__main__':
    tags=list(SPEC['train' if sys.argv[1]=='train' else 'holdout'])
    with ProcessPoolExecutor(4) as q:list(q.map(lane,tags))
