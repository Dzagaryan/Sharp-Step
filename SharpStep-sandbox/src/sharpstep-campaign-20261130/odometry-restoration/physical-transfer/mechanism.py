from physical_io import *
from physical_prior import lidar_world,Sensor
from physical_model import *
from evaluator import references,validity,outcome
def one(w,d,rig,bank,prior,world,destination=None):
    name=f"{w['block']}-{w['window']}";out=(destination or P/'mechanism')/(name+'.json')
    if out.exists():return
    with np.load(P/'observations/short'/(name+'.npz')) as z:
        k,fb,sl=crop_rig(rig,'central');cam=Camera(k,fb);L=z['L'][:,sl[0],sl[1]];R=z['R'][:,sl[0],sl[1]];ts=z['lt']
    raw=noisy(L,414224+w['block']*11939+w['window']*1217);right=noisy(R,414224+w['block']*11939+w['window']*1217+987651)
    ph=photo(raw,200,8);pr=photo(right,200,8);gray=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in ph]
    z,conf,_=map(np.stack,zip(*(cam.stereo(a,b) for a,b in zip(ph,pr))))
    sensor=Sensor(d,rig,ts,prior);pose=sensor.query(ts);_,ra=sensor.query(ts-.008);_,rb=pose
    gs=np.stack([np.rint(np.clip(128+12*(cam.transform(a.T@b,[0,0,0],4.)-GRID),0,255)).astype('u1') for a,b in zip(ra,rb)])
    visual=cam.refine(gray,z,conf,pose)
    p,r=world(ts);actual=(np.einsum('ij,tj->ti',r[0].T,p-p[0]),np.einsum('ij,tjk->tik',r[0].T,r))
    obs=lambda pair: np.einsum('tji,tj->ti',pair[1][:-1],np.diff(pair[0],axis=0))
    def angular(pair):
        dd=pair[1][:-1].transpose(0,2,1)@pair[1][1:];rr=actual[1][:-1].transpose(0,2,1)@actual[1][1:]
        return np.rad2deg(Rotation.from_matrix(rr.transpose(0,2,1)@dd).magnitude()).mean()
    metrics={f'{name}_mm':1000*np.linalg.norm(obs(pair)-obs(actual),axis=1).mean() for name,pair in [('wheel',pose),('visual',visual)]}
    metrics['imu_angle_deg']=angular(pose)
    def gyro(j,k):return dis(gray[j],gray[k],cam.map(pose,j,k,4.,True))
    baseline=np.array(produce(ph,200,gyro)[0]);ref,_,points=references(L,R,cam,validity(d,rig,sl))
    # Replace relative translation while keeping every original measured orientation exactly.
    pnew=np.zeros_like(p)
    for i,increment in enumerate(obs(actual),1):pnew[i]=pnew[i-1]+pose[1][i-1]@increment
    methods={}
    for name,pair in [('working',visual),('lidar_translation',(pnew,pose[1])),('lidar_se3',actual)]:
        hist=[ph[0]]
        for j in range(1,len(ts)):
            total=ph[j].astype('f4');weight=np.ones(total.shape[:2],'f4')
            for k0 in range(j-1,max(-1,j-4),-1):
                m=cam.map(pair,j,k0,z[j]);back=cam.map(pair,k0,j,z[k0])
                e=np.linalg.norm(m+warp(back-GRID,m)-GRID,axis=2)
                aligned,good=normalized(ph[j],ph[k0],m,np.exp(-.5*(e/1.25)**2)*inside(m),200)
                total+=aligned*good[...,None];weight+=good
            direct=byte(total/weight[...,None]);beta=conf[j]*np.clip(((weight-1.)/min(j,3)-.2)/.48,0,1)
            rawh=baseline[j].astype('f4');hist.append(byte(rawh+(direct.astype('f4')-rawh)*beta[...,None]))
        v=nn.output(bank,np.concatenate((raw,np.array(ph),np.array(hist),gs),axis=3),200,8)['motion']
        methods[name]=outcome(v,L,ref,points)['rgb']
    old=read(P/'scores/short'/f"{w['block']}-{w['window']}-central-0.json")
    assert abs(old['methods']['select']['rgb']['all']['db']-methods['working']['all']['db'])<.001
    methods['g']=old['methods']['g']['rgb'];write(out,dict(metrics=metrics,methods=methods))
def lane(i):
    bind(i);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    bank=nn.weights(841135,['motion']);prior=read(P/'prior.json');d,rig=info('short')
    with h5py.File(CACHE/'short/data.h5') as f:world=lidar_world(f,rig)
    for w in read(P/'design.json')['short'][i::2]:one(w,d,rig,bank,prior,world)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:list(pool.map(lane,(0,1)))
