from pathlib import Path
import numpy as np,json
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
def sysid():
    src=D.parent/'twist-forecast';cs=read(src/'design.json')['clips'];fams=sorted(set(v['family'] for v in cs));out={}
    for mode,ax,branch in [('side',1,'y'),('yaw',2,'w')]:
        sets={}
        for fam in fams:
            vv=[v for v in cs if v['family']==fam];sp=vv[0];rr=[]
            for sign in ['minus','plus']:
                case=next(z for z in vv if z['branch']==branch+sign);path=src/'physical'/case['clip_id']/'physics/trajectory.npz'
                with np.load(path) as a:
                    t=a['time_s'];g=a['imu'][0,:,:3];r=Rotation.from_quat(a['camera_orientation_wxyz'][0][:,[1,2,3,0]])
                    vel=r.inv().apply(np.gradient(a['camera_position_m'][0],.005,axis=0))-np.cross(g,[.15,0,.15])
                    rr.append((a['command'][0,:,ax],vel[:,1] if mode=='side' else g[:,2]))
            mask=(t>=sp['apply']-.01)&(t<sp['apply']+.60)
            sets.setdefault(sp['split'],[]).append([rr[1][0][mask]-rr[0][0][mask],rr[1][1][mask]-rr[0][1][mask]])
        trade=[]
        for lag in np.arange(0,81,5):
            for tau in np.arange(10,201,10):
                alpha=-np.expm1(-5/tau);tr={}
                for spl,ls in sets.items():
                    X=[];Y=[]
                    for u,y in ls:
                        v=lfilter([alpha],[1,alpha-1],u);delay=1+int(lag//5);z=np.r_[np.zeros(delay),v[:-delay]]
                        X.extend(z);Y.extend(y)
                    tr[spl]=(np.array(X),np.array(Y))
                x,y=tr['dev'];gain=np.dot(x,y)/max(x@x,1e-9);rmse=np.sqrt(np.mean((gain*x-y)**2))
                xe,ye=tr['test'];re=np.sqrt(np.mean((gain*xe-ye)**2));trade.append((rmse,re,int(lag),int(tau),gain))
        a=min(trade);out[mode]=dict(development_rmse=a[0],earlier_test_rmse=a[1],lag=a[2]/1000,tau=a[3]/1000,gain=a[4],families={k:len(v) for k,v in sets.items()})
    write(D/'system.json',out);print(out)
ARMS=['visual72','visual144','gyro72','gyro144','feed','feedplan','mpc','plan']
def make(split):
    if split=='test':assert read(D/'gate.json')['pass']
    nums=6 if split=='dev' else 24;start=99430500 if split=='dev' else 99432100;clips=[]
    for i in range(nums):
        seed=start+i;g=np.random.default_rng(seed);f=f'bodycam-{split}-{i+1:02}';a=(.74,.80,.86)[i%3]
        pos={k:round(g.uniform(-h,h),5) for k,h in [('x',.15),('y',.15),('yaw',.14)]}
        d=round(g.uniform(.65,1.),5);mag=round(g.uniform(.45,.6),5);side=round(g.uniform(-.135,.135),4)
        for key,direction in [('left',1),('right',-1)]:
            clips.append(dict(family=f,clip_id=f+'-'+key,seed=seed,scene_seed=seed+200000,branch=key,surface=['flat','wave','uneven'][i%3],profile='inspect',initial_pose=pos,
                depth=d,bearing=side,command_waypoints=[[-2.,0,0,0],[.15,0,0,0],[.45,.14,0,0],[1.8,.14,0,0]],
                packet=dict(issue=round(a-.12,4),start=a,stop=round(a+.48,4),ramp=.04,vy=direction*mag)))
    arms=ARMS if split=='dev' else read(D/'gate.json')['arms']
    spec=dict(sample_hz=200,control_hz=50,warmup_s=2,duration_s=1.8,observer_transport_ms=0,camera_offset_m=[.15,0,.15],frames=18,subframes=48,clips=clips,arms=arms)
    write(D/split/'design.json',spec)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='sysid':sysid()
    else:make(sys.argv[1])
