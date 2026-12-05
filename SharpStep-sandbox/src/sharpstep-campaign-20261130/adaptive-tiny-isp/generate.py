"""Generate registered paired materials at real native robot poses, keeping evaluator masks separate."""
from shared import *
import sys,os,cv2,functools
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial.transform import Rotation,Slerp
sys.path.insert(0,str(BASE/'closed-loop-cfa'))
import check_camera as prior
cam=prior.cam
SAREAS=(38,98)
def mosaic(x):
    v=x[:,:,0].copy();v[::2,1::2]=x[::2,1::2,1];v[1::2,::2]=x[1::2,::2,1];v[1::2,1::2]=x[1::2,1::2,2];return v
def painted(tex,seed):
    rng=np.random.default_rng(seed);h,w=tex.shape[:2];cols=rng.uniform(.035,.94,size=(4,4,3)).astype('f4')
    yy,xx=np.mgrid[:h,:w];angle=rng.uniform(-.6,.6)
    u=xx*np.cos(angle)+yy*np.sin(angle);v=yy*np.cos(angle)-xx*np.sin(angle)
    color=cols[((u//rng.uniform(3.2,9.)).astype(int))%4,((v//rng.uniform(4.5,12.)).astype(int))%4]
    tile=((xx+rng.integers(30))//37+(yy+rng.integers(30))//29)%2==0
    return np.ascontiguousarray(np.where(tile[:,:,None],color,tex),dtype='f4'),tile.astype('u1')
def ledger(scene,pt,r,t):
    b=scene.base.params[0].copy();b[:,2]-=pt
    f=scene.fg.copy();f[:,2]+=scene.offset(t)*scene.r[:,1]-pt
    ph=scene.project@r.T
    flag=np.zeros((216,384),'u1')
    fg=np.full(scene.base.textures[1].shape[:2],1,'u1')
    cv2.warpPerspective(fg,ph@f,(384,216),dst=flag,flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_TRANSPARENT)
    mark=np.zeros_like(fg);mark[20:36,30:46]=2
    pr=cv2.warpPerspective(mark,ph@f,(384,216),flags=cv2.INTER_NEAREST)
    flag[pr==2]=2
    return flag
def alt_texture(shape,tag,seed):
    from skimage import data
    rng=np.random.default_rng(seed);v=cv2.imread(str(Path(data.data_dir)/tag),cv2.IMREAD_COLOR)[:,:,::-1]
    h,w=shape[:2];y=int(rng.integers(0,v.shape[0]-h+1));x=int(rng.integers(0,v.shape[1]-w+1))
    return np.ascontiguousarray(.03+.9*v[y:y+h,x:x+w]/255,dtype='f4')
def prepare(args):
    stage,i,core=args;os.sched_setaffinity(0,{core});cv2.setNumThreads(1)
    key=ident(i);out=D/'data'/stage/key;out.mkdir(parents=True,exist_ok=True)
    if (out/'done.json').exists():return
    if stage=='test':
        spec=read(D/'test/design.json')['clips'][i-1];seed=spec['scene_seed'];src=D/'test/runs'/spec['clip_id']/'physics/trajectory.npz'
        starts=(8,30)
    else:
        spec=read(SRC/'design.json')['clips'][i-1];seed=spec['scene_seed'];src=SRC/'motion'/(key+'.npz');starts=SAREAS
    with np.load(src) as z:
        tt=z['time_s'];p=z['camera_position_m'].reshape(-1,3);q=z['camera_orientation_wxyz'].reshape(-1,4)
    rot=Rotation.from_quat(q[:,[1,2,3,0]]);poses=Slerp(tt,rot)
    def xyz(ts):return np.stack([np.interp(ts,tt,v) for v in p.T],axis=-1)
    if stage=='test':
        from standard import camera,standard
        engine=camera(key,seed,tt,p,q)
    for wi,start in enumerate(starts):
        if stage!='test':
            with np.load(SRC/'images'/key/f'{start}.npz') as ar:
                idx=np.array([-12,-7,-1]);std_gt=ar['sharp'][idx];std_raw=ar['raw_50_20'][idx];ct=ar['centers'][idx]
        else:ct=(start+np.array([0,5,11])+.5)/30
        rng=np.random.default_rng([seed,wi,3942]);ts0=max(float(tt[0]),ct[0]-.020);pos=xyz(ts0);ori=poses(ts0).as_matrix()
        spec2=dict(seed=seed,scene_seed=seed+wi,depth=rng.uniform(.78,1.05),phase=rng.uniform(-3.1,3.1),target_amplitude=rng.uniform(.05,.08),
                   frequency=rng.uniform(.68,1.04),bearing=rng.uniform(-.1,.1),contrast=.37)
        scenes={}
        for label in ('photo','mixed'):
            s=cam.Stage(prior.base.scene,pos.copy(),ori.copy(),spec2)
            if stage=='test' and i%2==0:
                s.base.textures[0]=alt_texture(s.base.textures[0].shape,'chelsea.png' if i%4==0 else 'astronaut.png',seed)
                fg=alt_texture(s.base.textures[1].shape,'rocket.jpg' if i%4==0 else 'brick.png',seed+wi)
                fg[20:36,30:46]=prior.base.scene.Stage(pos,ori,seed+wi).textures[1][20:36,30:46]
                s.base.textures[1]=np.ascontiguousarray(.27+(fg-.36)*.37,dtype='f4')
            if label=='mixed':
                s.base.textures=[painted(s.base.textures[j],seed+101+j)[0] for j in range(2)]
            scenes[label]=s
        for j,t in enumerate(ct):
            fid=3*wi+j;pt=xyz(t);r=poses(t).as_matrix()
            if stage!='test':
                norm=mosaic(std_raw[j]);raw=(128+np.rint(norm.astype('f4')*3840/255)).astype('u2');sharp=std_gt[j]
            else:raw,sharp=standard(engine,float(t),seed,fid)
            np.savez(out/f'normal-{fid}.npz',raw=raw,sharp=sharp)
            qt=t+(np.arange(48)+.5-24)*.020/48;pp=xyz(qt);rr=poses(qt).as_matrix()
            for group,s in scenes.items():
                avg=np.zeros((216,384,3),'f4')
                for dt,point,orientation in zip(qt,pp,rr):avg+=s.draw(dt-ts0,point,orientation)
                avg/=48;sharp=np.rint(s.draw(t-ts0,pt,r)*255).clip(0,255).astype('u1')
                raw=unpack(cam.sensor(avg,seed,fid));mask=ledger(s,pt,r,t-ts0)
                np.savez(out/f'{group}-{fid}.npz',raw=raw,sharp=sharp,area=mask)
    write(out/'done.json',dict(stage=stage,i=i,frames=18,seed=seed));print(stage,i,flush=True)
if __name__=='__main__':
    stage=sys.argv[1];cores=[int(c) for c in sys.argv[2:]]
    cases=range(1,25) if stage=='test' else range(1,46)
    with ProcessPoolExecutor(len(cores)) as pool:
        list(pool.map(prepare,[(stage if stage=='test' else split(k),k,cores[j%len(cores)]) for j,k in enumerate(cases)]))
