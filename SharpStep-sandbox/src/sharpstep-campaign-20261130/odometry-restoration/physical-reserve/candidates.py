from pathlib import Path
import sys,time
P=Path(__file__).resolve().parent
OLD=P.parent/'physical-transfer';sys.path.insert(0,str(OLD))
import physical_io as io
import physical_model as pm
from physical_prior import Sensor
import geometry_estimator as ge
from concurrent.futures import ProcessPoolExecutor
import numpy as np,cv2,torch
def shape(h,w):
    y,x=np.indices((h,w),dtype='f4');grid=np.stack((x,y),axis=2)
    def inside(m):return (m[...,0]>=0)&(m[...,0]<=w-1)&(m[...,1]>=0)&(m[...,1]<=h-1)
    modules=[pm.__dict__,pm.produce.__globals__,pm.dis.__globals__,pm.normalized.__globals__]
    for v in modules:
        if 'GRID' in v:v['GRID']=grid
        if 'inside' in v:v['inside']=inside
    ge.YY=y;ge.XX=x;ge.XY=np.stack(((x-w/2)/(w/2),(y-h/2)/(h/2),np.ones_like(x)),axis=2)
class Camera(pm.Camera):
    def __init__(self,k,fb):
        super().__init__(k,fb)
        self.width=pm.GRID.shape[1];m=16*((self.width-1)//16)
        self.d64=min(m,16*int(np.ceil(64*self.scale/16)));self.d96=min(m,16*int(np.ceil(96*self.scale/16)))
    def stereo(self,L,R,advanced=True,clean=False):
        a,b=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in (L,R)]
        d,valid=pm.sg(a,b,self.d96 if advanced else self.d64,padded=advanced)
        if not advanced:return np.where(valid,self.fb/np.maximum(d,1.),4.).astype('f4'),valid
        e,ok=pm.sg(cv2.flip(b,1),cv2.flip(a,1),self.d96);e=cv2.flip(e,1);ok=cv2.flip(ok.astype('u1'),1).astype(bool)
        xx=np.rint(pm.GRID[...,0]-d).astype(int).clip(0,self.width-1);yy=np.arange(a.shape[0])[:,None]
        mask=valid&ok[yy,xx]&(abs(e[yy,xx]-d)<1.3)
        if clean:return np.where(mask,self.fb/np.maximum(d,1.),np.nan).astype('f4'),mask
        fill,conf=ge.plane_complete(d/self.scale,mask,a)
        return 27.6/fill,conf,mask
def form(L,R,ts,d,rig,cam,prior,bank,sd):
    raw=pm.noisy(L,sd);rhs=pm.noisy(R,sd+987651);ph=pm.photo(raw,200,8);pr=pm.photo(rhs,200,8)
    gray=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in ph];sen=Sensor(d,rig,ts,prior);pose=sen.query(ts)
    _,r0=sen.query(ts-.008);_,r1=pose
    guide=np.stack([np.rint(np.clip(128+12*(cam.transform(a.T@b,[0,0,0],4.)-pm.GRID),0,255)).astype('u1') for a,b in zip(r0,r1)])
    base=np.stack([cam.stereo(a,b,False)[0] for a,b in zip(ph,pr)])
    dep,confidence,valid=map(np.stack,zip(*(cam.stereo(a,b) for a,b in zip(ph,pr))))
    fit=cam.refine(gray,dep,confidence,pose);arr=[]
    for arm in ['g','s','z']:
        def coordinates(j,k):
            m=(cam.map(pose,j,k,4.,True) if arm=='g' else cam.map(pose,j,k,base[j]) if arm=='s' else cam.map(fit,j,k,dep[j]))
            return pm.dis(gray[j],gray[k],m)
        history=np.array(pm.produce(ph,200,coordinates)[0]);x=np.concatenate((raw,np.array(ph),history,guide),axis=3)
        arr.append(pm.nn.output(bank,x,200,8)['motion'])
    return np.stack(arr),np.stack((np.clip(32/dep,0,255),confidence*255,valid*255),axis=-1).astype('u1')
def output(w,view,ride,d,rig,bank,prior):
    key=f"{w['block']}-{w['window']}";out=P/'cache'/ride/view/(key+'.npz')
    if out.exists():return
    with np.load(OLD/'observations'/ride/(key+'.npz')) as z:
        L=z['L'];R=z['R'];ts=z['lt']
    if view=='central':k,fb,sl=io.crop_rig(rig,'central');L=L[:,sl[0],sl[1]];R=R[:,sl[0],sl[1]]
    else:k,fb=rig['K'],rig['fB']
    shape(*L.shape[1:3]);cam=Camera(k,fb)
    data={};s=414224+w['block']*11939+w['window']*1217+(0 if ride=='short' else 1852346)
    for rep in (0,1):
        a,feat=form(L,R,ts,d,rig,cam,prior,bank,s+rep*189751);data[f'p{rep}']=a;data[f'f{rep}']=feat
        if view=='central':
            old=io.read(OLD/'scores'/ride/(key+f'-central-{rep}.json'))['methods']
            for j,m in enumerate(['g','s','zt_dis']):
                mse=np.mean((a[j].astype('f4')-L)**2,axis=(1,2,3))
                assert abs((10*np.log10(255**2/mse)).mean()-old[m]['rgb']['all']['db'])<.002
    # Evaluator-only. Photometric support requires a separate actually recorded right image.
    zs=[];good=[]
    for a,b in zip(L,R):
        dep,lr=cam.stereo(a,b,True,True)
        disp=fb/np.where(lr,dep,4.)
        m=pm.GRID.copy();m[...,0]-=disp
        bw=pm.warp(cv2.cvtColor(b,cv2.COLOR_RGB2GRAY),m)
        ad=abs(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype('f4')-bw)
        ok=lr&(cv2.blur(ad,(3,3))<=12)
        zs.append(np.rint(np.clip(np.nan_to_num(100/dep),0,65535)).astype('u2'));good.append(ok)
    data.update(proxy=L,clean_inverse100=np.stack(zs),right_visible=np.stack(good))
    out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp.npz');np.savez(tmp,**data);tmp.replace(out)
def lane(i):
    io.bind(i);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    prior=io.read(OLD/'prior.json');bank=pm.nn.weights(841135,['motion']);schedule=io.read(OLD/'design.json')
    for view in ('central','full'):
        for ride in ('short','long'):
            d,rig=io.info(ride)
            for w in schedule[ride][i::4]:
                output(w,view,ride,d,rig,bank,prior);print(view,ride,w['block'],w['window'],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
