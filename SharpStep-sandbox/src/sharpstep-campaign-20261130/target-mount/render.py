"""Full pinhole cameras observing two textured physical planes, linear irradiance."""
from pathlib import Path
import cv2,numpy as np
from skimage import data
from functools import lru_cache
from scipy.spatial.transform import Rotation
from experiment import *
cv2.setNumThreads(1)
W,H=192,108
CAM=np.array([[95.5,-FOCAL,0],[53.5,0,-FOCAL],[1,0,0]])
def image(n):
    x=cv2.imread(str(Path(data.data_dir)/n),cv2.IMREAD_COLOR)
    assert x is not None
    return cv2.cvtColor(x,cv2.COLOR_BGR2RGB).astype(np.float32)/255
@lru_cache(None)
def images():
    return image('motorcycle_left.png'),image('coffee.png')
class Stage:
    def __init__(self,pos,ori,seed):
        a,b=images();rng=np.random.default_rng(seed)
        xx=int(rng.integers(10,b.shape[1]-280));yy=int(rng.integers(10,b.shape[0]-200))
        bg=b[yy:yy+186,xx:xx+260].copy()
        xx=int(rng.integers(10,a.shape[1]-90));yy=int(rng.integers(10,a.shape[0]-66))
        fg=a[yy:yy+56,xx:xx+76].copy()
        # A fixed object detail with edges going through the designated center.
        fg[23:32,35:43]=[.82,.16,.065];fg[26:29,33:45]=[.045,.76,.73];fg[21:34,38:40]=[.89,.83,.68]
        self.textures=[np.ascontiguousarray(.03+.9*z,dtype=np.float32) for z in (bg,fg)]
        self.pos=pos;self.r=ori;self.params=[]
        for tex,depth in zip(self.textures,(3.,1.)):
            h,w=tex.shape[:2];cx=(w-1)/2;cy=(h-1)/2
            # Map texture pixels to world points on each finite frontal plane.
            mat=np.stack((-depth/FOCAL*ori[:,1],-depth/FOCAL*ori[:,2],
                    pos+depth*(ori[:,0]+cx/FOCAL*ori[:,1]+cy/FOCAL*ori[:,2])),axis=1)
            self.params.append(mat)
    def homography(self,p,r,i):
        m=self.params[i].copy();m[:,2]-=p
        return CAM@r.T@m
    def draw(self,p,r):
        b=cv2.warpPerspective(self.textures[0],self.homography(p,r,0),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        cv2.warpPerspective(self.textures[1],self.homography(p,r,1),(W,H),dst=b,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_TRANSPARENT)
        return b
    def coordinates(self,p,r):
        yy,xx=np.mgrid[-11.5:12.5,-11.5:12.5];uv=np.stack((xx+37.5,yy+27.5),-1)
        return cv2.perspectiveTransform(uv.reshape(1,-1,2),self.homography(p,r,1)).reshape(24,24,2).astype(np.float32)
    def observation(self,c,t,q,centers,exposure):
        times=centers[:,None]+(np.arange(48)+.5-24)*exposure/48
        p,r=c.native(times);pc,rc=c.native(centers)
        if q is not None:
            r=r@mount_matrix(times,t,q);rc=rc@mount_matrix(centers,t,q)
        imgs=[];ref=[];coord=[]
        for i in range(len(p)):
            avg=np.zeros((H,W,3),np.float64)
            for pp,rr in zip(p[i],r[i]):avg+=self.draw(pp,rr)
            imgs.append((avg/48).astype(np.float32));ref.append(self.draw(pc[i],rc[i]));coord.append(self.coordinates(pc[i],rc[i]))
        return np.array(imgs),np.array(ref),np.array(coord)
def measure(img,target,xy,dose,rng):
    # Point estimates in a 24×24 object-anchored patch use nearest native pixels
    # to avoid spatial resampling/enlarging SNR for the noise-aware comparison.
    coords=np.round(xy).astype(int);valid=(coords[...,0]>=0)&(coords[...,0]<W)&(coords[...,1]>=0)&(coords[...,1]<H)
    jj,ii=coords[...,1][valid],coords[...,0][valid]
    shot=rng.poisson(dose*img);read_noise=rng.normal(0,3,size=img.shape)
    noisy=np.clip(np.rint(shot+read_noise),0,4095)/dose
    out=[]
    for area,valid1,valid2 in [('full',slice(None),slice(None)),('target',jj,ii)]:
        if area=='target' and not valid.any():
            out.append(dict(area=area,valid=0.,clean=None,expected=None,noisy=None))
            continue
        expected=(img-target)**2+img/dose+9/dose**2
        a=img[valid1,valid2]-target[valid1,valid2];b=noisy[valid1,valid2]-target[valid1,valid2]
        out.append(dict(area=area,valid=float(valid.mean()) if area=='target' else 1.,
                    clean=float(-10*np.log10(max(np.mean(a*a),1e-14))),expected=float(-10*np.log10(expected[valid1,valid2].mean())),
                    noisy=float(-10*np.log10(np.mean(b*b)))))
    return out
def camera_run(lane,n,split):
    use=DEV if split=='dev' else HOLD
    if split=='test':assert read(HERE/'live-gate.json')['pass']
    for k,(sp,peers) in enumerate(cases(use)):
        if k%n!=lane:continue
        dst=HERE/('rgb-'+split)/f"{sp['clip_id']}.json"
        if dst.exists():continue
        ap=HERE/('angles-'+split)/(sp['clip_id']+'.npz')
        while not ap.exists():time.sleep(.4)
        c=Case(use,sp,peers);z=np.load(ap);stage=Stage(z['p0'],z['r0'],sp['scene_seed']);rows=[];ex={}
        for tag in ('fixed','gyro','mean','correct','oracle'):
            img,ref,uv=stage.observation(c,z['t'],z[tag],z['centers'][2:],.020)
            for i,(b,r,xx) in enumerate(zip(img,ref,uv)):
                for vv in measure(b,r,xx,200,np.random.default_rng(sp['scene_seed']+1009*i)):
                    rows.append(dict(label=tag,frame=i,**vv))
            if k==0:ex[tag]=np.concatenate([ref[0],img[0]],axis=1)
        write(dst,dict(family=sp['family'],clip=sp['clip_id'],rows=rows))
        if k==0:
            cv2.imwrite(str(HERE/(split+'-captures.png')),cv2.cvtColor((np.concatenate(list(ex.values()))*255).round().astype(np.uint8),cv2.COLOR_RGB2BGR))
        print(sp['clip_id'],flush=True)
if __name__=='__main__':camera_run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
