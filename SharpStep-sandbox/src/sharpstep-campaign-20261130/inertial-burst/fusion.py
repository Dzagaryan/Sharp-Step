"""POST-only four-exposure registration. Image inputs remain unmapped sensor values."""
import time
import cv2,numpy as np
from controller import integrated
from render import W,H,FOCAL,CAM
FRA=np.stack(np.meshgrid(np.arange(W),np.arange(H)),axis=-1).astype(np.float32)
RAYS=np.dstack((np.ones((H,W)),-(FRA[:,:,0]-(W-1)/2)/FOCAL,-(FRA[:,:,1]-(H-1)/2)/FOCAL))
IDENT=[FRA]*4
def interp(im,xy):
    return cv2.remap(im,xy[:,:,0],xy[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def valid(xy):
    return (xy[:,:,0]>=0)&(xy[:,:,0]<=W-1)&(xy[:,:,1]>=0)&(xy[:,:,1]<=H-1)
def from_rot(r):
    h=(CAM@r@np.linalg.inv(CAM));return cv2.perspectiveTransform(FRA,h)
def measured(ts,w,center,sign=1):
    assert ts[-1]<=center+.01+1e-12
    ans=[]
    for j in range(4):
        t=center+(j-1.5)*.005
        if t<center:rc=integrated(t,center,ts,w*sign)
        else:rc=integrated(center,t,ts,w*sign).inv()
        ans.append(from_rot(rc.as_matrix()))
    return ans
def gray(im):
    x=cv2.cvtColor(im.astype(np.float32),cv2.COLOR_RGB2GRAY)
    return (cv2.GaussianBlur(x,(3,3),.65)*255).clip(0,255).astype(np.uint8)
def warp_mid(imgs,kind):
    g=[gray(im) for im in imgs];source=g[1]
    flows=[]
    for j in (0,1,2,3):
        if j==1:d=np.zeros_like(FRA)
        elif kind=='ecc':
            M=np.eye(2,3,dtype=np.float32)
            try:
                cv2.findTransformECC(source,g[j],M,cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,15,1e-4),None,5)
                d=cv2.transform(FRA,M)-FRA
            except cv2.error:d=np.zeros_like(FRA)
        else:
            dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM if kind=='medium' else cv2.DISOPTICAL_FLOW_PRESET_FAST)
            d=dis.calc(source,g[j],None)
        flows.append(d)
    # From a virtual mid-time pixel to the 2nd (earlier middle) exposure.
    pre=FRA.copy()
    for _ in range(3):pre=FRA-.5*interp(flows[2],pre)
    return [pre+interp(f,pre) for f in flows]
def combine(im,maps,masks=None):
    total=np.zeros_like(im[0]);den=np.zeros((H,W),np.float32)
    for i,(src,xy) in enumerate(zip(im,maps)):
        keep=valid(xy)
        if masks is not None:keep=keep&masks[i]
        total+=interp(src,xy)*keep[:,:,None];den+=keep
    out=np.where(den[:,:,None]>0,total/np.maximum(den[:,:,None],1),im[1])
    return out,float((den==4).mean()),float((den>0).mean())
def fusion(method,imgs,t,w,c,oracle):
    if method=='stack':return combine(imgs,IDENT)
    if method=='oracle':return combine(imgs,*oracle)
    if method=='wrong':return combine(imgs,measured(t,w,c,-1))
    use=method.startswith('imu')
    maps=measured(t,w,c) if use else IDENT
    if method=='imu':return combine(imgs,maps)
    kind=method.split('-')[-1]
    prep=[interp(im,z) for im,z in zip(imgs,maps)] if use else imgs
    flow=warp_mid(prep,kind)
    if use:
        # Keep validity in the intermediate grid and the original source grid.
        final=[f+interp(m-FRA,f) for f,m in zip(flow,maps)]
        return combine(imgs,final,[valid(f) for f in flow])
    return combine(imgs,flow)
DENOISE=('none','g06','g09','g12','bilat')
def finish(im,tag,dose):
    if tag=='none':return im.clip(0,1)
    if tag=='bilat':
        out=cv2.bilateralFilter(im,5,1.35*np.sqrt(.4/dose+9/dose**2),1.25)
    else:out=cv2.GaussianBlur(im,(0,0),{'g06':.6,'g09':.9,'g12':1.2}[tag])
    return out.clip(0,1)
