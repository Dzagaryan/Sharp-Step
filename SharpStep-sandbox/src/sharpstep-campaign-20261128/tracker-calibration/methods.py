"""Independently scored sparse LK and dense inverse search flows on fixed optical references."""
import cv2
import numpy as np
cv2.setNumThreads(1)
LK = dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.002))


def sample(field,points):
    uv=points.reshape(-1,2)
    h,w=field.shape[:2]
    finite=np.isfinite(uv).all(1)
    ok=finite&(uv[:,0]>=0)&(uv[:,0]<w-1)&(uv[:,1]>=0)&(uv[:,1]<h-1)
    safe=np.where(ok[:,None],uv,0)
    x,y=safe.T
    ix,iy=np.floor(x).astype(int),np.floor(y).astype(int)
    dx,dy=(x-ix)[:,None],(y-iy)[:,None]
    val=((1-dx)*(1-dy)*field[iy,ix]+dx*(1-dy)*field[iy,ix+1]+(1-dx)*dy*field[iy+1,ix]+dx*dy*field[iy+1,ix+1])
    return val.astype('f4').reshape(-1,1,2),ok


def track(frames,known,kind):
    q=known[0,:,None].copy()
    valid=np.ones(len(q),bool)
    held=valid.copy()
    cause=np.zeros(len(q),'u1')
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST) if kind=='dis' else None
    error=np.full(len(q),np.nan,'f4')
    for i in range(1,len(frames)):
        if not valid.any():
            break
        a,b=frames[i-1],frames[i]
        if kind=='lk':
            xy,fw,_=cv2.calcOpticalFlowPyrLK(a,b,q,None,**LK)
            back,bw,_=cv2.calcOpticalFlowPyrLK(b,a,xy,None,**LK)
            f=fw[:,0].astype(bool)
            v=bw[:,0].astype(bool)
        else:
            forward=dis.calc(a,b,None)
            reverse=dis.calc(b,a,None)
            d,f=sample(forward,q)
            xy=q+d
            backd,v=sample(reverse,xy)
            back=xy+backd
        repeat=np.linalg.norm(back[:,0]-q[:,0],axis=1)
        cause[valid & ~f]=1
        cause[valid & f & ~v]=2
        cause[valid & f & v & ~(repeat<=2.)]=3
        valid &= f & v & (repeat<=2.)
        error=np.full(len(q),np.nan,'f4')
        error[valid]=np.linalg.norm(xy[:,0]-known[i],axis=1)[valid]
        held &= valid & (error<=1.5)
        q=xy
    return dict(capped_epe=np.where(valid,np.minimum(2.,error*.5),2.),
                held=held,flow_valid=valid,cause=cause)


def aggregate(result,mask=None):
    if mask is None:
        mask=np.ones(len(result['held']),bool)
    valid=result['flow_valid'][mask]
    held=result['held'][mask]
    causes=result['cause'][mask]
    return dict(n=int(mask.sum()),sum_epe=float(result['capped_epe'][mask].sum(dtype='f8')),
                retained=int(held.sum()),forward=int((causes==1).sum()),backward=int((causes==2).sum()),
                cycle=int((causes==3).sum()),drift=int((valid&~held).sum()))


def high_band(img):
    h,w=img.shape
    win=np.hanning(h)[:,None]*np.hanning(w)[None,:]
    a=(img-np.sum(win*img)/win.sum())*win
    fft=np.abs(np.fft.fft2(a))**2
    freq=np.hypot(np.fft.fftfreq(h)[:,None],np.fft.fftfreq(w))
    return float(fft[freq>.25].sum()/max(fft.sum(),1e-20))
