import cv2
import numpy as np
from modules import HERE,POSE,data
from functools import lru_cache

@lru_cache(maxsize=2)
def ride_info(ride):
    d,blocks,_=data.load(ride);rig=data.calibration(d,ride)
    ox,oy=(rig['size'][0]-384)//2,(rig['size'][1]-216)//2
    tr=np.array([[1,0,-ox],[0,1,-oy],[0,0,1.]])
    nr={**rig,'K':[tr@v for v in rig['K']],'P':[tr@v for v in rig['P']],'size':(384,216)}
    return d,blocks,rig,nr,(ox,oy)

def nearest(t,query):
    i=np.searchsorted(t,query).clip(1,len(t)-1)
    return np.where(abs(t[i]-query)<abs(t[i-1]-query),i,i-1)

def windows(ride):
    d,blocks,*_=ride_info(ride)
    for b,block in enumerate(blocks):
        with np.load(POSE/'frames'/f'{ride}-left-{b}.npz') as old:
            ids=old['frame_id'].reshape(6,12)
        for k,ii in enumerate(ids):
            yield b,k,ii
        ii=nearest(d['left_t'],d['left_t'][0]+block.start_s+(450+np.arange(37))/30)
        yield b,6,ii

def read(path,indices,rig,ch,crop):
    first=int(indices[0]);last=int(indices[-1]);wanted=set(map(int,indices))
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert cap.isOpened() and cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    out=[]
    for i in range(first,last+1):
        if i in wanted:
            ok,im=cap.read();assert ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==i+1
            sm=cv2.resize(im,rig['size'],interpolation=cv2.INTER_AREA)
            img=cv2.remap(sm,*rig['maps'][ch],cv2.INTER_LINEAR)
            x,y=crop
            out.append(cv2.cvtColor(img[y:y+216,x:x+384],cv2.COLOR_BGR2RGB))
        else:
            assert cap.grab()
    cap.release()
    assert len(out)==len(indices)
    return np.stack(out)

def grab(ride,b,k,ii):
    path=HERE/'frames'/ride/f'{b}-{k}.npz'
    d,blocks,rig,small,crop=ride_info(ride)
    if not path.exists():
        lt,rt=d['left_t'],d['right_t']
        l=np.r_[nearest(lt,lt[ii[0]]-np.arange(3,0,-1)/30),ii]
        r=nearest(rt,lt[l[:4]])
        assert np.max(np.abs(lt[l[:4]]-rt[r]))<.002
        base=data.CACHE/('short' if ride=='calibration' else 'long')
        L=read(base/'img_left.mp4',l,rig,0,crop);R=read(base/'img_right.mp4',r,rig,1,crop)
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.with_suffix('.part').open('wb') as f:np.savez_compressed(f,L=L,R=R,l=l,r=r)
        path.with_suffix('.part').replace(path)
    with np.load(path) as z:return z['L'],z['R'],d['left_t'][z['l']],d['right_t'][z['r']]
