"""Small deployable correction and an explicitly unavailable per-8px-tile fit."""
import sys
import time
import cv2
import numpy as np
from core import HERE,PARENT
sys.path.insert(0,str(PARENT/'competitors'))
from paths import DESIGN,LEVELS,save_json

def unpack(x):
    h,w,_=x.shape
    return x.reshape(h,w,3,2,2).transpose(0,3,1,4,2).reshape(2*h,2*w,3)
def basis(x):
    b=unpack(x[:,:,:12])*255;past=unpack(x[:,:,12:24])*255
    h,w=x.shape[:2]
    raw=x[:,:,24:28].reshape(h,w,2,2).transpose(0,2,1,3).reshape(h*2,w*2)
    raw=np.rint(raw*255).clip(0,255).astype('u1')
    direct=cv2.cvtColor(raw,cv2.COLOR_BayerRGGB2RGB).astype('f4')
    return b,np.stack((direct-b,b-cv2.GaussianBlur(b,(3,3),.8),past-b),axis=-1)

def fit(fold):
    cv2.setNumThreads(1)
    products={l:[np.zeros((3,3),'f8'),np.zeros(3,'f8'),0] for l,_ in LEVELS}
    for m in sorted(DESIGN['folds'][fold]):
        for start in DESIGN['train']:
            path=HERE/'patches'/m/f'{start}.npy'
            while not path.is_file():time.sleep(1)
            bank=np.load(path,mmap_mode='r')
            with np.load(PARENT/'data/train'/m/f'{start}.npz') as ar:
                gt=ar['y'];meta=ar['meta']
            for j in range(len(bank)):
                b,v=basis(bank[j].astype('f4'));a=v[8:-8,8:-8].reshape(-1,3).astype('f8')
                y=(255*gt[j,8:-8,8:-8].astype('f4')-b[8:-8,8:-8]).ravel()
                agg=products[int(meta[j,0])];agg[0]+=a.T@a;agg[1]+=a.T@y;agg[2]+=len(y)
        print(fold,m,'fitted linear basis',flush=True)
    save_json(HERE/f'linear-{fold}.json',{l:dict(beta=np.linalg.solve(q[0]+np.eye(3)*1e-7,q[1]).tolist(),channels=q[2]) for l,q in products.items()})
def predict(x,gt,beta):
    reg=[];oracle=[]
    for feat,target in zip(x,gt):
        base,a=basis(feat)
        rgb=base+a@np.asarray(beta,'f4');reg.append(np.rint(rgb).clip(0,255).astype('u1'))
        nc=27*48
        mat=a.reshape(27,8,48,8,3,3).transpose(0,2,1,3,4,5).reshape(nc,192,3).astype('f8')
        y=(target.astype('f4')-base).reshape(27,8,48,8,3).transpose(0,2,1,3,4).reshape(nc,192)
        at=mat.swapaxes(1,2);cov=at@mat
        coef=np.linalg.pinv(cov,hermitian=True)@(at@y[...,None])
        d=(mat@coef).reshape(27,48,8,8,3).transpose(0,2,1,3,4).reshape(216,384,3)
        oracle.append(np.rint(base+d).clip(0,255).astype('u1'))
    return np.stack(reg),np.stack(oracle)
if __name__=='__main__':fit(sys.argv[1])
