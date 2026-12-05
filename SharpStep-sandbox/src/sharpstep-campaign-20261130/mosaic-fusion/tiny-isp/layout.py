from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
BASE=D.parents[1];SRC=BASE/'causal-frame-fusion/independent'
LEVELS=((50,20),(1000,8))
CASES=[f'{i:04d}' for i in range(1,46) if (i-1)%4!=0]
VARIANTS=['bilinear','mhc','wiener','reg3','reg3edge','reg5','reg5edge']
def cell(a):
    return a.reshape(a.shape[0]//2,2,a.shape[1]//2,2).transpose(0,2,1,3).reshape(a.shape[0]//2,a.shape[1]//2,4)
def labels(c):
    v=c.astype('i4').sum(2)
    p=np.pad(v,1,mode='edge');dx=p[1:-1,2:]-p[1:-1,:-2];dy=p[2:,1:-1]-p[:-2,1:-1]
    ax,ay=np.abs(dx),np.abs(dy)
    orient=np.where(ay*2<ax,1,np.where(ax*2<ay,2,np.where(dx*dy>=0,3,4)))
    # c is the normalized linear measurement represented in eighth-bit intensity units.
    band=np.where(v<4*64,0,np.where(v<4*150,1,2))
    texture=np.where(ax+ay<84,0,orient)
    return band,band*5+texture
