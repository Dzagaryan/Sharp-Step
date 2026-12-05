import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
import numpy as np
from rigstudy import HERE,K,initialize
from frontend import grid,track

def main():
    with np.load(HERE/'observations/opened/0023/98.npz') as z:
        frames=z['20-motion'];right=z['20-motion_right'][0]
    orb=initialize(frames[0],right);balanced=grid(frames[0],right,orb)
    fig,axs=plt.subplots(1,2,figsize=(10,3.85))
    for ax,seed,name in zip(axs,(orb,balanced),('Исходная стереоинициализация ORB','ORB и распределённые углы со стереопроверкой')):
        x,u=seed;history,_=track(frames,u,'lk');p,ok=history[-1];p=p[ok];x=x[ok]
        cv2.setRNGSeed(7123)
        valid,r,t,idx=cv2.solvePnPRansac(x,p.astype('f8'),K,None,iterationsCount=150,reprojectionError=2.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
        assert valid;sel=p[idx.ravel()]
        count=len(np.unique(np.floor(sel/[128,72]).astype(int).clip(0,2),axis=0))
        ax.imshow(frames[-1],cmap='gray',vmin=0,vmax=255)
        ax.scatter(sel[:,0],sel[:,1],s=10,linewidth=.45,facecolor='none',edgecolor='#ffbc35')
        for xx in (127.5,255.5):ax.axvline(xx,ls='--',lw=.7,color='white',alpha=.8)
        for yy in (71.5,143.5):ax.axhline(yy,ls='--',lw=.7,color='white',alpha=.8)
        ax.set_title(f'{name}\nЧисло инлайеров {len(sel)} · покрытие {count}/9',fontsize=10)
        ax.set_xlim(-.5,383.5);ax.set_ylim(215.5,-.5);ax.axis('off')
    fig.text(.5,.025,'Окно 0023/98 из прежней серии, последний действительный кадр в одинаковой обработке GS20 motion',ha='center',fontsize=9)
    fig.subplots_adjust(top=.83,bottom=.15,left=.012,right=.988,wspace=.04);fig.savefig(HERE/'coverage.png',dpi=175)
if __name__=='__main__':main()
