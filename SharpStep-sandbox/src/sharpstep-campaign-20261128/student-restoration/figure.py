from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from shared import *
from inference import restore,load

def make():
    torch.set_num_threads(2)
    c='45';i=97;j=list(IDS).index(i)
    with np.load(AREA/'frames'/f'{c}.npz') as z,np.load(HERE/'cache'/f'{c}.npz') as a:
        ref=z['sharp'][j];img=z['noisy'][j];base=a['photon'][j];pub=a['teacher'][j];g=a['gyro'][j]
    names=['Sharp reference','Noisy exposure','Photon','DeepGyro (teacher)','RGB student','Distilled gyro student']
    imgs=[ref,img,base,pub,restore(load(HERE/'models'/'71103-rgb.pt'),img),restore(load(HERE/'models'/'71103-distilled.pt'),img,g)]
    fig,axs=plt.subplots(2,3,figsize=(8.4,4.7),dpi=170,layout='constrained')
    for ax,name,x in zip(axs.flat,names,imgs):
        mse=np.square(x.astype('f8')-ref).mean()
        metric=f'  {10*np.log10(255**2/mse):.2f} dB' if mse else ''
        ax.imshow(x[60:156,128:256],interpolation='nearest');ax.set_title(name+metric,fontsize=9)
        ax.axis('off')
    fig.suptitle('Matched center crops, old VAL route 45, frame 97\nPSNR is computed on each complete 384 × 216 image',fontsize=11)
    fig.savefig(HERE/'common-crop.png');plt.close(fig)
if __name__=='__main__':make()
