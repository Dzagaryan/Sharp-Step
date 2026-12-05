"""Example selected by route order and training motion threshold, independent of output scores."""
import pickle
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import HERE, CORPUS, load_poses, models, restore, metrics
import json
rows=json.loads((HERE/'test-calibrated.json').read_text())
r=next(r for r in rows if r['rapid'])
c=r['route']; f=r['frame']; p=load_poses(c,True)[0]['oracle'][f]
with np.load(CORPUS/'frames'/f'{c}.npz') as z: raw,sharp=z['blur_20ms'][f],z['target'][f]
nets=models(); output=restore(nets['rapid'],raw,p)
import torch
from experiment import Restorer
blind=Restorer().eval()
blind.load_state_dict(torch.load(HERE/'rapid_blind.pt',weights_only=True))
images=[raw,restore(blind,raw,0*p),output,sharp]
names=['Смазанный кадр','Сеть по RGB','Сеть с траекторией','Резкий эталон']
fig,axes=plt.subplots(2,4,figsize=(13,4.8),layout='constrained')
for j,(img,title) in enumerate(zip(images,names)):
    axes[0,j].imshow(img);axes[0,j].add_patch(plt.Rectangle((120,80),128,72,fill=False,color='orange',lw=.8))
    axes[0,j].set_title(title,fontsize=11)
    axes[1,j].imshow(img[80:152,120:248],interpolation='nearest')
    if j<3:axes[1,j].set_xlabel(f'{metrics(img,sharp)[0]:.2f} дБ, полный кадр')
    for ax in axes[:,j]:ax.set(xticks=[],yticks=[])
fig.suptitle(f'Go2, проезд {c}, кадр {f}, выдержка 20 мс')
fig.savefig(HERE/'comparison.png',dpi=145)
