"""Photometric specimens selected by route order and logged shutter choice alone."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent
case='turn-01-keep'
record=json.loads((H/'scores'/(case+'.json')).read_text())
f=next(i for i in record['changed_ids'] if 48<=i<60)
choice=record['source'][f]
bank=H/'images'/case
def pic(name):return np.load(bank/(name+'.npy'),mmap_mode='r')[f]
fig,axes=plt.subplots(3,4,figsize=(13.2,6.7),layout='constrained')
rows=[[('RAW, '+str(ms)+' мс','raw'+str(ms)) for ms in (2,8,10,20)],
      [('Photon, '+str(ms)+' мс','photon'+str(ms)) for ms in (2,8,10,20)],
      [('Резкий эталон','sharp'),('Сенсоры S, '+str(choice['ms_S'])+' мс','photon'+str(choice['ms_S'])),
       ('Сенсоры + пакет P, '+str(choice['ms_P'])+' мс','photon'+str(choice['ms_P']))]]
for k,ax in enumerate(axes.ravel()):
    row,col=divmod(k,4)
    ax.set_axis_off()
    if col>=len(rows[row]):continue
    title,name=rows[row][col]
    ax.imshow(pic(name),interpolation='nearest')
    ax.set_title(title,fontsize=10)
fig.suptitle(f'Быстрый поворот Go2 · ровный пол, сохранение поворота · кадр {f}, центр {(f+.5)/30:.3f} с',fontsize=14)
fig.savefig(H/'physical-frame.png',dpi=135)
plt.close(fig)
