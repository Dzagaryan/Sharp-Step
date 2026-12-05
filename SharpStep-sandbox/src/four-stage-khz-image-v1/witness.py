"""Reconstruct the first scheduled native motion at 30 FPS with A and no-wait B."""
import cv2
import numpy as np
from evaluate import HERE, RUNS, inputs, schedules, rectify, restore

case='khz-01-L'
folder=HERE/'images'/case
with np.load(RUNS/'north-star-native-khz-dev-v1/cases'/case/'physics/trajectory.npz') as data:
    sets=schedules(inputs(data))
raw={m:np.load(folder/f'raw{m}.npy',mmap_mode='r') for m in (8,20)}
sharp=np.load(folder/'sharp.npy',mmap_mode='r')
writer=cv2.VideoWriter(str(HERE/'witness.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(768,484))
if not writer.isOpened():raise RuntimeError('video codec unavailable')
try:
    for i in range(84):
        panels=[]
        for k in ('adaptive/A','adaptive/B-200-200-200-0-0'):
            expo,pred,*_=sets[k];ms=int(expo[i])
            im=raw[ms][i]
            geo,dx,dy=rectify(im,pred[i])
            full=restore(geo,dx,dy,ms)
            if k=='adaptive/A':
                panels.extend([('A input / %d ms'%ms,im),('Sharp reference',sharp[i])])
            panels.append(('A full / %d ms'%ms if k=='adaptive/A' else 'B available sensors / %d ms'%ms,full))
        canvas=np.zeros((484,768,3),np.uint8)
        for j,(label,img) in enumerate(panels):
            y,x=divmod(j,2);y*=242;x*=384
            canvas[y+26:y+242,x:x+384]=cv2.cvtColor(img,cv2.COLOR_RGB2BGR)
            cv2.putText(canvas,label,(x+7,y+19),cv2.FONT_HERSHEY_SIMPLEX,.54,(245,245,245),1,cv2.LINE_AA)
        writer.write(canvas)
finally:
    writer.release()
