from pathlib import Path
import sys,pickle,json,hashlib
import numpy as np
from PIL import Image
import cv2
root=Path('/home/robotics/humanoid_ws/projects/SharpStep-sandbox')
exp=root/'runs/trajectory-wiener-cnn-v1'
sys.path.insert(0,str(exp))
from transfer import records
from experiment import models,metrics
from calibrated import apply
dest=Path(__file__).parent
rows=json.loads((exp/'noisy-calibrated.json').read_text())
clip='psf-confirm-01-reverse'
frames=sorted(r['frame'] for r in rows if r['clip']==clip)
assert len(frames)==2
frame=frames[1]
family,cid,idx,changed,raw,sharp,_,sensor,cmd,_,_=next(r for r in records() if r[1:3]==(clip,frame))
model=models()['rapid']
with (exp/'strength.pkl').open('rb') as f: reg=pickle.load(f)['rapid']
panels={'raw':raw, 'cal_sensor':apply(model,reg,raw,sensor,True),'cal_command_sensor':apply(model,reg,raw,cmd,True),'sharp':sharp}
# Select a single detail by gradient energy of the smoothed input alone.
gray=cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY).astype(np.float32)
gray=cv2.GaussianBlur(gray,(5,5),1.35)
dx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3);dy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
energy=dx**2+dy**2
ww,hh=104,64
choices=[(float(energy[y:y+hh,x:x+ww].mean()),x,y) for y in range(8,raw.shape[0]-hh-7,8) for x in range(8,raw.shape[1]-ww-7,8)]
_,x,y=max(choices)
ref=next(q for q in rows if q['clip']==clip and q['frame']==frame)['metrics']
metric={}
for name,img in panels.items():
 Image.fromarray(img).save(dest/(name+'.png'))
 Image.fromarray(img[y:y+hh,x:x+ww]).save(dest/(name+'-crop.png'))
 if name!='sharp':
  ps=metrics(img,sharp)[0]
  assert abs(ref[name][0]-ps)<1e-7,(name,ref[name],ps)
  metric[name]=ps
meta={'family':family,'clip':cid,'frame':idx,'selection':'First numbered family; reverse branch, second registered exposure. Crop maximizes mean squared Sobel gradient of the Gaussian-smoothed input on a fixed grid, before comparing outputs.','crop_xywh':[x,y,ww,hh],'full_psnr_db':metric,'sha256_rgb':{k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in panels.items()}}
(dest/'figure.json').write_text(json.dumps(meta,indent=2))
print(meta,flush=True)
