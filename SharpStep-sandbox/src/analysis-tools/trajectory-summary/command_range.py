from pathlib import Path
import numpy as np,json,sys
D=Path.cwd();sys.path.insert(0,str(D))
from metrics import bootstrap
grid=json.load(open('rates/grid.json'));f=np.array([int(k[:2]) for k in np.load('rates/ids-20.npz')['route']]);G={};extra={}
def ci(v):
 m=v.mean();lo,hi=np.percentile(bootstrap(len(v))@v,[2.5,97.5]);return dict(mean=m,lo=lo,hi=hi)
for j,s in enumerate(grid):
 if s['tag']!='grid' or s['phase']!=0:continue
 with np.load(f'rates/{j:03}.npz') as z:
  m=z['mse'][list(z['models']).index('plan-film'),:,:,2].astype(float)
 a=np.stack([m[:,f==v].mean(1)**.5 for v in np.unique(f)])
 G[s['exp'],s['imu'],s['cmd']]=a[:,0]-a[:,1]
E=(10,20,30,40);I=(2,4,5,8,16,20,30,40,50);C=(0,5,10,20,40,50)
for c in C:
 extra[f'avg_{c}']=ci(np.mean([G[e,t,c] for e in E for t in I],axis=0))
for c in (0,5,10,20,40):
 d=np.mean([G[e,t,50]-G[e,t,c] for e in E for t in I],axis=0)
 extra[f'avg50minus{c}']=ci(d)
for t in (5,40):
 for c in C:extra[f'g_{t}_{c}']=ci(G[20,t,c])
 extra[f'fixed50minus5_{t}']=ci(G[20,t,50]-G[20,t,5])
 extra[f'fixed50minusNative_{t}']=ci(G[20,t,50]-G[20,t,0])
for k,r in extra.items():print(k,*[round(x,5) for x in r.values()])
(Path(__file__).parent/'command.json').write_text(json.dumps(extra))
