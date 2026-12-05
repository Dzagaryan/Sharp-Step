import json,sys
from pathlib import Path
import cv2,numpy as np
R=Path(__file__).resolve().parent;S=R.parent;W=S.parent;C=S/'go2-gs-corpus-v1'
sys.path[:0]=[str(S/'north-star-gs20-five-pose-dev-v1'),str(W/'control_gs'),str(W/'restoration'),str(W)]
from decoder import motion_basis
from paired_benchmark import CameraTrack
from evaluate_feature_tracks import reference_tracks,follow_tracks
D=json.loads((R/'design.json').read_text())
cv2.setNumThreads(1)
def chip(im,xy):return cv2.getRectSubPix(im,(25,25),tuple(map(float,xy)))
def one(spec,dest):
 k=spec['clip'];src=C/'frames'/(k+'.npz')
 with np.load(src) as z:raw=z['blur_20ms'];sharp=z['target'];dep=z['depth_z_m'];center=z['reference_s']
 with np.load(C/'motion'/(k+'.npz')) as z:pos,rot=CameraTrack(z['time_s'],z['camera_position_m'],z['camera_orientation_wxyz'])(center)
 with np.load(S/'north-star-motion-dev-v1/gs-predictions'/(k+'.npz')) as z:
  np.testing.assert_array_equal(z['ready_s'],center+.010);pr={name:z[name+'_joint'] for name in ('S','C')}
 rng=np.random.default_rng(416625+int(k));data={a:[] for a in ['raw','sharp','S','C','label']};meta=[]
 for start in spec['windows']:
  sl=slice(start,start+12);gray=[cv2.cvtColor(u,cv2.COLOR_RGB2GRAY) for u in sharp[sl]]
  coords,n,_=reference_tracks(gray[0],dep[sl],pos[sl],rot[sl],max_depth=1.)
  if coords.shape[1]:coords=coords[:,follow_tracks(gray,coords,2.)[0][-1]]
  w={a:[motion_basis(raw[i].astype('f4'),pr[a][i],'near')[1] for i in range(start,start+12)] for a in ('S','C')}
  for paired in (0,1):
   if paired and not coords.shape[1]:continue
   for rep in range(24 if paired else 12):
    lag=int(rng.choice([1,3,6]));i=int(rng.integers(12-lag));j=i+lag;ids=[i,j]
    if paired:
     f=int(rng.integers(coords.shape[1]));xy=coords[ids,f]
    else:xy=rng.uniform([13,13],[370,202],size=(2,2))
    for k0,arr in [('raw',raw[sl]),('sharp',sharp[sl]),('S',w['S']),('C',w['C'])]:
     part=np.stack([chip(arr[h],pt) for h,pt in zip(ids,xy,strict=True)])
     data[k0].append(part.astype('f2') if k0 in ('S','C') else part)
    data['label'].append([start,paired,i,j])
  meta.append([start,n,coords.shape[1]])
 dest.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest/(k+'.npz'),**{k:np.array(v) for k,v in data.items()},meta=np.array(meta))
if __name__=='__main__':
 for x in D['train'][int(sys.argv[1])::int(sys.argv[2])]:one(x,Path(sys.argv[3]))
