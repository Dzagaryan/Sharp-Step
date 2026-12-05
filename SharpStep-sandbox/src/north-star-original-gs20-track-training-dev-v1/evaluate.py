"""Достроенные веса применяются к каждому входному RAW; depth/sharp живут в независимом скорере."""
from pathlib import Path
import argparse,importlib.util,json,sys,time
import cv2,numpy as np,torch
R=Path(__file__).resolve().parent;S=R.parent;W=S.parent
sys.path.insert(0,str(S/'north-star-original-gs20-restorers-v1'))
from run import CORPUS,OLD,PREDICTIONS,CameraTrack,finish,geometry,read,save,sha
sys.path.insert(0,str(S/'north-star-gs20-five-pose-dev-v1'))
from decoder import motion_basis
s=importlib.util.spec_from_file_location('track_supervised_net',R/'model.py');network=importlib.util.module_from_spec(s);s.loader.exec_module(network)
D=read(R/'design.json')
MODES={'GeomR':('common_geom','R'),'GeomS':('common_geom','S'),'GeomC':('common_geom','C'),'ColorC':('common_color','C'),'IndR':('only_R','R'),'IndS':('only_S','S')}
def nets():
 out={}
 for m in {k[0] for k in MODES.values()}:
  model=network.Net()
  with np.load(R/'weights'/(m+'.npz')) as f:model.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
  out[m]=model.eval()
 return out
def tensor(im):return torch.from_numpy(np.ascontiguousarray(im.transpose(2,0,1))).unsqueeze(0).float()/255.
@torch.inference_mode()
def outputs(raw,pose,models,i):
 img=raw.astype('f4');x=tensor(img);guides={'R':torch.zeros_like(x)};clock={}
 for m in ('S','C'):
  a=time.thread_time_ns();guides[m]=tensor(motion_basis(img,pose[m][i],'near')[1]);clock[m]=(time.thread_time_ns()-a)*1e-6
 result={};cost={}
 mm=list(MODES);mm=mm[i%len(mm):]+mm[:i%len(mm)]
 for name in mm:
  net,inp=MODES[name];a=time.thread_time_ns();y=models[net](x,guides[inp]);out=torch.round((y[0]*255.).clamp(0,255)).to(dtype=torch.uint8).permute(1,2,0).contiguous().numpy()
  cost[name]=(time.thread_time_ns()-a)*1e-6+clock.get(inp,0.)
  result[name]=out
 return result,cost
def main(k,dest):
 isval=k in D['validation']
 if not isval and not (R/'gate.json').is_file():raise PermissionError('No validation gate for TEST')
 if not isval and not read(R/'gate.json')['open_test']:raise PermissionError('Prospective TEST gate is closed')
 spec=read(CORPUS/'clips'/(k+'.json'));assert spec['split']==('validation' if isval else 'test')
 fp=CORPUS/spec['frames'];mp=CORPUS/spec['motion']
 assert sha(fp)==spec['artifact_sha256'][spec['frames']] and sha(mp)==spec['inputs_sha256'][mp.name]
 with np.load(fp) as z:raw,sharp,depth,center=[z[a] for a in ('blur_20ms','target','depth_z_m','reference_s')]
 with np.load(mp) as z:pose=CameraTrack(z['time_s'],z['camera_position_m'],z['camera_orientation_wxyz'])
 with np.load(PREDICTIONS/(k+'.npz')) as z:
  pr={a:z[a+'_joint'] for a in ('S','C')};np.testing.assert_array_equal(z['ref_s'],center);np.testing.assert_array_equal(z['ready_s'],center+.010);valid=z['history_valid']
  assert all(not v[~valid].any() for v in pr.values())
 old=read(OLD/'scores'/('corpus-'+k+'.json'))['data']['20'];ground=geometry(raw,sharp,depth,pose,center,old);models=nets()
 buf={a:np.empty_like(raw) for a in MODES};tim=[];delta={a:[] for a in MODES}
 for i,im in enumerate(raw):
  out,cost=outputs(im,pr,models,i);tim.append(cost)
  for a,v in out.items():
   buf[a][i]=v;dif=abs(v.astype('i2')-im);delta[a].append(dict(mean=float(dif.mean()),changed_fraction=float((dif!=0).mean()),maximum=int(dif.max())))
 photos={}
 for name,arr in buf.items():finish(name,arr,sharp,ground,photos)
 hist=S/'north-star-original-gs20-restorers-v1/scores/fast'/(k+'.json')
 fast=read(hist)
 if isval:
  temp=read(S/'north-star-gs20-temporal-detail-dev-v1/scores'/(k+'.json'));fixed=temp
 else:
  import render
  ref=render.Renderer(mp,spec['scene_seed'],True);ts,w=render.quadrature(center,8,48)
  fixed_img=np.stack([ref.integrate(xs,w)[0] for xs in ts]);finish('GS8',fixed_img,sharp,ground,photos);fixed=None
 for data,keys in [(fast,['raw','FastS'])]+([(fixed,['GS8'])] if fixed else []):
  for name in keys:photos[name]=data['photos'][name]
  for (_,_,g),w in zip(ground,data['windows'],strict=True):
   assert g['support']==w['support'] and g['scores']['raw']==w['scores']['raw']
   for name in keys:g['scores'][name]=w['scores'][name]
 save(dest/'scores'/(k+'.json'),dict(clip=k,seed=spec['seed'],split=spec['split'],valid=valid.tolist(),photos=photos,windows=[g for _,_,g in ground],changes=delta))
 save(dest/'timing'/(k+'.json'),tim)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('key');ap.add_argument('--destination',type=Path,default=R);a=ap.parse_args()
 cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);main(a.key,a.destination)
