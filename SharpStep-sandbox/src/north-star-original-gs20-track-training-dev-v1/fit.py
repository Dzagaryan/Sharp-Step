"""Четыре одинаковые маленькие сети на одних sampled парах и фиксированных режимах входа."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from model import Net,prior,matching
R=Path(__file__).resolve().parent
NAMES=('common_geom','common_color','only_R','only_S')
def run(name,folder,dest):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 d=json.loads((R/'design.json').read_text());pool={k:[] for k in ('raw','sharp','S','C','paired','source')};routes=[]
 for spec in d['train']:
  k=spec['clip']
  with np.load(folder/(k+'.npz')) as q:
   lab=q['label'];m=q['meta'];assert list(m[:,0])==spec['windows']
   for tag in ('raw','sharp','S','C'):pool[tag].append(q[tag])
   pool['paired'].append(lab[:,1]);pool['source'].append(np.full(len(lab),int(k)));routes.append(dict(clip=k,windows=len(m),supported_windows=int((m[:,2]>0).sum()),qualified_points=int(m[:,2].sum()),patch_pairs=len(lab),geometric_pairs=int(lab[:,1].sum())))
 db={k:torch.from_numpy(np.concatenate(v)).permute(0,1,4,2,3) if k in ('raw','sharp','S','C') else np.concatenate(v) for k,v in pool.items()}
 torch.manual_seed(433287);rng=np.random.default_rng(755909);net=Net();opt=torch.optim.Adam(net.parameters(),lr=.001)
 # Draw route first to preserve equal influence among routes with that kind of patch.
 ix={(int(k),kind):np.flatnonzero((db['source']==k)&(db['paired']==kind)) for k in np.unique(db['source']) for kind in (0,1)}
 available={kind:[k for k in np.unique(db['source']) if len(ix[k,kind])] for kind in (0,1)}
 log=[];kinds=np.bincount([],minlength=3)
 for step in range(d['steps']):
  ind=np.asarray([rng.choice(ix[rng.choice(available[kind]),kind]) for kind in ([0]*8+[1]*8)],dtype=int)
  modes=(np.arange(len(ind))+step)%3 if name.startswith('common') else np.full(len(ind),int(name=='only_S'))
  kinds+=np.bincount(modes,minlength=3)
  raw=db['raw'][ind].float()/255;target=db['sharp'][ind].float()/255;guide=torch.zeros_like(raw)
  for mode,ng in ((1,'S'),(2,'C')):
   mask=modes==mode
   if mask.any():guide[mask]=db[ng][ind[mask]].float()/255.
  pred=net(raw.flatten(0,1),guide.flatten(0,1)).reshape_as(raw)
  color=prior.fidelity(pred,target);anchor=.04*(pred-raw).abs().mean()
  disp=prior.displacement_error(pred[8:],target[8:]);center,ce=matching(pred[8:])
  loss=color+anchor
  if name!='common_color':loss=loss+.040*disp+.025*center+.002*ce
  opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  log.append([float(v.detach()) for v in (loss,color,anchor,disp,center,ce)])
 weights={k:v.detach().numpy() for k,v in net.state_dict().items()};dest.mkdir(exist_ok=True,parents=True)
 np.savez(dest/(name+'.npz'),**weights)
 (dest/(name+'.json')).write_text(json.dumps(dict(mode=name,steps=d['steps'],routes=routes,cases_rsc=kinds.tolist(),parameters=sum(x.size for x in weights.values()),
    min_loss=float(min(v[0] for v in log)),first=log[0],last=log[-1],mean=np.mean(log,axis=0).tolist(),
    sha256={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in weights.items()}),allow_nan=False,indent=1)+'\n')
if __name__=='__main__':run(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
