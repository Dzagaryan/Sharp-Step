"""Ретроспективный TRAIN witness: исходный raw и замороженная GeomC на одних парных соответствиях."""
import json,sys
from pathlib import Path
import numpy as np,torch
from model import Net,prior,matching
R=Path(__file__).resolve().parent
@torch.inference_mode()
def main():
 torch.set_num_threads(1);net=Net()
 with np.load(R/'weights/common_geom.npz') as src:net.load_state_dict({k:torch.from_numpy(src[k]) for k in src.files})
 metrics={k:np.zeros(4) for k in ('raw','trained_geomC')};total=0
 for spec in json.loads((R/'design.json').read_text())['train']:
  with np.load(R/'patches'/(spec['clip']+'.npz')) as z:
   ids=np.flatnonzero(z['label'][:,1]);a={k:torch.from_numpy(z[k][ids]).permute(0,1,4,2,3).float()/255 for k in ('raw','C','sharp')}
  for i in range(0,len(ids),32):
   x=a['raw'][i:i+32];t=a['sharp'][i:i+32];g=a['C'][i:i+32];n=len(x);total+=n
   y=net(x.flatten(0,1),g.flatten(0,1)).reshape_as(x)
   for k,v in [('raw',x),('trained_geomC',y)]:
    m,ce=matching(v);metrics[k]+=n*np.array([float(prior.fidelity(v,t)),float(prior.displacement_error(v,t)),float(m),float(ce)])
 out=dict(pairs=total,fields=['rgb_fidelity','differential_displacement','soft_position','center_cross_entropy'],means={k:(v/total).tolist() for k,v in metrics.items()})
 (R/'training-diagnostic.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
