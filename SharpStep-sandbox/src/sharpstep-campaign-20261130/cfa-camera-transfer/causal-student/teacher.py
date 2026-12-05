"""Frozen camera teacher on each aligned native five-frame training crop."""
import sys
import torch
import numpy as np
from api import HERE,BASE,PARENT
sys.path.insert(0,str(PARENT/'competitors'))
from paths import DESIGN,five_impl
@torch.inference_mode()
def run(fold,threads):
    torch.set_num_threads(threads)
    tiler=five_impl();net=tiler.bench.FiveFrames(False).eval().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(PARENT/'competitors/weights'/fold/'y.pt',map_location='cpu',weights_only=True))
    for m in sorted(DESIGN['folds'][fold]):
        for start in DESIGN['train']:
            out=HERE/'teacher'/m/f'{start}.npy'
            if out.is_file():continue
            out.parent.mkdir(parents=True,exist_ok=True)
            raw=np.load(PARENT/'competitors/patches'/m/f'{start}.npy',mmap_mode='r')
            with np.load(PARENT/'data/train'/m/f'{start}.npz') as ar:meta=ar['meta']
            labels=[]
            for b in range(0,len(raw),24):
                x=torch.from_numpy(raw[b:b+24].copy()).permute(0,1,4,2,3).float()/255
                scale=torch.from_numpy(meta[b:b+24]).float()
                v=net(x,tiler.bench.sigma_map(x,scale))[:,:,8:-8,8:-8].clamp(0,1)
                labels.append(v.permute(0,2,3,1).numpy().astype('f2'))
            np.save(out.with_suffix('.tmp.npy'),np.concatenate(labels));out.with_suffix('.tmp.npy').replace(out)
        print(fold,m,'teacher targets',flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
