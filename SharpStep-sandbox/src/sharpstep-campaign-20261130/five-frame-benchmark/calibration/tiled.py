"""Use the same patch boundary as training and cache identical causal triplets."""
from pathlib import Path
import cv2
import numpy as np
import torch
from calibrate import bench

@torch.inference_mode()
def tiled_sequence(model,raw,l,ms,centered):
    x=torch.from_numpy(raw.copy()).permute(0,3,1,2).float()/255.
    count,_,h,w=x.shape
    if h%24 or w%24:
        raise ValueError('Input size must be divisible by 24')
    x=torch.nn.functional.pad(x,(8,8,8,8),mode='reflect')
    keys=[(y,z) for y in range(0,h,24) for z in range(0,w,24)];out=torch.empty(count,3,h,w,dtype=torch.uint8)
    pattern=np.clip(np.arange(count)[:,None]+np.arange(5)-(2 if centered else 4),0,count-1)
    triples=[tuple(v[j:j+3]) for v in pattern for j in range(3)];unique=list(dict.fromkeys(triples))
    for k in range(0,len(keys),12):
        tile=keys[k:k+12]
        v=torch.stack([x[:,:,y:y+40,z:z+40] for y,z in tile],0)
        meta=torch.tensor([[l,ms]],dtype=torch.float32).repeat(len(tile),1)
        sig=bench.sigma_map(v,meta);cache={}
        for i in range(0,len(unique),2):
            a=unique[i:i+2]
            video=torch.cat([v[:,list(t)] for t in a]);noise=torch.cat([sig[:,list(t)] for t in a])
            pred=model.first(video,noise)
            cache.update(zip(a,pred.split(len(tile))))
        for j in range(0,count,2):
            frames=list(range(j,min(count,j+2)))
            video=torch.cat([torch.stack([cache[t] for t in triples[f*3:f*3+3]],dim=1) for f in frames])
            noise=torch.cat([sig[:,pattern[f,model.anchor:model.anchor+3]] for f in frames])
            pred=model.second(video,noise).mul(255).round().clamp(0,255).byte()
            for f,m in zip(frames,pred.split(len(tile))):
                for val,(y,z) in zip(m,tile):
                    out[f,:,y:y+24,z:z+24]=val[:,8:32,8:32]
    return out.permute(0,2,3,1).contiguous().numpy()
