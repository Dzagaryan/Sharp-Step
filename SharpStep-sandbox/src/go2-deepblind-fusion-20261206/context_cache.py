"""Compute the alternate full-frame restoration with the exact RGB weights used in tiled inference."""
from itertools import groupby
import numpy as np
import torch

from campaign_models import network, predict
from choice_cache import ANCHOR, ROOT as BANK, SEED, COUNTS
from choice_train import Samples
from screen import configure
from selection import digest
from study_data import HERE, save_json
from data import read

ROOT=HERE/'context-selection'


def full_frame(net, packet):
    x, origin, motion, sensors, cmds=packet
    identity=torch.eye(3,device=x.device).expand_as(motion)
    restored=predict(ANCHOR.removeprefix('tile__'),net,(x,origin,identity,torch.zeros_like(sensors),torch.zeros_like(cmds)))
    return restored.clamp(0,1).mul(255).round()/255


class ContextData(Samples):
    def __init__(self, split):
        super().__init__(split)
        self.native={i:np.load(ROOT/'cache'/split/(self.data.routes[i].r['key']+'.npy'),mmap_mode='r')
                     for i in self.anchors}

    def restored(self, keys):
        images=[self.native[i][self.ordinal[i][int(self.data.routes[i].r['ids'][j])]] for i,j in keys]
        return torch.as_tensor(np.asarray(images),device='cuda').permute(0,3,1,2).float()/255


@torch.inference_mode()
def acquire():
    configure()
    if not ANCHOR.startswith('tile__'):
        raise ValueError('The comparison requires the selected tiled RGB reference')
    files=(HERE/'context_cache.py',ROOT/'protocol.txt',BANK/'anchor.json',HERE/'tile_probe.py',
           *(BANK/'cache'/s/'frames.csv' for s in COUNTS))
    frozen={str(f.relative_to(HERE)):digest(f) for f in files}
    protocol=ROOT/'cache-design.json'
    if protocol.exists() and read(protocol)!=frozen:
        raise ValueError('Changed context study registration')
    save_json(protocol,frozen)
    net=network(ANCHOR,'rgb',SEED)
    for split in ('historical','train','validation'):
        root=ROOT/'cache'/split
        if (root/'complete.json').exists():
            continue
        root.mkdir(parents=True,exist_ok=True)
        data=Samples(split)
        total=0
        for i,chunk in groupby(data.keys,key=lambda k:k[0]):
            keys=list(chunk)
            route=data.data.routes[i].r
            out=root/(route['key']+'.npy')
            if not out.exists():
                temp=out.with_suffix('.partial.npy')
                array=np.lib.format.open_memmap(temp,mode='w+',dtype='u1',shape=(len(keys),216,384,3))
                for off in range(0,len(keys),2):
                    ks=keys[off:off+2]
                    packet,_,_=data.batch([(*key,0,0) for key in ks],'rgb')
                    z=full_frame(net,packet)
                    idx=[data.ordinal[i][int(route['ids'][j])] for _,j in ks]
                    array[idx]=z.mul(255).round().byte().permute(0,2,3,1).cpu().numpy()
                array.flush()
                del array
                temp.replace(out)
            observed=np.load(out,mmap_mode='r')
            if observed.shape!=(len(keys),216,384,3) or observed.dtype!=np.uint8:
                raise ValueError(('Invalid native RGB file',out))
            total+=len(keys)
        if total!=COUNTS[split]:
            raise ValueError(('Invalid split size',split,total))
        save_json(root/'complete.json',dict(frames=total,families=len(data.families),rgb_source=ANCHOR,
                                            method='one full-frame pass with identical weights'))
        print(split,total,flush=True)


if __name__=='__main__':
    acquire()
