"""Cache edge geometry per tile without labels. Privileged motion is isolated in its own diagnostic files."""
from itertools import groupby
import numpy as np
import torch

from choice_cache import ROOT as BANK, COUNTS
from choice_train import Samples
from edge_profiles import TILE, PROFILES, FIELDS, extract
from screen import configure
from selection import digest
from study_data import HERE, motion_maps, save_json
from data import read

ROOT=HERE/'edge-profile'


def register():
    inputs=(HERE/'edge_profiles.py', HERE/'edge_profile_cache.py', ROOT/'protocol.txt',
            BANK/'anchor.json', *(BANK/'cache'/s/'frames.csv' for s in COUNTS))
    design={str(p.relative_to(HERE)):digest(p) for p in inputs}
    lock=ROOT/'geometry-design.json'
    if lock.is_file() and read(lock)!=design:
        raise ValueError('Edge-profile geometry or frame roster changed')
    if not lock.is_file():
        save_json(lock,design)


class ProfileData(Samples):
    def __init__(self, split, sources=('rgb','path'), prepare=False):
        super().__init__(split)
        self.arrays={}
        for i,chunk in groupby(self.keys,key=lambda k:k[0]):
            keys=list(chunk)
            for source in sources:
                route=self.data.routes[i]
                dest=ROOT/'cache'/split/source/(route.r['key']+'.npy')
                if not dest.is_file() and prepare:
                    self.build_file(keys,source,dest)
                self.arrays[i,source]=np.load(dest,mmap_mode='r')
                if self.arrays[i,source].shape!=(len(keys),216//TILE,384//TILE,PROFILES,FIELDS):
                    raise ValueError(('Invalid profile array',dest))

    @torch.inference_mode()
    def build_file(self,keys,source,dest):
        i=keys[0][0]
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.partial.npy')
        route=self.data.routes[i]
        array=np.lib.format.open_memmap(tmp,mode='w+',dtype='f2',shape=(len(keys),216//TILE,384//TILE,PROFILES,FIELDS))
        if source=='truth':
            actual=route.truth.copy()
            finite=motion_maps(actual,False)
            actual[:,:,:3]=0
            both=np.stack((finite,motion_maps(actual,False)),axis=1)
        for off in range(0,len(keys),2):
            group=keys[off:off+2]
            packet,_,_=self.batch([(*k,0,0) for k in group],'rgb' if source=='rgb' else 'path')
            if source=='truth':
                truth=torch.as_tensor(both[[j for _,j in group]],device=packet[0].device)
                packet=(*packet[:2],truth,*packet[3:])
            fitted=extract(packet)
            if not torch.isfinite(fitted).all():
                raise ValueError('Non-finite edge estimate')
            index=[self.ordinal[i][int(route.r['ids'][j])] for _,j in group]
            array[index]=fitted.cpu().numpy()
        array.flush()
        del array
        tmp.replace(dest)

    def profiles(self,picks,sources,side=None):
        data=[]
        for (i,j,x,y),src in zip(picks,sources,strict=True):
            if x%TILE or y%TILE or (side and side%TILE):
                raise ValueError('Misaligned profile crop')
            idx=self.ordinal[i][int(self.data.routes[i].r['ids'][j])]
            view=self.arrays[i,src][idx]
            data.append(view[y//TILE:(y+side)//TILE if side else None,x//TILE:(x+side)//TILE if side else None])
        return torch.as_tensor(np.asarray(data),device='cuda')


def main():
    configure()
    register()
    for split in ('historical','validation','train'):
        sources=('rgb','path') if split=='train' else ('rgb','path','truth')
        data=ProfileData(split,sources,True)
        save_json(ROOT/'cache'/split/'complete.json',dict(frames=len(data.keys),families=len(data.families),sources=list(sources)))
        print(split,len(data.keys),flush=True)


if __name__=='__main__':
    main()
