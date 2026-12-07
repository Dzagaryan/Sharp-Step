"""Cache only the correction allowed by each arm, computing it on the whole camera frame."""
from collections import defaultdict
import numpy as np
import torch

from choice_train import Samples
from choice_cache import COUNTS, SEED
from data import read
from photometric_integral import PhotometricIntegral
from photometric_study import ROOT as PHOTO
from screen import configure
from selection import digest
from signed_confidence import candidate
from shutter_visibility import rows
from study_data import HERE, ARMS, save_json, write_rows

ROOT=HERE/'signed-confidence'
PROGRAM='center_ratio'


@torch.inference_mode()
def prepare():
    configure()
    weights={a:PHOTO/'fits'/f'{PROGRAM}-{a}-{SEED}'/'best.pt' for a in ARMS}
    design=dict(source=PROGRAM,files={str(f.relative_to(HERE)):digest(f) for f in (*weights.values(),HERE/'signed_candidate_cache.py',
                HERE/'signed_confidence.py',ROOT/'protocol.txt',PHOTO/'gate-diagnostic/gains.csv')},format='float16 signed delta')
    existing=ROOT/'cache-design.json'
    if existing.exists() and read(existing)!=design:
        raise ValueError('Frozen photometric generator or weights changed')
    save_json(existing,design)
    for split in COUNTS:
        samples=Samples(split)
        groups=defaultdict(list)
        for i,j in samples.keys:
            groups[i].append(j)
        for arm,weight in weights.items():
            dest=ROOT/'cache'/split/arm
            if (dest/'complete.json').exists():
                continue
            net=PhotometricIntegral().cuda().eval()
            net.load_state_dict(torch.load(weight,weights_only=True,map_location='cuda'))
            total=0
            for i,js in groups.items():
                key=samples.data.routes[i].r['key']
                sub=dest/key
                if not (sub/'frames.csv').exists():
                    sub.mkdir(parents=True,exist_ok=True)
                    tmp=sub/'direction.partial.npy'
                    out=np.lib.format.open_memmap(tmp,mode='w+',dtype='f2',shape=(len(js),216,384,3))
                    rec=[]
                    for off in range(0,len(js),3):
                        picks=[(i,j,0,0) for j in js[off:off+3]]
                        args,anchor,_=samples.batch(picks,arm)
                        delta=candidate(net,args,anchor)
                        if not delta.isfinite().all():
                            raise ValueError(('Invalid candidate',split,arm,key))
                        out[off:off+len(picks)]=delta.half().permute(0,2,3,1).cpu().numpy()
                        for n,m in enumerate(samples.metadata([(a,b) for a,b,x,y in picks])):
                            rec.append(dict(**m,ordinal=off+n))
                    out.flush()
                    del out
                    tmp.replace(sub/'direction.npy')
                    write_rows(sub/'frames.csv',rec)
                total+=len(rows(sub/'frames.csv'))
            if total!=COUNTS[split]:
                raise ValueError((split,total))
            save_json(dest/'complete.json',dict(arm=arm,frames=total,split=split,generator_weights=digest(weight)))
            print(split,arm,total,flush=True)
    save_json(ROOT/'cache-complete.json',dict(counts=COUNTS,arms=list(ARMS),design=digest(existing)))


class Directions:
    def __init__(self,group,arm):
        self.group=group
        self.arrays={}
        self.ordinal={}
        for i,j in group.keys:
            if i in self.arrays:
                continue
            path=ROOT/'cache'/group.split/arm/group.data.routes[i].r['key']
            self.arrays[i]=np.load(path/'direction.npy',mmap_mode='r')
            self.ordinal[i]={int(r['frame']):int(r['ordinal']) for r in rows(path/'frames.csv')}

    def batch(self,picks,side=None):
        output=[]
        for i,j,x,y in picks:
            frame=self.group.data.routes[i].r['ids'][j]
            n=self.ordinal[i][frame]
            output.append(self.arrays[i][n,y:y+side if side else None,x:x+side if side else None])
        return torch.as_tensor(np.asarray(output),device='cuda').permute(0,3,1,2).float()


if __name__=='__main__':
    prepare()
