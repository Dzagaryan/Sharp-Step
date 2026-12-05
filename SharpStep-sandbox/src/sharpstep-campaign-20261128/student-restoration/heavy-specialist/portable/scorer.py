"""Frozen independent full-scale specialist with all matched controls."""
import os
from pathlib import Path
import numpy as np
import torch
from reference import (as_rgb_tensor,as_rgb_array,read,sha,stable,namesha,metrics,causal_fields,
                       filter_rgb,Student,Restorer,blind_restore,DeepGyro)
from adapter import Specialist,enhance,strength,CUTOFF

DIR=Path(__file__).resolve().parent
METHODS=('candidate','deepgyro','inverse','shuffled','continued','equal','rgb','rgb_inverse','first_blind','photon')
class Scorer:
    def __init__(self,teacher_weights=None,threads=3):
        torch.set_num_threads(threads)
        self.manifest=read(DIR/'FROZEN.json')
        if teacher_weights is None:
            teacher_weights=os.getenv('SHARPSTEP_DEEPGYRO_WEIGHTS') or DIR.parents[3]/'go2-published-baselines.uqFOEQkd/DeepGyro.hdf5'
        path=Path(teacher_weights)
        if sha(path)!=self.manifest['deepgyro_sha256']:raise ValueError('Original author HDF5 checksum mismatch')
        self.teacher=DeepGyro(path).eval().to(memory_format=torch.channels_last)
        self.models={}
        for name,expected in self.manifest['weight_sha256'].items():
            p=DIR/(name+'.pt')
            if sha(p)!=expected:raise ValueError(f'{name} checkpoint checksum mismatch')
            model=Specialist() if name in ('correct','shuffled') else Restorer() if name=='first_blind' else Student()
            if name!='first_blind':model=model.to(memory_format=torch.channels_last)
            model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True)
            self.models[name]=model.eval()
    @torch.inference_mode()
    def predict(self,image,guide,methods=METHODS):
        if image.shape!=(216,384,3) or image.dtype!=np.uint8 or guide.shape!=(2,216,384) or guide.dtype!=np.uint8:
            raise ValueError('Expected full GS20 384 by 216 RGB and two guide planes')
        if not set(methods).issubset(METHODS):raise ValueError('Unknown method')
        x=as_rgb_tensor(image);g=torch.from_numpy(np.ascontiguousarray(guide)).float().unsqueeze(0)
        if set(methods)!={'deepgyro'}:
            p=filter_rgb(image,1000,20);base=as_rgb_tensor(p)
            actual=((g-128)/8).clamp(-4,4).contiguous(memory_format=torch.channels_last)
        out={}
        if set(methods).intersection(('candidate','inverse','shuffled')):
            prior=as_rgb_array(self.models['inverse'](x,base,actual))
        if set(methods).intersection(('candidate','shuffled')):
            strong=strength(guide)>=CUTOFF
        for name in methods:
            if name=='photon':out[name]=p
            elif name=='deepgyro':
                out[name]=as_rgb_array(self.teacher(torch.cat((x,g/255),1).contiguous(memory_format=torch.channels_last)))
            elif name=='first_blind':
                pred=blind_restore(self.models[name],p,np.zeros((5,6),'f4'),.02)
                out[name]=np.rint(p.astype('f4')+.5*(pred.astype('f4')-p)).astype('u1')
            elif name=='inverse':out[name]=prior
            elif name in ('candidate','shuffled'):
                net=self.models['correct' if name=='candidate' else name]
                out[name]=enhance(net,image,prior,guide,gate=False) if strong else prior
            else:
                field=torch.zeros_like(actual) if name in ('rgb','rgb_inverse') else actual
                out[name]=as_rgb_array(self.models[name](x,base,field))
        return out
