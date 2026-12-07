"""Restore a blurred linear RGB8 exposure from the image and robot packets delivered at shutter closure."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from campaign_models import folder
from choice_cache import ANCHOR
from data import read
from detail_restore import DetailRestorer
from fourth_models import FourthAdapter, MECHANISMS
from latent_study import baseline
from optical_fusion import OpticalFusion
from screen import configure, SEEDS
from selection import digest
from study_data import ARMS, FLAGS, HERE, IDENTITY, PREVIOUS, motion_maps, predictor


class FourthRestorer(DetailRestorer):
    def __init__(self,recipe,arm,device='cuda',seed=SEEDS[0],commands_in_path=False):
        configure()
        if commands_in_path and arm!='full':
            raise ValueError('Command-assisted trajectory requires the full model')
        self.name=recipe
        self.use_p,self.use_c,self.use_s=ARMS[arm]
        self.device=device
        self.flags=FLAGS['on' if commands_in_path else 'off']
        self.bank=baseline
        norm=PREVIOUS.parent/'go2-deblur-multimodal-20261204/normalization.npz'
        with np.load(norm) as z:
            self.sm,self.sd,self.cm,self.cd=[z[k].reshape(1,10,-1) for k in ('sm','sd','cm','cd')]
        design=read(HERE/'round4/series-design.json')
        base=folder(ANCHOR,'rgb',seed)/'best.pt'
        if digest(base)!=design['files'][str(base.relative_to(HERE))]:
            raise ValueError('Frozen RGB baseline changed')
        self.base=OpticalFusion(ANCHOR.split('__')[-1])
        self.base.load_state_dict(torch.load(base,weights_only=True,map_location='cpu'))
        self.base.to(device).eval()
        root=HERE/'round4'
        fits=(root/'command-path' if commands_in_path else root)/'fits'/f'{recipe}-{arm}-{seed}'
        self.step=read(fits/'done.json')['best_step']
        weights=fits/'best.pt'
        if (root/'freeze.json').is_file():
            frozen=read(root/'freeze.json')['files'].get(str(weights))
            if frozen and frozen!=digest(weights):
                raise ValueError('Frozen adapter changed')
        self.model=FourthAdapter(recipe)
        self.model.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
        self.model.to(device).eval()

    def prepare(self,rgb,rec=None,center=None):
        if rgb.dtype!=np.uint8 or rgb.shape!=(216,384,3):
            raise ValueError('Expected 216 by 384 linear RGB8 input')
        if self.use_p and (rec is None or center is None):
            raise ValueError('Telemetry and the time of midexposure are required')
        obs=rec.frame(center,self.use_c,self.use_p) if rec is not None else {}
        sensor=obs.get('s',np.zeros((1,10,50),'f4'))
        cmd=obs.get('c',np.zeros((1,10,21),'f4'))
        s=np.clip((sensor-self.sm)/self.sd,-8,8) if self.use_s else np.zeros_like(sensor)
        c=np.clip((cmd-self.cm)/self.cd,-8,8) if self.use_c else np.zeros_like(cmd)
        if self.use_p:
            poses=predictor('feature',-1)(sensor,cmd,obs['gyro'],self.flags)
            finite=motion_maps(poses,False)
            rotation=poses.copy()
            rotation[:,:,:3]=0
            rot=motion_maps(rotation,False)
        else:
            finite=rot=IDENTITY[None]
        def tensor(a):
            return torch.as_tensor(a,device=self.device,dtype=torch.float32)
        return tensor(rgb[None].copy()).permute(0,3,1,2)/255,tensor([[0,0]]),tensor(np.stack((finite,rot),axis=1)),tensor(s),tensor(c)

    @torch.inference_mode()
    def process(self,packet):
        return self.model(packet,self.anchor(packet))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe',required=True,choices=MECHANISMS)
    parser.add_argument('--arm',required=True,choices=ARMS)
    parser.add_argument('--seed',type=int,default=SEEDS[0],choices=SEEDS)
    parser.add_argument('--commands-in-trajectory',action='store_true')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--center-s',type=float)
    for name in ('image','out','motion','wire'):
        parser.add_argument('--'+name,type=Path,required=name in ('image','out'))
    args=parser.parse_args()
    if args.arm!='rgb' and (args.motion is None or args.center_s is None):
        parser.error('Telemetry and exposure center time required')
    model=FourthRestorer(args.recipe,args.arm,args.device,args.seed,args.commands_in_trajectory)
    frame=np.asarray(Image.open(args.image).convert('RGB'))
    result=model(frame,model.open(args.motion,args.wire),args.center_s)
    Image.fromarray(result).save(args.out)
