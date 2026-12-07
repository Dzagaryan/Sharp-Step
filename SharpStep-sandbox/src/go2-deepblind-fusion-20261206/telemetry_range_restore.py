"""Reconstruct a whole Go2 frame with the trained tail-preserving direct telemetry encoding."""
import numpy as np
import torch

from candidate_restore import command
from optical_fusion import OpticalFusion
from pilot_restore import PilotRestorer
from screen import configure, SEEDS
from study_data import PREVIOUS, ARMS, FLAGS, IDENTITY, motion_maps, predictor
from telemetry_range import ROOT, MODES, weights, encode


class RangeRestorer(PilotRestorer):
    def __init__(self, mode, arm, device='cuda'):
        configure()
        if mode not in ('clipped',*MODES):
            raise ValueError(mode)
        self.use_p,self.use_c,self.use_s=ARMS[arm]
        self.device=device
        self.mode=mode
        with np.load(PREVIOUS.parent/'go2-deblur-multimodal-20261204/normalization.npz') as norm:
            self.sm,self.sd,self.cm,self.cd=[norm[k].reshape(1,10,-1) for k in ('sm','sd','cm','cd')]
        with np.load(ROOT/'training-means.npz') as values:
            self.means=[values[k] for k in ('sensor','command')]
        self.net=OpticalFusion('usr').to(device).eval()
        self.net.load_state_dict(torch.load(weights(mode,arm,SEEDS[0]),map_location=device,weights_only=True))

    def prepare(self,rgb,rec=None,center=None):
        if rgb.dtype!=np.uint8 or rgb.shape!=(216,384,3):
            raise ValueError('Expected a 384 × 216 linear RGB8 image')
        if self.use_p and (rec is None or center is None):
            raise ValueError('The selected inputs require packets and the exposure centre time')
        smoothed=np.stack((IDENTITY,IDENTITY))[None]
        s=np.zeros((1,10,50),'f4')
        c=np.zeros((1,10,21),'f4')
        if self.use_p:
            p=rec.frame(center,self.use_c,True)
            sensor=p['s']
            cmds=p.get('c',np.zeros_like(c))
            poses=predictor('feature',-1)(sensor,cmds,p['gyro'],FLAGS['off'])
            finite=motion_maps(poses,False)
            rotation=poses.copy()
            rotation[:,:,:3]=0
            smoothed=np.stack((finite,motion_maps(rotation,False)),axis=1)
            if self.use_s:
                s=encode((sensor-self.sm)/self.sd,self.mode,self.means[0])
            if self.use_c:
                c=encode((cmds-self.cm)/self.cd,self.mode,self.means[1])
        def tensor(x):
            return torch.as_tensor(x,device=self.device,dtype=torch.float32)
        return tensor(rgb[None].copy()).permute(0,3,1,2)/255,tensor([[0,0]]),tensor(smoothed),tensor(s),tensor(c)


if __name__=='__main__':
    command(RangeRestorer,('clipped',*MODES))
