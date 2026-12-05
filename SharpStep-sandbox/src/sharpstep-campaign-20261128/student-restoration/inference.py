"""Public inference route for a trained full-frame student, with optional externally supplied causal guide."""
import numpy as np
import torch
from shared import Student,H,W,photon,tensor,guide_tensor,uint8

@torch.inference_mode()
def restore(net,noisy,field=None):
    if noisy.shape!=(H,W,3) or noisy.dtype!=np.uint8:
        raise ValueError('Expected one 216 by 384 uint8 RGB exposure')
    rgb=tensor(noisy[None])
    base=tensor(photon(noisy)[None])
    if field is None:
        guide=torch.zeros((1,2,H,W),dtype=rgb.dtype)
    else:
        if field.shape!=(2,H,W) or field.dtype!=np.uint8:raise ValueError('Expected original two uint8 motion-field planes')
        guide=guide_tensor(np.moveaxis(field,0,-1)[None])
    return uint8(net(rgb,base,guide))[0]

def load(path):
    net=Student().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'),strict=True)
    return net.eval()
