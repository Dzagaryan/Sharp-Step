"""Extracted from the project and archived published implementation by build_sources.py."""
import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation
SIZE,CORE,MARGIN=48,32,8
def paths(pose, xy):
    """Nine midpoint samples, projected at tile center on a 1.5 m plane."""
    times = (np.arange(9) + .5) * 4 / 9
    lo = times.astype(int)
    a = times - lo
    node = pose[lo] * (1-a[:, None]) + pose[lo+1] * a[:, None]
    rot = Rotation.from_rotvec(node[:, 3:]).as_matrix()
    point = np.column_stack([np.ones(len(xy)), (191.5-xy[:,0])/276, (107.5-xy[:,1])/276]) * 1.5
    v = np.einsum('nki,kij->nkj', point[:,None] - node[None,:,:3], rot)
    uv = np.array([191.5,107.5]) - 276*v[:,:,1:]/v[:,:,:1]
    return (uv-xy[:,None]).astype('f4')


class Restorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(8,24,3,padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(24,24,3,padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(24,24,3,padding=2,dilation=2), nn.LeakyReLU(.1),
            nn.Conv2d(24,3,3,padding=1))
        nn.init.zeros_(self.layers[-1].bias)
        nn.init.normal_(self.layers[-1].weight, std=.001)

    def forward(self, rgb, offsets, noise):
        # Bilinear splatting preserves fractional-pixel motion in the local PSF.
        n, _, h, w = rgb.shape
        low = offsets.floor().long()
        part = offsets - low
        kernel = rgb.new_zeros(n,h*w)
        for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
            x = (low[:,:,0]+dx) % w
            y = (low[:,:,1]+dy) % h
            weight = (part[:,:,0] if dx else 1-part[:,:,0]) * (part[:,:,1] if dy else 1-part[:,:,1])
            kernel.scatter_add_(1,y*w+x,weight/offsets.shape[1])
        otf = torch.fft.rfft2(kernel.view(n,h,w))
        reg = .04 + 15*noise.square()
        gain = otf.conj()*(1+reg)/(otf.abs().square()+reg)
        inverse = torch.fft.irfft2(torch.fft.rfft2(rgb)*gain[:,None],s=(h,w))
        delta = (inverse-rgb).clamp(-.6,.6)
        scale = offsets.square().sum(-1).mean(1).sqrt().view(n,1,1,1)/5
        inp = torch.cat([rgb-.5,delta,scale.expand(n,1,h,w),noise[:,None].expand(n,1,h,w)*20],1)
        return rgb + .5*delta + self.layers(inp)


def inputs(x):
    return torch.from_numpy(x).permute(0,3,1,2).float()/255


@torch.inference_mode()
def restore(net, image, pose, noise=0.):
    h,w = image.shape[:2]
    pad = np.pad(image,((MARGIN,MARGIN+(-h)%CORE),(MARGIN,MARGIN+(-w)%CORE),(0,0)),mode='reflect')
    pts = np.array([(x,y) for y in range(0,h,CORE) for x in range(0,w,CORE)])
    tiles = inputs(np.stack([pad[y:y+SIZE,x:x+SIZE] for x,y in pts]))
    field = torch.from_numpy(paths(pose,pts+(CORE-1)/2))
    estimate = net(tiles,field,torch.full((len(tiles),1,1),float(noise)))[:,:,MARGIN:-MARGIN,MARGIN:-MARGIN]
    array = estimate.mul(255).round().clamp(0,255).byte().permute(0,2,3,1).numpy()
    canvas = np.empty((h+(-h)%CORE,w+(-w)%CORE,3),'u1')
    for (x,y),patch in zip(pts,array):
        canvas[y:y+CORE,x:x+CORE]=patch
    return canvas[:h,:w]

