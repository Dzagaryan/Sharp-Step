"""Overlapping tile Wiener initialization with a learned multiscale residual image."""
import torch
from torch import nn
import torch.nn.functional as F

def wiener_image(image,increments,regularizer):
    B,C,H,W=image.shape
    core=16; margin=8; fft_side=core+2*margin
    bottom=(-H)%core;right=(-W)%core
    padded=F.pad(image,(margin,margin+right,margin,margin+bottom),mode="reflect")
    blocks=F.unfold(padded,fft_side,stride=core).transpose(1,2).reshape(-1,C,fft_side,fft_side)
    base=F.pad(increments,(0,right,0,bottom),mode="replicate")
    v=base[:,:,core//2::core,core//2::core].permute(0,2,3,1).reshape(-1,8,2)
    positions=F.pad(v.cumsum(1),(0,0,1,0));positions=positions-positions[:,4:5]
    low=positions.floor().long();frac=positions-low
    kernel=image.new_zeros(len(blocks),fft_side*fft_side)
    for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
        ix=(low[:,:,0]+dx)%fft_side;iy=(low[:,:,1]+dy)%fft_side
        weight=(frac[:,:,0] if dx else 1-frac[:,:,0])*(frac[:,:,1] if dy else 1-frac[:,:,1])/9
        index=iy*fft_side+ix
        if torch.is_inference_mode_enabled():
            # One tap per tile has a unique address, fixing the summation order for replay.
            for t in range(weight.shape[1]):
                kernel.scatter_add_(1,index[:,t:t+1],weight[:,t:t+1])
        else:
            kernel.scatter_add_(1,index,weight)
    otf=torch.fft.rfft2(kernel.reshape(-1,fft_side,fft_side))
    reg=regularizer.clamp(.003,.40)
    gain=(1+reg)*otf.conj()/(otf.abs().square()+reg)
    inverse=torch.fft.irfft2(torch.fft.rfft2(blocks)*gain[:,None],s=(fft_side,fft_side))
    keep=inverse[:,:,margin:-margin,margin:-margin].reshape(B,(H+bottom)//core,(W+right)//core,C,core,core)
    return keep.permute(0,3,1,4,2,5).reshape(B,C,H+bottom,W+right)[:,:,:H,:W]

class WienerHint(nn.Module):
    def __init__(self):
        super().__init__();self.reg=nn.Parameter(torch.tensor(.045))
    def forward(self,img,guide):
        return (wiener_image(img,guide,self.reg)-img).clamp(-.6,.6)
