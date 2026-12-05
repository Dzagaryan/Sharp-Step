"""A small multiscale, fully convolutional image-residual model."""
import torch
from torch import nn
import torch.nn.functional as F

class Residual(nn.Module):
    def __init__(self,channels,dilation=1):
        super().__init__()
        self.conv1=nn.Conv2d(channels,channels,3,padding=dilation,dilation=dilation)
        self.conv2=nn.Conv2d(channels,channels,3,padding=1)
    def forward(self,x):
        return x+.35*self.conv2(F.leaky_relu(self.conv1(x),.1))

class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry=nn.Conv2d(8*4,20,3,padding=1)
        self.level1=Residual(20)
        self.down=nn.Conv2d(20,32,3,stride=2,padding=1)
        self.deep=nn.Sequential(Residual(32),Residual(32,dilation=2),Residual(32))
        self.up=nn.Conv2d(32,20*4,1)
        self.fuse=Residual(20)
        self.head=nn.Conv2d(20,3*4,3,padding=1)
        nn.init.normal_(self.head.weight,std=.001)
        nn.init.zeros_(self.head.bias)
    def forward(self,raw,photon,gyro):
        x=torch.cat((raw-.5,photon-.5,gyro),dim=1)
        fine=self.level1(F.leaky_relu(self.entry(F.pixel_unshuffle(x,2)),.1))
        coarse=self.deep(F.leaky_relu(self.down(fine),.1))
        bridge=F.pixel_shuffle(self.up(coarse),2)
        high=self.fuse(fine+bridge[:,:,:fine.shape[2],:fine.shape[3]])
        return photon+F.pixel_shuffle(self.head(high),2)
