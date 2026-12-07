"""Preserve registered packet-age and physical-event features lost in the external memory representation."""
import numpy as np
import torch
from torch import nn
from exemplar_model import Gallery,MemorySelector


def extra(hist,prefix):
    h=hist.reshape(len(hist),10,-1)
    if prefix=='s':
        age=h[:,(0,-1),:][:,:,[6,31]].reshape(len(h),4)
        force=h[:,:,32:36]
        v=np.column_stack((age,force[:,-1],np.abs(np.diff(force,axis=1)).max(1)))
    else:
        age=h[:,(0,-1),:][:,:,[3,16]].reshape(len(h),4)
        targets=h[:,-1,4:16]-h[:,0,4:16]
        v=np.column_stack((age,h[:,-1,17:21],h[:,-1,:3]-h[:,0,:3],np.sqrt((targets**2).mean(1))))
    return v.clip(-8,8).astype('f4')


def decoded(gallery,code,prefix):
    d=gallery.data
    return d[prefix+'_mean']+(code*d[prefix+'_scale'])@d[prefix+'_basis'].T


def vector(code,actual,reconstructed,condition):
    if condition=='decoded':addon=reconstructed
    elif condition=='actual':addon=actual
    elif condition=='decoded_age':addon=np.column_stack((reconstructed[:,:4],actual[:,4:]))
    elif condition=='decoded_content':addon=np.column_stack((actual[:,:4],reconstructed[:,4:]))
    else:raise ValueError(condition)
    return np.column_stack((code,addon)).astype('f4')


class HistorySelector(MemorySelector):
    def __init__(self):
        super().__init__()
        self.sensor_skip=nn.Linear(12,12,bias=False)
        self.command_skip=nn.Linear(12,12,bias=False)
        for layer in (self.sensor_skip,self.command_skip):nn.init.zeros_(layer.weight)

    def forward(self,v,donors,q,keys,enabled):
        def adapt(seq):
            return (seq[0],seq[1][...,:12]+self.sensor_skip(seq[1][...,12:]),
                    seq[2][...,:12]+self.command_skip(seq[2][...,12:]))
        return super().forward(v,donors,adapt(q),adapt(keys),enabled)
