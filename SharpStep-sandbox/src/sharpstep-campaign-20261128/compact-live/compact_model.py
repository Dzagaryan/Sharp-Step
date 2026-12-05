"""Exact frozen student with the foreground camera filter supplied as a shared input."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from numba import njit
import torch

HERE = Path(__file__).resolve().parent
PORT = HERE.parent/'student-restoration/portable'
sys.path.insert(0,str(PORT))
from student_model import Student
from scorer import as_rgb_array, as_rgb_tensor
from deepgyro_ref import camera_matrix

H, W = 216, 384
K = camera_matrix(H, W)
KI = np.linalg.inv(K)
STEP = .020/H
REL = np.arange(H+1)*STEP

@njit(cache=True)
def integrate(rates, intervals):
    a,b,c,d = 1.,0.,0.,0.
    for i,dt in enumerate(intervals):
        x,y,z = rates[i,0], rates[i,1], rates[i,2]
        aa = a-.5*(b*x+c*y+d*z)*dt
        bb = b+.5*(a*x+c*z-d*y)*dt
        cc = c+.5*(d*x+a*y-b*z)*dt
        dd = d-.5*(c*x-b*y-a*z)*dt
        n = np.sqrt(aa*aa+bb*bb+cc*cc+dd*dd)
        a,b,c,d = aa/n,bb/n,cc/n,dd/n
    return np.array([[a*a+b*b-c*c-d*d,2*(b*c-a*d),2*(b*d+a*c)],
                     [2*(b*c+a*d),a*a+c*c-b*b-d*d,2*(c*d-a*b)],
                     [2*(b*d-a*c),2*(c*d+a*b),a*a+d*d-b*b-c*c]])
@njit(cache=True)
def project(hom):
    out = np.empty((2,H,W),np.uint8)
    for y in range(H):
        for x in range(W):
            z = hom[2,0]*x+hom[2,1]*y+hom[2,2]
            u = np.rint((hom[0,0]*x+hom[0,1]*y+hom[0,2])/z-x)
            v = np.rint((hom[1,0]*x+hom[1,1]*y+hom[1,2])/z-y)
            if v>0:
                u,v=-u,-v
            out[0,y,x],out[1,y,x]=int(u+128)%256,int(v+128)%256
    return out

def guide(times, flu, center):
    tt = np.asarray(times,dtype='f8')
    rate = np.asarray(flu)
    assert len(tt)>=2 and tt[-1] <= center+.010+1e-10 and np.allclose(np.diff(tt),.005,atol=1e-10,rtol=0)
    query = center-.010+REL
    gyro = rate[:,[1,2,0]]*np.array([-1.,-1.,1.])
    interp = np.stack([np.interp(query,tt,column) for column in gyro.T],axis=-1)
    end = integrate(interp,np.diff(query))
    return project(K@ end @ KI)

class Decoder:
    def __init__(self, mode):
        self.mode = mode
        key = {'RGB':'rgb','Gyro':'candidate'}[mode]
        weights = PORT/(key+'.pt')
        expected=json.loads((PORT/'FROZEN.json').read_text())['weights'][key]['sha256']
        assert hashlib.sha256(weights.read_bytes()).hexdigest()==expected
        self.net=Student().to(memory_format=torch.channels_last)
        self.net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
        self.net.eval()

    @torch.inference_mode()
    def apply(self,raw,photon,g):
        raw_t,base_t=as_rgb_tensor(raw),as_rgb_tensor(photon)
        gg=torch.from_numpy(np.ascontiguousarray(g)).float().unsqueeze(0)
        field=torch.zeros_like(gg) if self.mode=='RGB' else ((gg-128)/8).clamp(-4,4).contiguous(memory_format=torch.channels_last)
        return as_rgb_array(self.net(raw_t,base_t,field))
