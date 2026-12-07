"""Supply rotation-only and finite-depth homographies from one unchanged predicted SE(3) trajectory."""
import numpy as np
import torch
from study_data import Inputs, HERE, ARMS, FLAGS, IDENTITY, motion_maps, predictor

class GeometryInputs(Inputs):
    def __init__(self, split, oracle_motion=False):
        super().__init__(split)
        self.rotation=[];self.depth=[]
        for i,r in enumerate(self.routes):
            path=r.truth.copy() if oracle_motion else predictor("feature",r.fold)(r.s,r.c,r.g,FLAGS["off"])
            if oracle_motion:self.paths[i]=motion_maps(path,False)
            path[:,:,:3]=0
            self.rotation.append(motion_maps(path,False))
            self.depth.append(np.load(HERE/"geometry-labels"/(r.r["key"]+".npy"),mmap_mode="r"))
    def batch(self,picks,arm,side=None,device="cuda",dropout=None):
        args,ref=super().batch(picks,arm,side,device,dropout)
        full=args[2]
        rotation=np.stack([self.rotation[i][j] if ARMS[arm][0] and (dropout is None or dropout[n][0]) else IDENTITY
                           for n,(i,j,x,y) in enumerate(picks)])
        p=torch.stack([full,torch.as_tensor(rotation,device=device)],1)
        return (*args[:2],p,*args[3:]),ref
    def depth_target(self,picks,side=None):
        arrays=[]
        for i,j,x,y in picks:
            ys=slice(y//2,(y+side)//2 if side else None)
            xs=slice(x//2,(x+side)//2 if side else None)
            arrays.append(self.depth[i][j,ys,xs].astype("f4"))
        return torch.as_tensor(np.stack(arrays),device="cuda")[:,None]
