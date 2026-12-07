"""Sensor-only and command-assisted rotations corresponding to the same finite-depth path."""
import numpy as np
import torch
from prospective import Stream
from study_data import HERE, ARMS, FLAGS, IDENTITY, motion_maps, predictor

class OpticalStream(Stream):
    def __init__(self,name,role=None):
        super().__init__(name,role)
        self.rot=[];self.cmd_rot=[]
        root=HERE/name
        for r in self.routes:
            key=r.r["key"]
            with np.load(root/"coldstart"/(key+".npz")) as early,np.load(root/"dataset"/key/"features.npz") as data:
                inputs=[np.concatenate((early[k],data[k])) for k in ("s","c","gyro")]
                for path,flags in ((self.rot,FLAGS["off"]),(self.cmd_rot,FLAGS["on"])):
                    pose=predictor("feature",-1)(*inputs,flags)
                    pose[:,:,:3]=0;path.append(motion_maps(pose,False))
    def numbered_batch(self,keys,arm,mode,extended):
        args,ref=super().altered_batch(keys,arm,mode)
        if not extended:return args,ref
        x,xy,p,s,c=args
        if not ARMS[arm][0] or mode=="no_trajectory":r=np.repeat(IDENTITY[None],len(keys),0)
        elif mode=="donor_path":
            donors=[self.path_donors[i][j] for i,j in keys];r=np.stack([self.rot[i][j] for i,j in donors])
        else:
            rot=self.cmd_rot if mode=="commands_in_predictor" else self.rot
            r=np.stack([rot[i][j] for i,j in keys])
        return (x,xy,torch.stack((p,torch.as_tensor(r,device=p.device)),1),s,c),ref
