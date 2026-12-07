"""Full stream with startup placeholders and registered counterfactual input streams."""
import collections
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from study_data import HERE, PREVIOUS, ARMS, FLAGS, IDENTITY, Inputs, motion_maps, predictor
from coldstart import padded
from data import read

class FrameArray:
    def __init__(self, early, later):
        self.early=early;self.later=later
        self.shape=(len(early)+len(later),*later.shape[1:])
    def __getitem__(self,key):
        j,*rest=key if isinstance(key,tuple) else (key,)
        if j<len(self.early):return self.early[(j,*rest)]
        return self.later[(j-len(self.early),*rest)]

class Stream(Inputs):
    def __init__(self, name="prospective-1", role=None):
        root=HERE/name
        self.routes=[];self.paths=[];self.commands=[];self.sensors=[];self.keys=[]
        self.command_paths=[];self.late=[];self.donor_indices=[]
        with np.load(PREVIOUS.parent/"go2-deblur-multimodal-20261204"/"normalization.npz") as norm:
            sm,sd,cm,cd=[norm[k].reshape(1,10,-1) for k in ("sm","sd","cm","cd")]
        specs=[r for r in read(root/"routes.json") if role is None or r["split"]==role]
        for i,spec in enumerate(specs):
            key=spec["key"];d=root/"dataset"/key
            with np.load(root/"coldstart"/(key+".npz")) as early,np.load(d/"features.npz") as data:
                rgb=FrameArray(early["x"],np.load(d/"raw.npy",mmap_mode="r"))
                ref=FrameArray(early["y"],np.load(d/"sharp.npy",mmap_mode="r"))
                s,c,g=[np.concatenate((early[k],data[k])) for k in ("s","c","gyro")]
                n=len(c);assert n==150 and rgb.shape[0]==n
                route=SimpleNamespace(x=rgb,y=ref,r=dict(spec,ids=list(range(n))))
                self.routes.append(route)
                self.sensors.append(np.clip((s-sm)/sd,-8,8).astype("f4"))
                self.commands.append(np.clip((c-cm)/cd,-8,8).astype("f4"))
                self.paths.append(motion_maps(predictor("feature",-1)(s,c,g,FLAGS["off"]),False))
                self.command_paths.append(motion_maps(predictor("feature",-1)(s,c,g,FLAGS["on"]),False))
                self.keys.extend((i,j) for j in range(n))
                rec=padded(spec)
                evt=rec.event; assert evt is not None
                # Independently change the observer receipt time of the same delivered payload.
                rec.event=copy.deepcopy(evt);rec.event["sim_s"]+=.25
                from data import command_history
                ctr=(np.arange(n)+.5)/30
                late=command_history(rec.z,ctr+.010,rec.event)
                assert np.array_equal(late[:,:,:17],c[:,:,:17])
                self.late.append(np.clip((late-cm)/cd,-8,8).astype("f4"))
        # Match donor commands using route-level amplitudes, disallow same family; no RGB metrics.
        by_id={c["clip_id"]:c for c in read(root/"design.json")["clips"]}
        clips=[by_id[r["key"]] for r in specs]
        for i,c in enumerate(clips):
            yaw=c["packet"]["yaw_rad_s"]
            def amp(k):
                w=np.asarray(k["command_waypoints"])
                return np.r_[np.max(np.abs(w[:,1:4]),axis=0),abs(k["packet"]["yaw_rad_s"])]
            candidates=[j for j,k in enumerate(clips) if k["family"]!=c["family"] and k["branch"]==c["branch"]]
            opposite=[j for j in candidates if yaw*clips[j]["packet"]["yaw_rad_s"]<0]
            self.donor_indices.append(min(opposite or candidates,key=lambda j:float(np.linalg.norm(amp(c)-amp(clips[j])))))
        # Match a different-family trajectory to predicted optical energy, using only
        # sensor-only maps and no simulation labels or comparison scores.
        from models import field
        amps=[]
        for paths in self.paths:
            pts=np.array([[0,0,1],[191.5,107.5,1],[383,0,1],[383,215,1],[0,215,1]])
            uv=np.einsum("ntij,pj->ntpi",paths,pts)
            uv=uv[:,:,:,:2]/uv[:,:,:,2:]
            amps.append(np.linalg.norm(np.diff(uv,axis=1),axis=-1).sum(axis=1).mean(1))
        self.path_donors=[]
        for i,r in enumerate(self.routes):
            other=[a for a,s in enumerate(self.routes) if s.r["family"]!=r.r["family"]]
            flat=np.concatenate([amps[a] for a in other])
            order=np.argsort(flat);ordered=flat[order]
            ids=np.searchsorted(ordered,amps[i]).clip(1,len(flat)-1)
            ids-=np.abs(ordered[ids-1]-amps[i])<=np.abs(ordered[ids]-amps[i])
            ids=order[ids]
            self.path_donors.append([(other[int(k)//150],int(k)%150) for k in ids])

    def altered_batch(self,keys,arm,mode):
        args,ref=self.batch([(i,j,0,0) for i,j in keys],arm)
        x,xy,p,s,c=args
        if mode=="commands_in_predictor":
            p=torch.as_tensor(np.asarray([self.command_paths[i][j] for i,j in keys]),device=x.device)
        elif mode=="donor_path":
            donors=[self.path_donors[i][j] for i,j in keys]
            p=torch.as_tensor(np.asarray([self.paths[a][b] for a,b in donors]),device=x.device)
        elif mode=="late_plan":
            c=torch.as_tensor(np.asarray([self.late[i][j] for i,j in keys]),device=x.device)
        elif mode=="donor_command":
            c=torch.as_tensor(np.asarray([self.commands[self.donor_indices[i]][j] for i,j in keys]),device=x.device)
        elif mode.startswith("no_"):
            if mode=="no_commands":c=torch.zeros_like(c)
            elif mode in ("no_body","no_joint_targets","no_plan"):
                c=c.clone()
                sl={"no_body":slice(0,4),"no_joint_targets":slice(4,17),"no_plan":slice(17,21)}[mode]
                c[:,:,sl]=0
            elif mode=="no_sensors":s=torch.zeros_like(s)
            elif mode=="no_trajectory":p=torch.as_tensor(np.repeat(IDENTITY[None],len(keys),0),device=x.device)
            else:raise ValueError(mode)
        elif mode!="native":raise ValueError(mode)
        return (x,xy,p,s,c),ref
