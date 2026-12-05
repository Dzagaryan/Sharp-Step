"""Frozen low-level experiment. No future samples, camera transforms or branch identifiers enter forecast()."""
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent

class Observer:
    def __init__(self,weights_path=HERE/'weights.npz',actor_path=HERE.parents[2]/'assets/go2-rough/policy.pt'):
        torch.set_num_threads(1)
        self.actor=torch.nn.Sequential(torch.nn.Linear(235,512),torch.nn.ELU(),torch.nn.Linear(512,256),torch.nn.ELU(),
                                       torch.nn.Linear(256,128),torch.nn.ELU(),torch.nn.Linear(128,12)).eval()
        w=torch.load(actor_path,map_location='cpu',weights_only=True)['actor_state_dict']
        self.actor.load_state_dict({k.removeprefix('mlp.'):v for k,v in w.items() if k.startswith('mlp.')})
        with np.load(weights_path) as f: self.w={k:f[k] for k in f}
        self.offset=np.array([.15,0,.15])
    @torch.inference_mode()
    def proposal(self,state,scale,default,order):
        a=self.actor(torch.from_numpy(np.asarray(state,dtype=np.float32))[None])
        return (a*torch.as_tensor(scale)+torch.as_tensor(default))[0,torch.as_tensor(order)].numpy()
    def forecast(self,state,previous,imu9,joint_minus20,forces4,foot_now,scale,default,order,actual=None):
        """Inputs end at T. Array rows count backward at 5 ms. None implements the assigned 50:50 prior."""
        proposal=self.proposal(state,scale,default,order)
        if actual is None:
            fraction=.5
        elif np.array_equal(actual,proposal):
            fraction=0.
        elif np.array_equal(actual,previous):
            fraction=1.
        else:
            raise ValueError('Actuator output outside the two enrolled interventions')
        state=np.asarray(state,dtype=float);imu=np.asarray(imu9);forces=np.asarray(forces4)
        assert imu.shape==(9,6) and forces.shape==(4,4)
        contact=np.clip(forces[-1]/55.,0,1)
        support=np.clip(forces.mean(0)/55.,0,1)
        d=(previous-proposal).astype(float)
        cm=np.r_[state[:48],proposal,d,contact,support,imu[-1],imu[-3],imu[-5],imu[-9],joint_minus20,np.asarray(foot_now).reshape(12)]
        v=np.r_[state[:3]+np.cross(imu[-1,:3],self.offset),imu[-1,:3]]
        output={}
        for h in (4,10):
            k=str(h)
            nominal=v*h*.005+cm@self.w[k+'_common_weights']+self.w[k+'_common_intercept']
            delta=d@self.w[k+'_residual_weights']+self.w[k+'_residual_intercept']
            output[h*5]=nominal+fraction*delta
        return output
    @staticmethod
    def projected(pose,rays):
        v=Rotation.from_rotvec(pose[3:]).inv().apply(np.asarray(rays)-pose[:3])
        return np.stack((96-120*v[:,1]/v[:,0],54-120*v[:,2]/v[:,0]),axis=-1)
