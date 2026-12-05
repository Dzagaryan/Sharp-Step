"""Matched-clock published competitors and two counterbalanced runtime passes."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch

from queue_benchmark import run,Replay,CORPUS,PREDICTIONS,RUN,load_network,rays,FastGSDecoder,ResidualWienerDecoder,ROOT,OUT
from restoration_gs import PUBLISHED
from score_restoration_gs import loaded


class Published:
    def __init__(self):
        self.networks=loaded('published')
        from published import gyro_maps
        self.gyro_maps=gyro_maps
        self.clips={}
        for k in ('01','09'):
            with np.load(CORPUS/'motion'/f'{k}.npz') as a:
                t=a['time_s'][::20]
                sensor=a['imu'][::20][:,[1,2,0,4,5,3]]*np.array([-1,-1,1,-1,-1,1])
                self.clips[k]=(a['reference_s'],t,sensor)

    def input(self,clip,i,name):
        if name=='deepblind':
            return None
        centers,t,values=self.clips[clip]
        cutoff=centers[i]+.010
        n=np.searchsorted(t+.020,cutoff+1e-10,side='right')
        if n<2:return np.zeros((1,2,216,384),np.float32)
        d={'reference_s':centers[i:i+1],'blur_only_ready':[cutoff],
           'sparse_measured':t[:n],'sparse_delivered':t[:n]+.020,'sparse_imu':values[:n]}
        return self.gyro_maps(d,'sparse','blur_only',(.020,0),(216,384))

    def apply(self,name,img,field):
        with torch.inference_mode():
            x=torch.from_numpy(img).permute(2,0,1).unsqueeze(0).float().div_(255)
            if field is not None:x=torch.cat((x,torch.from_numpy(field).float()/255),dim=1)
            result=self.networks[name](x.contiguous(memory_format=torch.channels_last))
            return result[0].clamp_(0,1).mul_(255).round_().byte().permute(1,2,0).contiguous().numpy()


if __name__=='__main__':
    torch.set_num_threads(4);cv2.setNumThreads(1)
    with np.load(CORPUS/'frames/09.npz') as a:raw=a['blur_20ms']
    with np.load(CORPUS/'frames/01.npz') as a:warm=a['blur_20ms']
    net=load_network(RUN/'shared.pt');f=FastGSDecoder();w=ResidualWienerDecoder();grid=rays();pub=Published()
    left=[('fast','S_joint'),('calibrated_wiener','C_joint'),('cnn','S_joint'),('deepblind','video'),('deepgyro_adapted','imu'),
          ('cnn','C_joint'),('calibrated_wiener','S_joint'),('fast','C_joint')]
    results={'scope':'Two matched real-time repeats for every arm in a fixed forward and reverse order. OMP/BLAS 1; PyTorch 4, OpenCV 1, host has 32 logical CPUs and concurrent Isaac/render workers. CPU input is in memory. For DeepGyro 10Hz IMU +20ms; startup when <2 delivered packets uses zero motion map; original helper builds every full pixel field inside timed path.',
             'cpu':'Intel i9-14900KF','torch_version':torch.__version__,'gpu_available':torch.cuda.is_available(),
             'weights_sha256':{str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in (
                OUT/'fast-weights.npy',RUN/'shared.pt',OUT.parent/'north-star-motion-dev-v1/gs-residual-model.json',
                PUBLISHED/'DeepBlind.hdf5',PUBLISHED/'DeepGyro.hdf5',PUBLISHED/'DeepGyro-Go2.pt')},'arms':[]}
    for rep,order in enumerate([left,left[::-1]],1):
        for name,arm in order:
            row=run(name,arm,raw,warm,net,f,w,grid,pub if name.startswith('deep') else None)
            results['arms'].append(row|{'repeat':rep})
            print(rep,name,arm,row['dropped'],round(row['center_to_output_ms']['p95'],2),flush=True)
            dest=OUT/'timing-counterbalanced.json'
            tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(results,indent=2)+'\n');tmp.replace(dest)
