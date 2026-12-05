"""Reproduce the exact camera crops with the five distinct causal full-frame parents."""
import os
import sys
import tarfile
import time
import cv2
import numpy as np
from paths import HERE, PARENT, DESIGN, MISSIONS, module

acq = module('matched_camera_acquire', PARENT/'acquire.py')


def prepare(mission):
    serial = MISSIONS.index(mission)
    attrs, _ = acq.read(acq.CACHE/mission,'hdr_front',['timestamp'])
    K = np.array(attrs['camera_info']['K'], dtype=float).reshape(3,3)
    K[:2] /= 4
    K[:2,2] -= .375
    X,Y = cv2.fisheye.initUndistortRectifyMap(K,np.array(attrs['camera_info']['D']),np.eye(3),K,(480,320),cv2.CV_32FC1)
    X,Y = X[52:268,48:432],Y[52:268,48:432]
    with tarfile.open(acq.CACHE/mission/'hdr_frames.tar') as arch:
        for start in DESIGN['train']:
            root=HERE/'patches'/mission
            root.mkdir(parents=True,exist_ok=True)
            out=root/f'{start}.npy'
            if out.exists():
                continue
            frames=[]
            for i in range(start,start+12):
                blob=arch.extractfile(f'hdr_front/{i:06d}.jpeg').read()
                rgb=cv2.imdecode(np.frombuffer(blob,'u1'),cv2.IMREAD_COLOR)[:,:,::-1].astype('f4')/255.
                lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
                frames.append(cv2.remap(cv2.resize(lin,(480,320),interpolation=cv2.INTER_AREA),X,Y,cv2.INTER_LINEAR))
            signal=np.stack(frames).clip(0,1)
            rawsites=np.stack([acq.mosaic(v) for v in signal])
            with np.load(PARENT/'data/train'/mission/f'{start}.npz') as ar:
                archived=ar['x']; yref=ar['y']; metadata=ar['meta']
            tmp=out.with_suffix('.tmp.npy')
            patches=np.lib.format.open_memmap(tmp,mode='w+',dtype='u1',shape=(360,5,40,40,3))
            val=dict(sharp=acq.to8(signal*255))
            j=0
            for l,ms in acq.LEVELS:
                dose=l*ms/8
                rng,_,crops=[np.random.default_rng(s) for s in np.random.SeedSequence([931145,serial,start,l]).spawn(3)]
                value=(rng.poisson(rawsites*dose)+rng.normal(0.,3.,rawsites.shape))/dose
                raw12=np.rint(128+3840*value).clip(0,4095).astype('u2')
                raw=acq.to8((raw12.astype('f4')-128)*255/3840)
                bil=np.stack([cv2.cvtColor(a,cv2.COLOR_BayerRGGB2RGB) for a in raw])
                val[f'raw_{l}']=raw12
                for i in range(12):
                    ids=np.clip(np.arange(i-4,i+1),0,11)
                    for _ in range(10):
                        x=int(crops.integers(87))*4; y=int(crops.integers(45))*4
                        loc=np.s_[y:y+40,x:x+40]
                        assert np.array_equal(metadata[j],[l,ms])
                        assert np.array_equal(signal[i][loc].astype('f2'),yref[j])
                        assert np.array_equal(acq.mosaic(archived[j,:,:,:3]),raw[i][loc])
                        patches[j]=bil[ids,y:y+40,x:x+40]
                        j+=1
            assert j==len(archived)
            del patches
            if start in (148,612):
                vroot=HERE/'development'/mission
                vroot.mkdir(parents=True,exist_ok=True)
                np.savez(vroot/f'{start}.tmp.npz',**val)
                (vroot/f'{start}.tmp.npz').replace(vroot/f'{start}.npz')
            tmp.replace(out)
        print('matched',mission,flush=True)

if __name__=='__main__':
    cv2.setNumThreads(1)
    lanes=int(sys.argv[2]); lane=int(sys.argv[1])
    for m in MISSIONS[lane::lanes]:
        prepare(m)
