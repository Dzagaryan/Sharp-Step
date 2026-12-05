"""Compute only one registered comparison arm. This process never opens primary scoring outputs."""
import argparse
from pathlib import Path
import sys
import time
import json
import hashlib
import numpy as np
from skimage.metrics import structural_similarity
import torch
HERE=Path(__file__).resolve().parent;BASE=HERE.parents[1]
sys.path.insert(0,str(BASE))
from shared import gyro_maps,read,save,digest,fingerprint
from inference import restore,load
def run(root):
    meta=read(HERE/'FROZEN.json');wp=BASE/'models/71103-gyro.pt'
    assert digest(wp)==meta['model_sha256']
    torch.set_num_threads(1)
    net=load(wp)
    out=HERE/'rows';rgb_store=HERE/'rgb';out.mkdir(exist_ok=True);rgb_store.mkdir(exist_ok=True)
    todo=[f'{q:03}' for q in range(1,91)]
    while todo:
        working=False
        for k in todo.copy():
            dest=out/f'{k}.json'
            if dest.exists():todo.remove(k);continue
            state=root/'outcomes'/f'{k}.json'
            if not state.is_file():continue
            outcome=read(state)
            if outcome['status']=='zero_observations':
                assert outcome['eligible_frames'] in (0,[]);save(dest,[]);todo.remove(k);working=True;continue
            assert outcome['status'] in ('complete','native_reset_prefix')
            obs=root/'frames'/f'{k}.npz';motion=root/'motion'/f'{k}.npz'
            if not obs.is_file() or not motion.is_file():continue
            with np.load(obs) as z:ids=z['frame_id'].astype(int);raw=z['noisy'];ref=z['sharp']
            n=outcome['eligible_frames']
            if isinstance(n,int):assert len(ids)==n
            else:np.testing.assert_array_equal(np.sort(ids),np.sort(n))
            with np.load(motion) as z:ts=z['time_s'].reshape(-1);omega=z['imu'];cts=z['reference_s'].reshape(-1)
            if omega.ndim==3 and omega.shape[0]==1:omega=omega[0]
            if len(cts)>int(ids.max()) and np.allclose(cts[ids],(ids+.5)/30,atol=1e-7,rtol=0):centers=cts[ids]
            else:np.testing.assert_allclose(cts,(ids+.5)/30,atol=1e-7,rtol=0);centers=cts
            rot=omega[:,:3][:,[1,2,0]]*np.array([-1.,-1.,1.]);ready=centers+.010
            guide=gyro_maps(dict(live_measured=ts,live_delivered=ts,live_imu=rot,gs_ready=ready,reference_s=centers),'live','gs',(.020,0),(216,384))
            rr=[];frames=[]
            for j,i in enumerate(ids):
                result=restore(net,raw[j],guide[j]);frames.append(result)
                d=np.square(result.astype('f8')-ref[j])
                db=lambda v:float(-10*np.log10(max(float(v.mean()),1e-14)/255**2))
                rr.append(dict(frame=int(i),source_noisy_sha=fingerprint(raw[j]),source_sharp_sha=fingerprint(ref[j]),
                               guide_sha=fingerprint(guide[j]),methods=dict(inverse_weighted=dict(psnr=db(d),crop8=db(d[8:-8,8:-8]),
                               ssim=float(structural_similarity(result,ref[j],channel_axis=2,data_range=255)),mse=float(d.mean()),
                               sse=float(d.sum()),n=int(d.size),rgb_sha256=fingerprint(result)))))
            tmp=rgb_store/(k+'.partial')
            with tmp.open('wb') as f:np.savez_compressed(f,frame_id=ids,inverse_weighted=np.stack(frames))
            tmp.replace(rgb_store/(k+'.npz'));save(dest,rr);todo.remove(k);working=True
            print('committed',k,flush=True)
        if todo and not working:time.sleep(3)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);run(p.parse_args().root.resolve())
