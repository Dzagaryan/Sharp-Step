"""Cache frozen original teacher and guide targets on TRAIN only before optimization."""
import argparse
import time
import numpy as np
import torch
from shared import *

@torch.inference_mode()
def generate(key,net):
    raw,sharp,g=frames_and_guide(key)
    rr=record(key)
    j=4;poison=rr['live_imu'].copy();poison[rr['live_delivered']>rr['gs_ready'][j]+1e-10]=1234
    pert=dict(rr,reference_s=rr['reference_s'][j:j+1],gs_ready=rr['gs_ready'][j:j+1],live_imu=poison)
    assert np.array_equal(field(pert)[0],g[j])
    teach=[];base=[]
    for i in range(len(raw)):
        teach.extend(uint8(net(published_tensors(raw[i:i+1],g[i:i+1]))))
        base.append(photon(raw[i]))
    teach=np.stack(teach);base=np.stack(base)
    dest=HERE/'cache'/f'{key}.npz'
    tmp=dest.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez(f,frame_id=IDS,gyro=g,teacher=teach,photon=base,
        noisy_sha=fingerprint(raw),sharp_sha=fingerprint(sharp),guide_sha=fingerprint(g))
    tmp.replace(dest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=['train','validation'])
    p.add_argument('--threads',type=int,default=3);args=p.parse_args()
    if args.split=='validation':
        assert all((HERE/'models'/f'{s}-{m}.pt').exists() for s in SEEDS for m in MODES),'VAL after six frozen checkpoints'
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    net=teacher();(HERE/'cache').mkdir(exist_ok=True)
    pending=[k for k in routes(args.split) if not (HERE/'cache'/f'{k}.npz').is_file()]
    while pending:
        ready=[k for k in pending if (AREA/'frames'/f'{k}.npz').is_file()]
        if not ready:
            time.sleep(2);continue
        for k in ready:
            generate(k,net)
            pending.remove(k)
            print(k,flush=True)
