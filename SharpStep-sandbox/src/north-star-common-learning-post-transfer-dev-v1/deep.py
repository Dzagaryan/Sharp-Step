"""Frozen original author HDF5, independent full-frame CPU inference."""
from pathlib import Path
import argparse,sys,time,os,hashlib,json
import numpy as np
import torch
D=Path(__file__).resolve().parent;R=D.parent
sys.path.insert(0,str(R/'north-star-published-fast-optics-v1'))
from infer import DeepGyro,PUB,network_input,absolute,FP,read
BOARD=R/'north-star-common-landmark-optics-dev-v1';NAT=R/'north-star-fast-turn-preview-optics-dev-v1'
def main(cpu,idx,count,repeat):
    os.sched_setaffinity(0,{cpu});torch.set_num_threads(1);torch.set_num_interop_threads(1)
    path=PUB/'DeepBlind.hdf5';expected=read(R/'go2-published-baselines.uqFOEQkd/comparisons.json')['provenance']['weights_sha256']['DeepBlind.hdf5']
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected
    model=DeepGyro(path).to('cpu',memory_format=torch.channels_last).eval()
    keys=[(s['clip_id'],stage,ms) for s in read(R/'north-star-fast-turn-preview-physics-dev-v1/design.json')['clips'] for ms in (8,20) for stage in ('board','natural')]
    out=D/('deep-repeat' if repeat else 'deep');out.mkdir(exist_ok=True)
    with torch.inference_mode():
        model(network_input(np.full((216,384,3),127,'u1')))
        for ix,(case,stage,ms) in enumerate(keys):
            if ix%count!=idx:continue
            name=f'{case}_{stage}_{ms}';seq=np.load((BOARD if stage=='board' else NAT)/'images'/case/('raw'+str(ms)+'.npy'),mmap_mode='r')
            seq=seq if stage=='board' else seq[48:60]
            imgs=[];meta=[]
            for f,im in enumerate(seq[:1] if repeat else seq,48):
                assert im.shape==(216,384,3) and im.dtype==np.uint8
                beg=time.perf_counter_ns();inp=network_input(im);x=model(inp)[0].permute(1,2,0).contiguous().numpy();u=absolute(x);end=time.perf_counter_ns()
                assert x.shape==im.shape and np.isfinite(x).all()
                imgs.append(u);meta.append(dict(frame=f,src=FP(im),float=FP(x),rgb=FP(u),digital_ms=(end-beg)*1e-6))
            if repeat:
                orig=np.load(D/'deep'/(name+'.npy'),mmap_mode='r');np.testing.assert_array_equal(imgs[0],orig[0])
                assert meta[0]['float']==read(D/'deep'/(name+'.json'))['frames'][0]['float']
            else:np.save(out/(name+'.npy'),np.stack(imgs))
            (out/(name+'.json')).write_text(json.dumps(dict(case=case,stage=stage,ms=ms,torch=torch.__version__,device='cpu',cpu=cpu,threads=1,frames=meta,weight_sha256=expected),sort_keys=True,indent=1)+'\n')
            print(name,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cpu',type=int);p.add_argument('idx',type=int);p.add_argument('count',type=int);p.add_argument('--repeat',action='store_true');a=p.parse_args();main(a.cpu,a.idx,a.count,a.repeat)
