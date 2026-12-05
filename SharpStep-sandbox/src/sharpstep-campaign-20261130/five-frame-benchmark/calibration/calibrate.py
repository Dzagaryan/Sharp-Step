from pathlib import Path
import cv2
import importlib.util
import json
import os
import sys
import time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE))
training_source=importlib.util.spec_from_file_location("five_frame_training",BASE/"train.py")
bench=importlib.util.module_from_spec(training_source);training_source.loader.exec_module(bench)
import patches
LEVELS=((50,20),(200,12),(1000,8))
SOURCE=BASE.parent/'causal-frame-fusion/independent'

def initialize(mode):
    net=bench.FiveFrames(mode=='centered').to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(BASE/'weights'/mode/'step-4000.pt',map_location='cpu',weights_only=True))
    return net.eval()

def prep(raw,mode,j):
    ids=np.clip(j+np.arange(5)-(2 if mode=='centered' else 4),0,len(raw)-1)
    return torch.from_numpy(raw[ids].copy()).permute(0,3,1,2).float().div_(255.)

def input_block(raw,l,ms,mode,f):
    v=prep(raw,mode,f)[None];meta=torch.tensor([[l,ms]],dtype=torch.float32)
    return v,bench.sigma_map(v,meta)

@torch.inference_mode()
def calibrate(mode):
    # Recompute normalization on representative TRAIN-only camera fields.
    folder=HERE/'weights'/mode;folder.mkdir(parents=True,exist_ok=True)
    jobs=patches.jobs()
    for l,ms in LEVELS:
        path=folder/f'{l}.pt'
        if path.exists():
            continue
        model=initialize(mode).train()
        for layer in model.modules():
            if isinstance(layer,torch.nn.BatchNorm2d):
                layer.reset_running_stats();layer.momentum=None
        rng=np.random.default_rng(70519);order=rng.permutation(len(jobs))
        for t in range(0,len(order),3):
            batch=[]
            for idx in order[t:t+3]:
                name,paths=jobs[int(idx)];img=paths[int(rng.integers(len(paths)))][0]
                with np.load(img) as item:
                    x=prep(item[f'raw_{l}_{ms}'][-12:],mode,int(rng.integers(2,10)))
                # Full width and height distributions represented by larger training views.
                y=int(rng.integers(0,216-128+1));xx=int(rng.integers(0,384-160+1))
                batch.append(x[:,:,y:y+128,xx:xx+160])
            v=torch.stack(batch);meta=torch.tensor([[l,ms]],dtype=torch.float32).repeat(len(v),1)
            model(v,bench.sigma_map(v,meta))
        torch.save(model.eval().state_dict(),path)
        print('calibrated',mode,l,flush=True)

@torch.inference_mode()
def output(model,raw,l,ms,mode,j,tiled):
    v,sig=input_block(raw,l,ms,mode,j)
    if not tiled:
        out=model(v,sig)[0]
    else:
        _,k,c,h,w=v.shape;assert h%24==0 and w%24==0
        # The input encoder handles each 40x40 patch as in training;
        # assemble only its central 24x24 once.
        padded=torch.nn.functional.pad(v[0],(8,8,8,8),mode='reflect')
        out=torch.empty(3,h,w);keys=[(y,x) for y in range(0,h,24) for x in range(0,w,24)]
        for a in range(0,len(keys),12):
            coords=keys[a:a+12];b=torch.stack([padded[:,:,y:y+40,x:x+40] for y,x in coords])
            meta=torch.tensor([[l,ms]],dtype=torch.float32).repeat(len(b),1)
            pred=model(b,bench.sigma_map(b,meta))
            for val,(y,x) in zip(pred,coords):
                out[:,y:y+24,x:x+24]=val[:,8:32,8:32]
    return out.mul(255).round().clamp(0,255).byte().permute(1,2,0).contiguous().numpy()

def psnr(a,b):
    mse=np.mean((a.astype('f4')-b.astype('f4'))**2)
    return float(10*np.log10(255**2/max(mse,1e-12)))

def validate(mode):
    dest=HERE/'val'/mode;dest.mkdir(parents=True,exist_ok=True)
    stock=initialize(mode);cal={l:initialize(mode) for l,ms in LEVELS}
    for l,m in cal.items():
        m.load_state_dict(torch.load(HERE/'weights'/mode/f'{l}.pt',map_location='cpu',weights_only=True))
    specs=json.loads((SOURCE/'design.json').read_text())['clips'][30:]
    for clip in specs:
        key=clip['clip_id'];p=dest/(key+'.json')
        if p.exists():
            continue
        rows={}
        for start in json.loads((SOURCE/'images'/key/'complete.json').read_text())['windows']:
            with np.load(SOURCE/'images'/key/f'{start}.npz') as ar:
                gt=ar['sharp'][-12:][6];rows[start]={}
                for l,ms in LEVELS:
                    raw=ar[f'raw_{l}_{ms}'][-12:]
                    rows[start][l]={name:psnr(output(m,raw,l,ms,mode,6,t),gt) for name,m,t in [('stock',stock,False),('calibrated',cal[l],False),('tiled',stock,True)]}
        p.write_text(json.dumps(rows)+'\n');print('val',mode,key,flush=True)
    vals=[json.loads(f.read_text()) for f in sorted(dest.glob('*.json'))];assert len(vals)==15
    avg={l:{op:np.mean([np.mean([row[str(l)][op] for row in route.values()]) for route in vals]) for op in ('stock','calibrated','tiled')} for l,ms in LEVELS}
    selected=max(avg[50],key=avg[50].get)
    (HERE/f'selection-{mode}.json').write_text(json.dumps(dict(mode=mode,selected=selected,averages=avg),indent=1)+'\n')

if __name__=='__main__':
    mode=sys.argv[1];cores=(0,2) if mode=='causal' else (4,6)
    os.sched_setaffinity(0,set(cores));torch.set_num_threads(2);cv2.setNumThreads(1)
    calibrate(mode);validate(mode)
