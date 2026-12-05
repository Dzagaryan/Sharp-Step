from pathlib import Path
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0,str(BASE/'fast-restoration'))
from fast import FastRestore

INIT = BASE/'cfa-restoration/weights/cfa/step-4000.pt'
STEPS = 1600


def load_data(fold):
    if fold == 'procedural':
        rows = []
        for p in sorted((BASE/'cfa-restoration/patches').glob('*/complete.json')):
            values = [np.load(p.parent/f'{k}.npy',mmap_mode='r') for k in ('cfa','y','settings')]
            rows.append(dict(x=values[0], y=values[1], meta=values[2]))
        assert len(rows) == 30
        return rows
    missions = sorted(json.loads((BASE/'camera-domain-training/folds.json').read_text())[fold])
    samples = []
    for mission in missions:
        root = HERE/'data/train'/mission
        while len(list(root.glob('[0-9]*.npz'))) != 12 or list(root.glob('*.tmp.npz')):
            time.sleep(2)
        chunks = []
        for p in sorted(root.glob('*.npz')):
            with np.load(p) as a:
                chunks.append({k:a[k] for k in a})
        samples.append({k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]})
    return samples


def train(fold):
    cores = {'train':(2,3),'holdout':(4,5),'procedural':(6,7)}[fold]
    os.sched_setaffinity(0,set(cores))
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(931071)
    rng = np.random.default_rng(864721)
    data = load_data(fold)
    targets = ('y',) if fold == 'procedural' else ('y','n2n')
    nets,opts,schedules = {},{},{}
    for t in targets:
        model = FastRestore().to(memory_format=torch.channels_last)
        model.load_state_dict(torch.load(INIT,map_location='cpu',weights_only=True))
        nets[t] = model
        opts[t] = torch.optim.AdamW(model.parameters(),lr=.00048,weight_decay=.0001)
        schedules[t] = torch.optim.lr_scheduler.CosineAnnealingLR(opts[t],STEPS,eta_min=.00004)
    digest = hashlib.sha256()
    begin = time.monotonic()
    for step in range(STEPS):
        observations,levels = [],[]
        labels = {t:[] for t in targets}
        for _ in range(18):
            r = rng.integers(len(data)); one = data[r]
            j = rng.integers(len(one['x']))
            observations.append(one['x'][j])
            levels.append(one['meta'][j])
            for t in targets:
                y = one[t][j].astype('f4')
                labels[t].append(y/255. if fold=='procedural' else y)
            digest.update(np.asarray((r,j),dtype='<i4').tobytes())
        x = torch.from_numpy(np.stack(observations)).permute(0,3,1,2).float()
        x = torch.cat((x,torch.full_like(x[:,:2],128.)),1).contiguous(memory_format=torch.channels_last)
        m = torch.from_numpy(np.stack(levels)).float()
        scale = (m[:,0]*m[:,1]/1600).sqrt().clamp(.4,2.)
        for t,net in nets.items():
            ref = torch.from_numpy(np.stack(labels[t])).permute(0,3,1,2)
            pred = net(x,m,'video')
            loss = 1000*((pred-ref)[:,:,8:-8,8:-8].square().mean((1,2,3))*scale).mean()
            opt = opts[t]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
            schedules[t].step()
        if (step+1)%400 == 0:
            print(fold,step+1,float(loss.detach()),time.monotonic()-begin,flush=True)
    root = HERE/'weights'/fold
    root.mkdir(exist_ok=True,parents=True)
    weights = {}
    for t,net in nets.items():
        dest = root/f'{t}.pt'
        torch.save(net.state_dict(),dest)
        weights[t] = hashlib.sha256(dest.read_bytes()).hexdigest()
    note = dict(steps=STEPS,batch=18,weights=weights,initial=hashlib.sha256(INIT.read_bytes()).hexdigest(),
                selection=digest.hexdigest(),seconds=time.monotonic()-begin,sources=len(data))
    (root/'frozen.json').write_text(json.dumps(note,indent=1)+'\n')


if __name__ == '__main__':
    train(sys.argv[1])
