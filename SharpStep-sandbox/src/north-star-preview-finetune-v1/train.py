"""Single, fixed-budget continuation from the existing shared GS20 network."""
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
sys.path[:0]=[str(RUNS.parent/'control_gs'),str(RUNS.parent/'restoration')]
from restoration_gs import load_network,gs_fields,rays,rgb_history,row_batch
from train_hybrid import gradient_error

D=json.loads((ROOT/'design.json').read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert not (ROOT/'photon-shared.pt').exists()
    assert len(json.loads((ROOT/'capture-manifest.json').read_text()))==40
    t0=time.perf_counter()
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(D['seed'])
    torch.use_deterministic_algorithms(True)
    net=load_network(RUNS/D['start']).train()
    n=len(D['samples']);size=D['patch']
    video=np.empty((n,9,size,size),np.uint8);target=np.empty((n,3,size,size),np.uint8);fields=np.empty((n,7,size,size),np.float32)
    ys=[]
    for s in D['samples']:ys.append(s['y'])
    ids2=[];arms={};iq={}
    for rec in D['cases']:
        clip=rec['clip']
        with np.load(ROOT/'train-captures'/f'{clip}.npz') as d:
            raw=d['noisy_rgb'];sharp=d['sharp_rgb'];frame_id=d['frame_id'];ms=d['shutter_ms']
            poses={k:d['pose_'+k] for k in ['s','issued']}
        for slot,s in enumerate(D['samples']):
            if s['clip']!=clip:continue
            i=s['block']*5+s['frame'];x,y=s['x'],s['y'];hint=s['hint']
            assert np.all(np.diff(frame_id[i-2:i+1])==1)
            video[slot]=rgb_history(raw,i,y,x,size,size)
            np.testing.assert_array_equal(video[slot].reshape(3,3,size,size)[0],raw[i,y:y+size,x:x+size].transpose(2,0,1))
            target[slot]=sharp[i,y:y+size,x:x+size].transpose(2,0,1)
            pose=None if hint=='zero' else poses[hint.lower()][i]
            fields[slot]=gs_fields(pose,rays(y,x,size,size))
            ids2.append((clip,int(frame_id[i])))
            arms[hint]=arms.get(hint,0)+1;iq[int(ms[i])]=iq.get(int(ms[i]),0)+1
    assert len(ids2)==960 and len(set(ids2))==480 and arms=={'S':480,'zero':240,'issued':240} and iq=={2:160,8:800}
    ready=time.perf_counter()
    opt=torch.optim.AdamW(net.parameters(),lr=D['learning_rate'],weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,D['steps'],eta_min=D['final_lr'])
    losses=[];ys=np.array(ys);batch=D['batch']
    for step in range(D['steps']):
        sl=slice(step*batch,(step+1)*batch)
        v=torch.from_numpy(video[sl]).float().div_(255).contiguous(memory_format=torch.channels_last)
        t=torch.from_numpy(target[sl]).float().div_(255);geo=torch.from_numpy(fields[sl])
        opt.zero_grad(set_to_none=True)
        outputs=net(v,geo,row_batch(ys[sl],size,216,'cpu'))
        loss=((outputs-t).square()+1e-6).sqrt().mean()+.15*gradient_error(outputs,t).mean()
        loss.backward();opt.step();schedule.step()
        val=float(loss.detach());assert np.isfinite(val)
        losses.append(val)
    out=ROOT/'photon-shared.pt'
    tmp=out.with_suffix('.partial')
    torch.save(dict(state=net.eval().state_dict(),mode='guided_kinematic_sensor_residual',training_arm='TRAIN40_photon_GS2_8',training_steps=D['steps']),tmp)
    tmp.replace(out)
    stat=dict(loss=losses,first_20=float(np.mean(losses[:20])),last_20=float(np.mean(losses[-20:])),steps=D['steps'],
        initial_sha256=digest(RUNS/D['start']),final_sha256=digest(out),fit_wall_seconds=time.perf_counter()-ready,preparation_s=ready-t0,
        torch_version=torch.__version__,cuda_available=torch.cuda.is_available(),cpu_threads=torch.get_num_threads(),patches=n,unique_targets=len(set(ids2)),exposures=iq,
        hint_counts=arms,parameters=sum(p.numel() for p in net.parameters()))
    (ROOT/'training.json').write_text(json.dumps(stat,indent=2)+'\n')
    print(json.dumps({k:v for k,v in stat.items() if k!='loss'}),flush=True)


if __name__=='__main__':main()
