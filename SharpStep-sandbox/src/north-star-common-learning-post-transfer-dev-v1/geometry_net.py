"""Frozen learned RGB correction on causal motion guides; no scene inference dependencies."""
from pathlib import Path
import sys,importlib.util,os,time,argparse,json,hashlib
import numpy as np
import cv2,torch
D=Path(__file__).resolve().parent;R=D.parent
P=R/'north-star-fast-turn-preview-physics-dev-v1';N=R/'north-star-fast-turn-preview-map-transfer-dev-v1';B=R/'north-star-common-landmark-optics-dev-v1';NAT=R/'north-star-fast-turn-preview-optics-dev-v1';NET=R/'north-star-original-gs20-track-training-dev-v1'
sys.path[:0]=[str(N),str(R/'north-star-gs20-five-pose-dev-v1')]
from measure import ServoMotion,read,sha,W
from operator_map import forecast,subposes,NODES
from decoder import motion_basis
def models():
    spec=importlib.util.spec_from_file_location('track_net_for_transfer',NET/'model.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    net=m.Net()
    with np.load(NET/'weights/common_geom.npz') as z:net.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    assert sum(p.numel() for p in net.parameters())==659
    return net.eval()
def tensor(img):
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2,0,1))).unsqueeze(0).float()/255.
def runnet(raw,pose,net):
    image=raw.astype('f4');x=tensor(image)
    guide=tensor(motion_basis(image,pose,'near')[1]) if pose is not None else torch.zeros_like(x)
    output=net(x,guide)
    return torch.round((output[0]*255).clamp(0,255)).to(torch.uint8).permute(1,2,0).contiguous().numpy()
def poses(name):
    root=P/'physical'/name;f=read(root/'frames.json')['frames'];obs=next(k for k in read(root/'wire.json')['events'] if k['kind']=='observer')
    assert json.loads(bytes.fromhex(obs['hex']))==obs['packet']
    with np.load(root/'physics/trajectory.npz') as z:
        ts=z['time_s'];imu=z['imu'][0];q=z['joints'][0];touch=z['contacts_n'][0]
    with np.load(root/'native-events.npz') as v:
        motor=v['motor_s'];body=v['body_request'];issued=v['joint_applied'];ready=v['motor_applied_host_s'];ht=v['observed_host_s']
    H,J=ServoMotion(),ServoMotion();i=k=0;out=[]
    with np.load(W) as n:weight=dict(n)
    hashes=read(N/'scores'/(name+'.json'))['frames']
    for a in range(48,60):
        lock=f[a]['lock_s'];c=f[a]['center_s']
        while i<len(ts) and ts[i]<=lock+1e-10:
            for head in (H,J):head.telemetry(ts[i],imu[i,:3],imu[i,3:],q[i,:12],q[i,12:],touch[i])
            i+=1
        while k<len(motor) and motor[k]<lock-1e-10:
            assert ready[k]<=ht[i-1]
            J.issued(motor[k],body[k],issued[k]);k+=1
        assert not H.channels['target'].records and obs['sim_s']<=lock and J.channels['target'].measured[-1]<lock-1e-10
        nodes={'H':forecast(H,c,lock,weight,None),'HP':forecast(H,c,lock,weight,obs),'J':J.predict(c,lock,'C_joint')}
        assert J.last_valid and H.last_valid
        with np.load(root/'shutter-poses.npz') as s:
            for ms in (8,20):
                offsets=s['times_ms'+str(ms)][a]-c
                for key in ('H','HP'):assert sha(subposes(nodes[key],offsets))==hashes[a-48]['exposure'][str(ms)]['outputs'][key]['pose']
        out.append((nodes,dict(frame=a,cutoff=lock,last_applied_sim=float(motor[k-1]),last_applied_host=float(ready[k-1]),lock_host=float(ht[i-1]),forecast_sha={key:sha(v) for key,v in nodes.items()})))
    return out
def go(cpu,idx,count,repeat):
    os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    net=models();out=D/('geom-repeat' if repeat else 'geom');out.mkdir(exist_ok=True)
    cases=read(P/'design.json')['clips']
    with torch.inference_mode():
        runnet(np.full((216,384,3),127,'u1'),None,net)
        for ii,case in enumerate(cases):
            if ii%count!=idx:continue
            name=case['clip_id'];paths=poses(name)
            (out/(name+'_ingress.json')).write_text(json.dumps([rec for _,rec in paths],sort_keys=True,indent=1)+'\n')
            for stage in ('natural','board'):
                for ms in (8,20):
                    bank=(B if stage=='board' else NAT)/'images'/name;pics=np.load(bank/('raw'+str(ms)+'.npy'),mmap_mode='r')
                    x=pics if stage=='board' else pics[48:60]
                    assert x.shape==(12,216,384,3) and x.dtype==np.uint8
                    modes=['R','H','HP','J'];output={k:[] for k in modes};frames=[]
                    for j,(nodes,_) in enumerate(paths):
                        row=dict(frame=j+48,raw=sha(x[j]),outputs={});frames.append(row)
                        for k in modes[j%4:]+modes[:j%4]:
                            b=time.perf_counter_ns()
                            pose=None if k=='R' else subposes(nodes[k],NODES*ms/20).astype('f4')
                            im=runnet(x[j],pose,net);end=time.perf_counter_ns()
                            diff=abs(im.astype('i2')-x[j])
                            row['outputs'][k]=dict(rgb=sha(im),digital_ms=(end-b)*1e-6,changed=int(np.count_nonzero(diff)),sum_abs=int(diff.sum()),maximum=int(diff.max()));output[k].append(im)
                    stem=name+'_'+stage+'_'+str(ms)
                    for tag,buf in output.items():
                        arr=np.stack(buf);path=D/'geom'/(stem+'_'+tag+'.npy')
                        if repeat:np.testing.assert_array_equal(arr,np.load(path,mmap_mode='r'))
                        else:np.save(path,arr)
                    (out/(stem+'.json')).write_text(json.dumps(dict(case=name,stage=stage,ms=ms,frames=frames,torch=torch.__version__,cpu=cpu,threads=1),sort_keys=True,indent=1)+'\n')
                    print(stem,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cpu',type=int);p.add_argument('idx',type=int);p.add_argument('count',type=int);p.add_argument('--repeat',action='store_true');v=p.parse_args();go(v.cpu,v.idx,v.count,v.repeat)
