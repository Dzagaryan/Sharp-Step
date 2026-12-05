"""Access restricted to the old validation bank. Write exact frozen batch reference for auditing."""
from pathlib import Path
import json,sys,os
import numpy as np
from camera import HERE,SETTINGS
SRC=HERE.parents[1]/'causal-frame-fusion/independent'
def windows():
    for k in range(31,46):
        key=f'{k:04}'
        for start in json.loads((SRC/'images'/key/'complete.json').read_text())['windows']:
            yield key,start
def get_input(key,start,l,ms):
    assert 31<=int(key)<=45
    with np.load(SRC/'images'/key/f'{start}.npz') as ar:
        v=ar[f'raw_{l}_{ms}'][-12:]
        raw=v[...,0].copy()
        raw[:,0::2,1::2]=v[:,0::2,1::2,1];raw[:,1::2,0::2]=v[:,1::2,0::2,1];raw[:,1::2,1::2]=v[:,1::2,1::2,2]
        ts=ar['centers'][-12:];gt=ar['sharp'][-12:]
    with np.load(SRC/'motion'/(key+'.npz')) as z:
        clk=z['time_s'];got=z['imu_available_s'] if 'imu_available_s' in z else clk
        w=z['imu'].reshape(-1,6)[:,:3].astype('f8')
    return raw,ts,gt,(clk,got,w)
def encode(raw,fmt):
    codes=(128+np.rint(raw.astype('f4')*(3840/255))).astype('<u2')
    if fmt=='u16le':return codes.tobytes()
    q=codes.ravel().reshape(-1,2);buf=np.empty((len(q),3),'u1')
    buf[:,0]=q[:,0]>>4;buf[:,1]=q[:,1]>>4;buf[:,2]=(q[:,0]&15)|((q[:,1]&15)<<4)
    return buf.tobytes()
def db(x,gt):
    return float(np.mean(-10*np.log10(np.mean(((x.astype('f8')-gt)/255.)**2,axis=(1,2,3)))))
def refs(jobs):
    sys.path.insert(0,str(HERE.parent))
    import development as dev
    import cv2,torch
    cv2.setNumThreads(1);torch.set_num_threads(1)
    net=dev.FastRestore().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(dev.BASE/'cfa-restoration/weights/cfa/step-4000.pt',map_location='cpu',weights_only=True))
    for key,start in jobs:
        path=HERE/'references'/key;path.mkdir(parents=True,exist_ok=True)
        for l,ms in SETTINGS:
            dest=path/f'{start}-{l}.npz'
            if dest.exists():continue
            raw,ts,gt,sens=get_input(key,start,l,ms);_,aware=dev.stream(raw,l,ms)
            base=dev.ev.output(net,aware,l,ms,'video')
            maps=dev.visual_maps(aware[...,3:6].copy(),'gyro',ts,sens,ms)
            d=dev.corrections(base,raw,aware[...,:3].copy(),aware[...,3:6].copy(),maps,None,l,ms)
            alpha,current=SETTINGS[l,ms]
            vals=dev.to8(base+alpha*d['samples' if current else 'samples_past'])
            frozen=json.loads((HERE.parent/'val'/key/f'{start}.json').read_text())['results'][str(l)]
            prim=json.loads((HERE.parent/'selection.json').read_text())[str(l)]['primary']
            assert abs(db(vals,gt)-frozen[prim]['rgb']['db'][0])<1e-8
            np.savez(dest,base=base,final=vals)
        print(key,start,flush=True)
if __name__=='__main__':refs(list(windows())[int(sys.argv[1])::int(sys.argv[2])])
