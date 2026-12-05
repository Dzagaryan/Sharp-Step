"""Old-VAL per-frame quality and execution timing on the frozen existing control phases."""
import sys,json,time,csv
import cv2,numpy as np
from layout import *
from tiny import Tiny
sys.path[:0]=[str(D.parent/'endpoint'),str(D.parent/'runtime')]
from experiment import packed,select
from tracker import Tracker
from scoring import landmark
def vals():
    rows=[];rng=np.random.default_rng(7639561);cv2.setNumThreads(1)
    for k in range(31,46):
        key=f'{k:04d}';folder=SRC/'images'/key
        for start in [38,98]:
            with np.load(folder/f'{start}.npz') as ar:
                gt=ar['sharp'][-12:];ts=ar['centers'][-12:]
                raws={l:ar[f'raw_{l}_{ms}'][-12:] for l,ms in LEVELS}
            with np.load(D/'val-geometry'/key/f'{start}.npz') as ar:
                pos,rot,depth=ar['pos'],ar['rot'],ar['depth']
            for l,ms in LEVELS:
                codes=[]
                for q in raws[l]:
                    v=q[...,0].copy();v[::2,1::2]=q[::2,1::2,1];v[1::2,::2]=q[1::2,::2,1];v[1::2,1::2]=q[1::2,1::2,2]
                    codes.append(packed((128+np.rint(v.astype('f4')*3840/255)).astype('u2')))
                direct=Tiny('mhc',l,ms);probe=select(direct.process(codes[0]));truth,visible=landmark(probe,depth,pos,rot)
                order=list(VARIANTS);rng.shuffle(order)
                for mode in order:
                    op=Tiny(mode,l,ms);op.process(codes[0]);track=None;hist=[]
                    for j,payload in enumerate(codes):
                        t0=time.perf_counter_ns();im=op.process(payload);t1=time.perf_counter_ns()
                        if j==0:
                            point=select(im if mode=='mhc' else direct.process(payload))
                            if point is not None:track=Tracker(point,'recover_group')
                        ok,xy=track.process(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)) if track else (False,np.zeros(2))
                        done=time.perf_counter_ns()
                        if j==0:np.testing.assert_equal(probe,point)
                        own=(np.linalg.norm(truth[j]-xy)/2) if ok and visible[j] else 2.
                        with np.errstate(divide='ignore'):db=-10*np.log10(np.mean(((im.astype('f4')-gt[j])/255.)**2))
                        ready=ts[j]+(ms/2+2+.65+(done-t0)*1e-6)/1000
                        # Nominal 50-Hz tick, median measured existing native actor + IPC cost.
                        fired=(np.ceil(ready*50-1e-9)/50+.00085) if ok else np.inf
                        hist.append((xy.copy(),im,ok,fired))
                        eligible=[i for i,(_,_,valid,at) in enumerate(hist) if valid and at<=ts[j]+1/30+1e-12]
                        b=eligible[-1] if eligible else -1
                        be=np.linalg.norm(truth[j]-hist[b][0])/2 if b>=0 and visible[j] else 2.
                        rows.append(dict(key=key,start=start,light=l,mode=mode,i=j,own_db=float(db),own_epe=min(2.,float(own)),own_ret=bool(own<=.75),
                                         fresh=bool(b==j),buf_epe=min(2.,float(be)),buf_ret=bool(be<=.75),isp_ms=(t1-t0)*1e-6,coord_ms=(done-t0)*1e-6))
                    op.close()
                direct.close()
        print(key,flush=True)
    with (D/'development.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':vals()
