"""Timing sensitivity using the released streaming four-frame filter only and batched network."""
import json,sys,time
import numpy as np,cv2,torch
from register import HERE
from modules import ev,write
from streams import Images,get_data
from third_pass import probe,chain
from physical_stream import base
from restored_inputs import guidance

class NetworkImages(Images):
    def process(self,img,ts,side):
        w=self.win;hist=base.PastFrames();frames=[]
        for im,t in zip(img,ts):
            p=base.photon.filter_rgb_exact(np.ascontiguousarray(im),1000,w['ms'])
            q=hist.update(p,1000*w['ms']/8)
            g=guidance(w['clock'],w['w'][side],t,w['K'][side],w['ms'],w['row'])
            frames.append(np.concatenate([im,p,q,g],axis=2))
        # Three causal warm-up images contribute flow history, but their network output is never used.
        observed=np.stack(frames[3:])
        pred=ev.output(self.bank,observed,1000,w['ms'])['task']
        return [cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in pred]

def run(stage,lane,lanes):
    cv2.setNumThreads(1);torch.set_num_threads(2);bank=ev.weights(841135,['task'])
    data=sorted((HERE/'results'/stage).glob('*/*.json'))
    assert len(data)=={'holdout':96,'anymal':64}[stage]
    failures=[p for p in data if not json.loads(p.read_text())['raw']['ok']]
    for p in failures[lane::lanes]:
        dest=HERE/'fast-timing'/stage/p.relative_to(HERE/'results'/stage)
        if dest.exists():continue
        z=json.loads(p.read_text());w=get_data(z['src'],z)
        t=time.perf_counter_ns();im=NetworkImages(w,'network',bank)
        sol,s=probe(im,0,len(z['ids'])-1)
        if sol is None:sol,_=chain(im)
        ms=(time.perf_counter_ns()-t)*1e-6
        prev=z['neural']['result'];same=(sol is not None)==prev['ok']
        rot_diff=float(np.max(np.abs(sol.as_rotvec()-prev['pose']))) if same and sol is not None else None
        write(dest,dict(ms=ms,same_accept=same,rot_diff=rot_diff,
                        error_deg=None if sol is None else float(np.rad2deg((w['ref'][0.].inv()*sol).magnitude()))))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
