"""Frozen low-cost sensor arm in the verified shared-clock RAW12 -> actual actor -> 12D pipe."""
from pathlib import Path
import ctypes,importlib.util,json,multiprocessing as mp,os,sys,zlib
import cv2,numpy as np,torch
from layout import D,BASE,CASES
from tiny import Tiny
HERE=D.parent/'endpoint'
sys.path.insert(0,str(HERE))
import experiment as old
from scoring import score
SRC=D.parent/'confirm'
def image(jobs,status,rawpipe,features,share):
    old.cpu(24,25,26,27,28,29);cv2.setNumThreads(1)
    buffers=np.frombuffer(share,dtype='u1').reshape(old.RSH)
    settings=json.loads((D/'selection.json').read_text())
    ops={}
    for l,ms in [(50,20),(1000,8)]:
        for mode in ('mhc','bilinear',settings[str(l)]['candidate'],settings[str(l)]['best_classical']):
            op=Tiny(mode,l,ms);op.process(bytes(124416));ops[l,mode]=op
    status.send('started')
    while True:
        job=jobs.recv()
        if job is None:
            for op in ops.values():op.close()
            return
        l,ms,mode=job;op=ops[l,mode];direct=ops[l,'mhc'];track=None;point=None;logs=[]
        status.send('ready')
        for f in range(12):
            p=rawpipe.recv_bytes();entered=old.NOW()
            i,center,cut,n_imu,release=old.CAM.unpack_from(p);assert i==f
            payload=memoryview(p)[old.CAM.size+n_imu:];assert len(payload)==124416
            rgb=op.process(payload);done=old.NOW()
            if f==0:
                point=old.select(rgb if mode=='mhc' else direct.process(payload))
                if point is not None:track=old.Tracker(point,'recover_group')
            ok,xy=track.process(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)) if track is not None else (False,np.zeros(2))
            buffers[0,i]=rgb;crc=zlib.crc32(rgb);features.send((i,0,bool(ok),xy.tolist(),crc));feature=old.NOW()
            logs.append(dict(i=i,slot=0,read=entered,rgb=done,feature=feature,ok=bool(ok),xy=xy.tolist(),crc=crc,raw_crc=zlib.crc32(payload)))
        status.send((point.tolist() if point is not None else None,logs))
def main():
    old.HERE=D
    cfg=json.loads((D/'selection.json').read_text());assert any(v['gate'] for v in cfg.values())
    jobs=[]
    for key in CASES:
        available=json.loads((SRC/'images'/key/'complete.json').read_text())['windows']
        for t in available:
            for l,ms in [(50,20),(1000,8)]:
                for m in set(('mhc','bilinear',cfg[str(l)]['best_classical'],cfg[str(l)]['candidate'])):jobs.append((key,t,l,ms,2,m))
    jobs=sorted(jobs);np.random.default_rng(625813).shuffle(jobs)
    old.cpu(24,25,26,27,28,29);ctx=mp.get_context('spawn')
    share=ctx.RawArray(ctypes.c_uint8,int(np.prod(old.RSH)));rgb=np.frombuffer(share,'u1').reshape(old.RSH)
    frames,rawsend=ctx.Pipe(False);features,fsend=ctx.Pipe(False);cmds,csend=ctx.Pipe(False)
    p=old.make(ctx,old.publisher,rawsend);v=old.make(ctx,image,frames,fsend,share);s=old.make(ctx,old.sink,cmds);old.cpu(28);torch.set_num_threads(1);cv2.setNumThreads(1)
    model=old.actor();features=old.TimedReports(features);assert v[1].recv()=='started'
    try:
        for j,job in enumerate(jobs):
            k,st,l,ms,adc,m=job;dest=D/'outcomes'/k/f'{st}-{l}-{m}.json'
            if dest.exists():continue
            rec=old.single((p,v,s,features,csend),model,rgb,*job);rec['frames']=score(rec,rgb);dest.parent.mkdir(exist_ok=True,parents=True)
            tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(rec,allow_nan=False));tmp.replace(dest)
            print(j+1,len(jobs),job,flush=True)
    finally:
        for a,b,proc in (p,v,s):a.send(None)
        for a,b,proc in (p,v,s):proc.join(4)
if __name__=='__main__':main()
