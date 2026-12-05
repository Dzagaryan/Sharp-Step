from pathlib import Path
import sys
P=Path(__file__).resolve().parent
OLD=P.parent/'physical-transfer';sys.path.insert(0,str(OLD))
import physical_io as io
import cv2,numpy as np
from concurrent.futures import ProcessPoolExecutor
def design():
    meta={};overlap={}
    for ride,origins in [('short',[10,28,47,66,85,104]),('long',[75,144,230,325,380,495,630,765])]:
        d,rig=io.info(ride);t=d['left_t'];old=io.read(OLD/'design.json')[ride];prior={i for w in old for i in w['left']}
        target=io.read(io.BASE/'physical-target-at-time/design.json')['calibration' if ride=='short' else 'holdout']['windows'];tg={i for w in target for i in w['left']}
        pose=set()
        for p in (io.PROJECT/'runs/sharpstep-campaign-20261128/physical-pose/frames').glob(f"{'calibration' if ride=='short' else 'holdout'}-left-*.npz"):
            with np.load(p) as z:pose|=set(z['frame_id'].tolist())
        meta[ride]=[];a=set();c=set()
        for b,start in enumerate(origins):
            for j in (0,1):
                ticks=start+.317+2*j+np.arange(-1,12)/30.+t[0]
                idx=np.searchsorted(t,ticks,'right')-1
                ids=[[int(i) for i in range(low+1,hi+1)] for low,hi in zip(idx[:-1],idx[1:])]
                assert all(len(q) in (3,4) for q in ids)
                for q in ids:a.update(q)
                c.update(q[-1] for q in ids[4:])
                meta[ride].append(dict(block=b,window=j,packets=ids,deadlines=ticks[1:].tolist(),stamps=[t[q].tolist() for q in ids]))
        overlap[ride]={k:{'all':len(a&g),'endpoints':len(c&g)} for k,g in [('prior-stereo',prior),('prior-target',tg),('prior-pose',pose)]}
        overlap[ride].update(frames=len(a),endpoints=len(c))
    io.write(P/'design.json',meta);io.write(P/'overlap.json',overlap)
def lane(args):
    i,ride=args;io.bind(i);d,rig=io.info(ride)
    for w in io.read(P/'design.json')[ride][i::4]:
        ids=np.concatenate(w['packets']);dst=P/'obs'/ride/f"{w['block']}-{w['window']}.npz"
        if dst.exists():continue
        L=io.grab(io.CACHE/ride/'img_left.mp4',ids,rig,0);dst.parent.mkdir(parents=True,exist_ok=True)
        assert np.all(np.diff(ids)==1)
        tmp=dst.with_suffix('.tmp.npz');np.savez(tmp,rgb=L,ids=ids,ts=d['left_t'][ids]);tmp.replace(dst)
if __name__=='__main__':
    import multiprocessing
    cv2.setNumThreads(1)
    design()
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as workers:list(workers.map(lane,[(i,sys.argv[1]) for i in range(4)]))
