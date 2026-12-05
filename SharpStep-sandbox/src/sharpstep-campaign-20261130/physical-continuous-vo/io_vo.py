from pathlib import Path
import cv2,numpy as np,sys,json,os,time
D=Path(__file__).resolve().parent;B=D.parent;PREV=B/'physical-stereo-correspondence'
sys.path.insert(0,str(PREV));import source as old
read=old.read;write=old.write
def cal(ride):
    z=old.data(ride);c=old.rig(z);uncrop=np.array([[1.,0.,48.],[0.,1.,74.],[0,0,1.]])
    c['P']=[uncrop@v for v in c['P']];c['K']=[p[:,:3] for p in c['P']];c['size']=(480,364)
    return z,c
def schedule(ride,a,b):
    z,_=cal(ride);times=np.arange(a,b+.00001,.05)
    li=old.nearest(z['left_t'],times);ts=z['left_t'][li];ri=old.nearest(z['right_t'],ts);rt=z['right_t'][ri]
    assert len(set(li))==len(li) and len(set(ri))==len(ri) and max(abs(ts-times))<=.0055
    return dict(ride=ride,planned=times.tolist(),left=li.tolist(),right=ri.tolist(),times=ts.tolist(),offset_ms=(1000*(rt-ts)).tolist())
def label(ride,a,b):return ride+'-'+str(a)+'-'+str(b)
def capture(args):
    ride,a,b,side,cpu=args;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    info=schedule(ride,a,b);name=label(ride,a,b);folder=D/'images'/name;folder.mkdir(exist_ok=True,parents=True);write(folder/'schedule.json',info) if side=='left' else None
    ids=info[side];final=folder/(side+'.npy')
    if final.exists():return
    p=old.CACHE/ride/f'img_{side}.mp4';cap=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2]);assert cap.isOpened()
    first=ids[0];assert cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    tmp=final.with_suffix('.tmp.npy');out=np.lib.format.open_memmap(tmp,mode='w+',dtype='u1',shape=(len(ids),364,480,3));idx={v:i for i,v in enumerate(ids)}
    for n in range(first,ids[-1]+1):
        if n not in idx:assert cap.grab();continue
        ok,bgr=cap.read();assert ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==n+1
        out[idx[n]]=cv2.cvtColor(cv2.resize(bgr,(480,364),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
    cap.release();out.flush();del out;tmp.replace(final)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    ride=sys.argv[1];a,b=map(int,sys.argv[2:4]);cores=tuple(map(int,sys.argv[4:]));assert len(cores)==2
    with ProcessPoolExecutor(2) as p:list(p.map(capture,[(ride,a,b,k,c) for k,c in zip(['left','right'],cores)]))
