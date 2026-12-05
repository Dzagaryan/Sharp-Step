from pathlib import Path
import csv
import importlib.util
import json
import os
import queue
import sys
import threading
import time
import zlib
import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SCENE = HERE.parents[1]
ROOT = SCENE.parent
sys.path.insert(0,str(ROOT/'mosaic-fusion/runtime'))
import camera
sys.path.insert(0,str(ROOT/'mosaic-fusion/tiny-isp'))
from tiny import Tiny
from receiver import Sink
from optics import study

DIS = camera.estimate
PERIOD = 1e9/30
LEVELS = ((50,20),(1000,8))


def half_estimate(pair):
    now,previous,rot = pair
    prior=np.empty((camera.H,camera.W,2),'f4')
    camera.LIB.rotations(*camera.ptr(np.ascontiguousarray(rot),prior))
    warped=camera.smooth(previous,(prior,None))
    a=cv2.resize(now,(192,108),interpolation=cv2.INTER_AREA)
    b=cv2.resize(warped,(192,108),interpolation=cv2.INTER_AREA)
    small=cv2.calcOpticalFlowFarneback(a,b,None,.5,4,15,3,5,1.2,0)
    flow=cv2.resize(small,(384,216),interpolation=cv2.INTER_LINEAR)*2
    coords=camera.GRID+flow
    return coords+camera.smooth(prior-camera.GRID,(coords,None))


def encoded(code):
    q=code.reshape(-1,2)
    a=np.empty((len(q),3),'u1')
    a[:,0]=q[:,0]>>4; a[:,1]=q[:,1]>>4
    a[:,2]=(q[:,0]&15)|((q[:,1]&15)<<4)
    return a.tobytes()


def inputs(stage):
    if stage=='test':
        src=ROOT/'mosaic-fusion/confirm'; folder=HERE/'captures'; ids=range(1,25)
    else:
        src=ROOT/'cfa-independent'; folder=SCENE/'captures'; ids=range(16,31)
    events=[]; truth={}
    for i in ids:
        key=f'{i:04}'
        with np.load(src/'motion'/f'{key}.npz') as ar:
            ts,rx,w=study.main.dev.bank.reference.sensors(ar)
        for start in (38,98):
            with np.load(folder/key/f'{start}.npz') as ar:
                gt=ar['sharp_1']; panel=ar['ids_1']==5; centers=ar['centers']
                truth[key,start]=study.main.field_tracks(gt,ar['depth_1'],ar['ids_1'],ar['pos'],ar['rot'],centers,
                                                        ar['world_displacement_direction'],ar['rates'][1],True)
                for l,ms in LEVELS:
                    c=ar[f'raw_1_{l}']
                    k=max(0,np.searchsorted(rx,centers[0]-.05,'right')-1)
                    for j,t in enumerate(centers):
                        hi=np.searchsorted(rx,t+ms/2000,'right')
                        events.append((key,start,j,l,ms,t,encoded(c[j]),list(zip(ts[k:hi],rx[k:hi],w[k:hi])),gt[j],panel[j]))
                        k=hi
    return events,truth


def score(tag,events,tracks,records,clocks):
    flat=[]
    for lane,registry in enumerate(records):
        for i,(at,crc,img) in registry.items():
            assert zlib.crc32(img)==crc
            flat.append(dict(lane=lane,i=i,latency_ms=(at-clocks[i][1])*1e-6,crc=crc))
    with (HERE/'clock'/(tag+'-receipt.csv')).open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=('lane','i','latency_ms','crc')); writer.writeheader(); writer.writerows(flat)
    groups={}
    for i,(key,start,j,l,_,_,_,_,gt,panel) in enumerate(events):
        due,born=clocks[i]; deadline=born+PERIOD
        group=groups.setdefault((key,start,l),dict(full=[0,0],panel=[0,0],time=[],selected=[],ages=[],images=[],crc=[]))
        candidates=[]
        for h in range(i-j,i+1):
            for lane,reg in enumerate(records):
                if h in reg and reg[h][0]<=deadline:
                    candidates.append((h,lane))
        group['time'].append((born-due)*1e-6)
        if candidates:
            h,lane=max(candidates)
            at,crc,img=records[lane][h]
            group['selected'].append(lane); group['ages'].append(i-h); group['images'].append(cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)); group['crc'].append(crc)
            err=(img.astype('i4')-gt)**2
            group['full'][0]+=int(err.sum()); group['full'][1]+=err.size
            group['panel'][0]+=int(err[panel].sum()); group['panel'][1]+=int(panel.sum())*3
        else:
            group['selected'].append(-1); group['ages'].append(-1); group['images'].append(None); group['crc'].append(None)
    rows=[]
    for (key,start,l),v in groups.items():
        anchor,total,n=tracks[key,start]
        images=v.pop('images')
        epe={}
        if all(g is not None for g in images) and n:
            epe=study.main.dev.ev.previous.measure_trajectories(images,anchor,n)['standard']['all']
        rows.append(dict(route=key,start=start,light=l,visible_all=n,initial=total,track=epe,**v))
    (HERE/'clock'/(tag+'.json')).write_text(json.dumps(rows,allow_nan=False)+'\n')


def run(stage,mode,iteration,events,tracks):
    tag=f'{stage}-{iteration}-{mode}'
    if (HERE/'clock'/(tag+'.json')).exists():
        return
    camera.estimate=DIS if mode=='dis' else half_estimate
    sink=Sink()
    config=json.loads((ROOT/'mosaic-fusion/tiny-isp/selection.json').read_text())
    tiny={l:Tiny(config[str(l)]['candidate'],l,ms) for l,ms in LEVELS}
    cam=camera.Camera(max_past=3,workers=4) if mode!='reserve' else None
    for i in range(4):
        t0=.005+i*.03
        tiny[50].process(events[i][6])
        if cam:
            for j in range(7):
                t=(i*7+j)*.005
                cam.push_imu(t,t,(.1,.05,-.2))
            cam.process(events[i][6],i,t0,50,20,lambda *unused:None,'csi2')
    if cam:
        cam.reset()
    queues=[queue.SimpleQueue(),queue.SimpleQueue()]
    clocks={}; records=[{},{}]; failures=[]
    def cheap():
        while True:
            i=queues[0].get()
            if i is None:
                return
            item=events[i]
            rgb=tiny[item[3]].process(item[6])
            at,crc=sink.send(0,i,rgb)
            records[0][i]=(at,crc,rgb)
    def heavy():
        last=-1
        while True:
            i=queues[1].get()
            if i is None:
                return
            ending=False
            while not queues[1].empty():
                late=queues[1].get()
                if late is None:
                    ending=True
                    break
                i=late
            key,st,j,l,ms,t,payload,_,_,_=events[i]
            beginning=i-j
            if last<beginning:
                cam.reset()
            for h in range(max(beginning,last+1),i+1):
                for stamp,arrival,omega in events[h][7]:
                    cam.push_imu(stamp,arrival,omega)
            def publish(frame,kind,rgb):
                assert frame==i
                if kind=='candidate':
                    at,crc=sink.send(1,i,rgb)
                    records[1][i]=(at,crc,rgb)
            cam.process(payload,i,t,l,ms,publish,'csi2')
            last=i
            if ending:
                return
    def guard(fn):
        try:
            fn()
        except BaseException as e:
            failures.append(e)
    threads=[threading.Thread(target=guard,args=(cheap,))]
    if cam:
        threads.append(threading.Thread(target=guard,args=(heavy,)))
    for worker in threads:
        worker.start()
    origin=time.perf_counter_ns()+20_000_000
    for i in range(len(events)):
        due=origin+round(i*PERIOD); remaining=(due-time.perf_counter_ns())*1e-9
        if remaining>0:
            time.sleep(remaining)
        clocks[i]=(due,time.perf_counter_ns())
        queues[0].put(i)
        if cam:
            queues[1].put(i)
    for q in queues:
        q.put(None)
    for worker in threads:
        worker.join()
    if cam:
        cam.close()
    sink.close()
    for item in tiny.values():
        item.close()
    if failures:
        raise failures[0]
    assert len(records[0])==len(events)
    if cam:
        assert len(records[1])>0
    score(tag,events,tracks,records,clocks)
    print(tag,len(events),len(records[1]),flush=True)


if __name__=='__main__':
    os.sched_setaffinity(0,set(range(24,30)))
    cv2.setNumThreads(1); torch.set_num_threads(2)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    stage,iteration=sys.argv[1:]; assert stage in ('pilot','test')
    (HERE/'clock').mkdir(exist_ok=True)
    events,tracks=inputs(stage)
    modes=('dis','scaled','reserve') if iteration=='1' else ('reserve','scaled','dis')
    for mode in modes:
        run(stage,mode,iteration,events,tracks)
