"""Actual host-time controller. Reads only published observations from the independent input process."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import tempfile
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'paced-host'))
from io_process import CLOCK, COMMAND
HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
# Keep 'live' free for phase_native's own archived module dependency.
spec=importlib.util.spec_from_file_location('compact_native',PARENT/'live.py')
native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
from photon_restore import filter_rgb
from visual_servo import ServoVision

def script(*args,passfds):
    env=os.environ|dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    return subprocess.Popen([sys.executable,'-B',str(HERE.parent/'paced-host/io_process.py'),*map(str,args)],pass_fds=tuple(passfds),env=env)

def run(route,mode,policy):
    assert os.sched_getaffinity(0)=={2}
    import cv2
    cv2.setNumThreads(1)
    out=HERE/'runs'/policy/route/mode
    out.mkdir(parents=True,exist_ok=True)
    source=PARENT/'runs'/route/'Photon/vision'
    nc=36;raw_shape=(nc,216,384,3)
    f=tempfile.NamedTemporaryFile(prefix='sharpstep-paced-raw-')
    f.truncate(int(np.prod(raw_shape)))
    bank=np.memmap(f.name,dtype='u1',mode='r',shape=raw_shape)
    # The producer owns only the write side. Atomic newline records fit within PIPE_BUF.
    rx,tx=os.pipe();cmd_rx,cmd_tx=os.pipe();sink_rx,sink_tx=os.pipe()
    prod=script('pub',source,f.name,tx,cmd_rx,out,passfds=(tx,cmd_rx))
    sink=script('sink',sink_rx,out,passfds=(sink_rx,))
    os.close(tx);os.close(cmd_rx);os.close(sink_rx)
    s=os.fdopen(rx,'rb',buffering=0)
    assert json.loads(s.readline())['state']=='ready'
    os.set_blocking(s.fileno(),False)
    worker=native.CompactWorker(mode) if mode!='Photon' else None
    if worker is not None:assert not worker.error
    # Warm mandatory filter + simple production target detector without the test images.
    rng=np.random.default_rng(7755)
    synthetic=rng.integers(5,240,raw_shape[1:],dtype='u1')
    for _ in range(5):ServoVision.find_box(filter_rgb(synthetic,1000,20))
    epoch=CLOCK()+200_000_000
    os.write(cmd_tx,(str(epoch)+'\n').encode());os.close(cmd_tx)
    centers=(np.arange(nc)+.5)/30;closes=centers+.010
    direct=int(np.ceil((centers[-1]+.075)/.020))+1
    ticks=epoch+np.rint(np.arange(direct)*.020*1e9).astype('i8')
    packets=[];guides={};jobs={};images={};trace=[];features={};selected_images={};revisions=[];holds=[]
    cpu_start=time.process_time_ns()
    last_id=-1;last_arm=0;last_yaw=0.;tick=0;pending=b'';eof=False
    def prep(i,now):
        if i in guides:return
        cutoff=epoch+round(closes[i]*1e9)
        pref=[(t,np.array(w)) for t,w,rec,_ in packets if rec<=cutoff and t<=closes[i]+1e-10]
        if len(pref)<2:return
        guides[i]=dict(last_s=pref[-1][0],n=len(pref),received_before_close=True,trigger_ns=now)
        if mode=='Gyro' and worker.error is None:
            worker.prepare(i,float(centers[i]),(now-epoch)/1e9,pref[-7:])
    def poll_worker():
        if worker is None:return
        got=worker.read()
        if got is None:return
        msg,img=got;i=msg['i'];features[i].update(msg)
        if i>=last_id:
            images[i]=img
            features[i]['got_sha']=hashlib.sha256(img.tobytes()).hexdigest()
    while tick<len(ticks):
        poll_worker()
        now=CLOCK()
        if now>=ticks[tick]:
            # Never wait for a worker in the actor. If this process is late, every write keeps its actual send/read timestamps.
            fresh=[i for i in jobs if i>last_id]
            if fresh:
                i=max(fresh);job=jobs[i];last_id=i
                choice=mode if i in images and (now-epoch)/1e9<=centers[i]+1/30 else 'Photon'
                last_arm={'Photon':0,'RGB':1,'Gyro':2}[choice]
                u=features[i]['u'] if last_arm else job['u']
                if u is not None:last_yaw=float(np.clip(-2.4*(u-250.)/276.,-.7,.7))
                else:last_yaw=0.
                trace.append(dict(i=i,tick=tick,source=choice,actor_poll_ns=now,chosen_u=u,photon_u=job['u'],
                                  selected_sha256=features[i]['got_sha'] if last_arm else job['digest']))
                if last_arm:selected_images[i]=images[i]
                for old in list(images):
                    if old<i or (old==i and last_arm):del images[old]
            elif last_id>=0:
                i=last_id
                wait_newer=(i+1<nc and now>=epoch+round(closes[i+1]*1e9))
                age=(now-epoch)/1e9-centers[i]
                ready=i in images
                row=dict(tick=tick,i=i,actor_poll_ns=now,age_s=age,newer_source_due=wait_newer,
                         optional_buffer_received=ready,prior_arm=last_arm)
                if last_arm==0 and not wait_newer and age<=1/30 and ready and policy=='Revise':
                    u=features[i]['u']
                    if u is not None:
                        last_arm={'RGB':1,'Gyro':2}[mode]
                        last_yaw=float(np.clip(-2.4*(u-250.)/276.,-.7,.7))
                        selected_images[i]=images.pop(i)
                        revisions.append(dict(i=i,tick=tick,source=mode,actor_poll_ns=now,chosen_u=u,
                                              selected_sha256=features[i]['got_sha'],photon_u=jobs[i]['u']))
                holds.append(row)
            write=CLOCK()
            os.write(sink_tx,COMMAND.pack(tick,last_id,last_arm,write,last_yaw))
            tick+=1
            continue
        inputs=[] if eof else [s.fileno()]
        if worker is not None and worker.busy is not None and worker.error is None:inputs.append(worker.rx.fileno())
        left=max(0,(ticks[tick]-CLOCK())/1e9)
        available=select.select(inputs,[],[],left)[0] if inputs else (time.sleep(left) or [])
        if not eof and s.fileno() in available:
            chunk=os.read(s.fileno(),65536)
            if not chunk:eof=True
            pending+=chunk
            while b'\n' in pending:
                packet,pending=pending.split(b'\n',1)
                msg=json.loads(packet);rec=CLOCK()
                if msg['type']=='imu':
                    t=msg['time'];packets.append((t,msg['rates'],rec,msg['stamp']))
                    for j,c in enumerate(closes):
                        if j not in guides and t<c-1e-10 and t+.005>=c-1e-10 and rec<=epoch+round(c*1e9):
                            prep(j,rec)
                    continue
                i=msg['i'];assert rec>=epoch+round(closes[i]*1e9)
                prep(i,rec);start=CLOCK()
                raw=bank[i];base=filter_rgb(raw,1000,20);u=ServoVision.find_box(base)
                # Throwing away any old result prevents it from blocking an unrelated raw.
                poll_worker()
                why='Photon-only' if worker is None else 'busy'
                if worker is not None and worker.busy is None and not worker.error:
                    if mode=='RGB' or i in guides:
                        worker.submit(i,raw,base,(start-epoch)/1e9,start);why='submitted'
                    else:why='insufficient sensor'
                jobs[i]=dict(received_ns=rec,published_ns=msg['stamp'],foreground_start_ns=start,
                             foreground_end_ns=CLOCK(),u=u,digest=hashlib.sha256(base.tobytes()).hexdigest())
                features[i]=dict(why=why)
        if worker is not None and worker.busy is not None and worker.error is None and worker.rx.fileno() in available:
            poll_worker()
    os.close(sink_tx);s.close()
    if worker is not None:worker.close()
    assert prod.wait(timeout=10)==sink.wait(timeout=10)==0
    f.close()
    processor_cpu_s=(time.process_time_ns()-cpu_start)/1e9
    sel=list(selected_images)
    np.savez(out/'selected.npz',ids=sel,rgb=np.stack([selected_images[i] for i in sel]) if sel else np.empty((0,216,384,3),'u1'))
    (out/'actor.json').write_text(json.dumps(dict(mode=mode,route=route,policy=policy,epoch=epoch,scheduled_ticks_ns=ticks.tolist(),
            processor_cpu_s=processor_cpu_s,setup=worker.setup if worker else None,raw=jobs,worker=features,guide=guides,imu=packets,first_use=trace,revisions=revisions,holds=holds),allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('route');p.add_argument('mode');p.add_argument('policy',choices=['First','Revise'])
    z=p.parse_args();run(z.route,z.mode,z.policy)
