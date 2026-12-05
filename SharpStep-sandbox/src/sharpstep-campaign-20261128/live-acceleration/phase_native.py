"""Native actor arbitration between a guaranteed Photon image and an optional worker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time
import traceback
from unittest.mock import patch
import numpy as np
import native
from live import filter_rgb

class Worker:
    def __init__(self):
        self.file=tempfile.NamedTemporaryFile(prefix='sharpstep-frames-')
        shape=(4,216,384,3);self.file.truncate(int(np.prod(shape)))
        self.mem=np.memmap(self.file.name,dtype='u1',mode='r+',shape=shape)
        child_read,self.tx=os.pipe()
        rx,child_write=os.pipe()
        self.rx=os.fdopen(rx,"rb")
        now=time.perf_counter_ns()
        env=os.environ|{'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OMP_WAIT_POLICY':'PASSIVE','KMP_BLOCKTIME':'0'}
        self.proc=subprocess.Popen([sys.executable,'-B',str(native.HERE/'phase_worker.py'),self.file.name,str(child_read),str(child_write)],
                          env=env,pass_fds=[child_read,child_write])
        os.close(child_read);os.close(child_write)
        assert select.select([self.rx],[],[],45)[0], 'worker startup timeout'
        self.setup=json.loads(self.rx.readline());assert self.setup['ready']
        self.setup['startup_ms']=(time.perf_counter_ns()-now)/1e6
        self.busy=None

    def send(self,i,raw,prev,base,pose):
        assert self.busy is None
        for dst,src in zip(self.mem[:3],[raw,prev,base]):np.copyto(dst,src)
        self.busy=i
        os.write(self.tx,(json.dumps(dict(i=i,pose=pose.tolist()))+'\n').encode())

    def read(self,wait=False):
        if self.busy is None:return None
        if not select.select([self.rx],[],[],10 if wait else 0)[0]:return None
        msg=json.loads(self.rx.readline());assert msg['i']==self.busy
        self.busy=None
        begin=time.perf_counter_ns();image=self.mem[3].copy();end=time.perf_counter_ns()
        msg.update(received_ns=end,copy_ns=end-begin)
        return msg,image

    def close(self):
        os.write(self.tx,b'{"close":true}\n');os.close(self.tx);self.rx.close()
        self.proc.wait(timeout=15);assert self.proc.returncode==0
        self.file.close()

def arm(mode):
    class Phase(native.live.install('Photon')):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            import torch
            torch.set_num_threads(1)
            assert os.sched_getaffinity(0)=={10}
            self.sender=Worker() if mode!='Photon' else None
            self.info={};self.images={};self.current_t=0.;self.kind=mode

        def poll_worker(self,wait=False):
            got=self.sender.read(wait) if self.sender is not None else None
            if got is None:return
            msg,img=got;i=msg['i'];self.info[i].update(msg)
            self.info[i]['worker_rgb_sha256']=hashlib.sha256(img.tobytes()).hexdigest()
            if self.info[i].get('arbitrated_s') is None:self.images[i]=img

        def evaluate_ready(self,t):
            self.current_t=t
            self.poll_worker()
            super().evaluate_ready(t)

        def restored_image(self,job,gyro):
            start=time.perf_counter_ns();i=job['index'];raw=job['raw']
            prev=self.prior;self.prior=raw;base=filter_rgb(raw,1000,20)
            next_tick=(int(np.floor(self.current_t*50+1e-8))+1)/50.
            slack=next_tick-self.current_t
            change=None if prev is None else float(np.abs(raw.astype('i2')-prev).mean())
            pose=None;valid=None
            if self.sender is None:why='Photon-only'
            elif change is None or change<=4.:why='frame gate'
            elif mode=='Phase' and slack<.010-1e-8:why='short slot'
            elif self.sender.busy is not None:why='worker busy'
            else:
                why='submitted'
                pose=self.motion.predict(job['center'],job['cutoff'],'C_joint');valid=bool(self.motion.last_valid)
                self.sender.send(i,raw,prev,base,pose)
            stop=time.perf_counter_ns()
            self.info[i]=dict(i=i,submit=why,foreground_start_ns=start,foreground_end_ns=stop,
                first_raw_tick_s=self.current_t,next_tick_s=next_tick,slack_ms=slack*1000,arbitrated_s=None,
                selected='Photon',selection_reason=None)
            self.decodes.append(dict(frame_id=i,start_ns=start,stop_ns=stop,active=False,change=change,
                                     history_valid=valid,pose=None if pose is None else pose.tolist()))
            return base

        def steer(self,t,base_yaw):
            self.evaluate_ready(t)
            eligible=[]
            for job in self.pending:
                if not job['evaluated'] or job['output']>t+1e-9:break
                eligible.append(job)
            for job in eligible:
                i=job['index'];rr=job['row'];a=self.info[i];why=a['submit']
                a.update(arbitrated_s=t,photon_output_s=rr['output_s'],photon_target_u=rr['target_u_px'])
                if job is not eligible[-1]:why='superseded'
                elif a['submit']=='submitted':
                    if 'worker_done_ns' not in a:why='unreceived by actor'
                    else:
                        elapsed=(a['worker_done_ns']+a['copy_ns']-a['foreground_start_ns'])/1e9
                        avail=max(rr['output_s'],rr['service_start_s']+elapsed)
                        a['optional_output_s']=avail
                        if avail<=t+1e-9:
                            why='improved available';a['selected']='Accelerated'
                            self.outputs[i]=self.images[i];rr['target_u_px']=a['u']
                            job['output']=rr['output_s']=avail;self.decodes[i]['active']=True
                        else:why='late for model tick'
                a['selection_reason']=why
                self.images.pop(i,None)
            return super().steer(t,base_yaw)

        def finish(self):
            if self.sender is not None:
                self.poll_worker(True);self.sender.close()
            super().finish()
            p=self.output/'integration.json'
            obj=json.loads(p.read_text());obj['mode']=mode
            p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
            d=dict(mode=mode,setup=self.sender.setup if self.sender else None,frames=list(self.info.values()))
            (self.output/'arbitration.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    return Phase

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=['Photon','Always','Phase'])
    p.add_argument('--output',required=True,type=Path);p.add_argument('--design',type=Path,default=native.PREV/'design.json')
    p.add_argument('--clip',default='01');p.add_argument('--arm',default='fixed20-photon')
    p.add_argument('--assets',type=Path,default=native.ROOT/'assets/go2-rough')
    args=p.parse_args()
    try:
        with patch.object(native.live.photon_servo,'PhotonServo',arm(args.mode)):
            launcher=native.live.native_servo.run(args)
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();os._exit(0)
