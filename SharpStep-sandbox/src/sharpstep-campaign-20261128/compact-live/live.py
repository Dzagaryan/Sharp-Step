"""Run the native GS20 visual actor, with the frozen full-frame optional student."""
import argparse
import json
import os
from pathlib import Path
import resource
import select
import subprocess
import sys
import tempfile
import time
import traceback
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'live-acceleration'))
# native.py imports 'live' from its own frozen live-prototype directory.
import native
import phase_native as pn
from phase_safe import Guard

class CompactWorker(Guard):
    def __init__(self,mode):
        self.error=None;self.failed_at=None;self.setup={};self.busy=None
        try:
            self.file=tempfile.NamedTemporaryFile(prefix='sharpstep-compact-')
            shape=(4,216,384,3);self.file.truncate(int(np.prod(shape)))
            self.mem=np.memmap(self.file.name,dtype='u1',mode='r+',shape=shape)
            child_read,self.tx=os.pipe()
            rx,child_write=os.pipe()
            self.rx=os.fdopen(rx,'rb')
            env=os.environ|dict(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',OMP_WAIT_POLICY='PASSIVE',KMP_BLOCKTIME='0')
            start=time.perf_counter_ns()
            self.proc=subprocess.Popen([sys.executable,'-B',str(HERE/'worker.py'),mode,self.file.name,str(child_read),str(child_write)],
                                        pass_fds=(child_read,child_write),env=env)
            os.close(child_read);os.close(child_write)
            if not select.select([self.rx],[],[],75)[0]:raise TimeoutError('no ready message')
            self.setup=json.loads(self.rx.readline())
            assert self.setup['ready']
            self.setup['startup_ms']=(time.perf_counter_ns()-start)/1e6
        except (OSError,ValueError,AssertionError,TimeoutError) as e:
            self.disable(e)
    def write(self,data):
        if self.error:return
        try:os.write(self.tx,(json.dumps(data)+'\n').encode())
        except (OSError,ValueError) as e:self.disable(e)
    def prepare(self,i,center,t,packets):
        start=time.perf_counter_ns()
        times=[p[0] for p in packets]
        rates=[p[1][:3].tolist() for p in packets]
        self.write(dict(kind='guide',i=i,tick=t,center=center,times=times,rates=rates,host_start_ns=start))
    def submit(self,i,raw,base,service,start):
        assert self.busy is None
        np.copyto(self.mem[0],raw);np.copyto(self.mem[1],base)
        self.busy=i
        self.write(dict(kind='raw',i=i,service_start_s=service,fg_ns=start))

def build(mode):
    phase=pn.arm(mode)
    class Compact(phase):
        def __init__(self,*args,**kw):
            super(phase,self).__init__(*args,**kw)
            import torch
            torch.set_num_threads(1)
            assert os.sched_getaffinity(0)=={2}
            self.sender=CompactWorker(mode) if mode!='Photon' else None
            self.info={};self.images={};self.current_t=0.;self.kind=mode
            self.packets=[];self.guides={};self.tick_stamps=[]
            self.before_cpu_s=time.process_time_ns()/1e9
        def telemetry(self,t,gyro,acc,*rest):
            self.packets.append((t,np.r_[gyro,acc].copy()))
            i=self.next_frame
            if i<self.frame_count:
                center=(i+.5)/30
                last=int(np.floor((center+.010)*200+1e-9))
                if round(t*200)==last:
                    self.guides[i]={'last_imu_s':t,'packets_at_prepare':len(self.packets)}
                    if mode=='Gyro' and self.sender.error is None:
                        # The seven samples include an interpolation endpoint before shutter open.
                        self.sender.prepare(i,center,t,self.packets[-7:])
            super().telemetry(t,gyro,acc,*rest)
        def sample(self,t,*state):
            self.tick_stamps.append((t,time.perf_counter_ns()))
            super().sample(t,*state)
        def restored_image(self,job,gyro):
            start=time.perf_counter_ns()
            i=job['index'];raw=job['raw']
            assert job['cutoff']==job['ready'] and self.exposure_ms(i)==20 and self.light==1000
            base=pn.filter_rgb(raw,1000,20)
            tick=(int(np.floor(self.current_t*50+1e-8))+1)/50.
            if self.sender is None:why='Photon-only'
            elif self.sender.error:why='worker unavailable'
            elif self.sender.busy is not None:why='worker busy'
            elif i not in self.guides:why='sensor unavailable'
            else:
                why='submitted'
                self.sender.submit(i,raw,base,max(self.current_t,self.service_free,job['cutoff']),start)
            end=time.perf_counter_ns()
            self.info[i]=dict(i=i,submit=why,foreground_start_ns=start,foreground_end_ns=end,
                first_raw_tick_s=self.current_t,next_tick_s=tick,slack_ms=(tick-self.current_t)*1000,
                arbitrated_s=None,selected='Photon',selection_reason=None,**self.guides.get(i,{}))
            self.decodes.append(dict(frame_id=i,start_ns=start,stop_ns=end,active=False,change=None,history_valid=i in self.guides,pose=None))
            return base
        def steer(self,t,base_yaw):
            self.evaluate_ready(t)
            eligible=[]
            for job in self.pending:
                if not job['evaluated'] or job['output']>t+1e-9:break
                eligible.append(job)
            for job in eligible:
                i=job['index'];rr=job['row'];a=self.info[i];reason=a['submit']
                a.update(arbitrated_s=t,photon_output_s=rr['output_s'],photon_target_u=rr['target_u_px'])
                if job is not eligible[-1]:reason='superseded'
                elif reason=='submitted':
                    if 'worker_done_ns' not in a:reason='unreceived by actor'
                    else:
                        avail=max(rr['output_s'],a['worker_modeled_end_s']+a['copy_ns']/1e9)
                        a['optional_output_s']=avail
                        if t>job['center']+1/30+1e-9:reason='absolute deadline passed'
                        elif avail>t+1e-9:reason='late for model tick'
                        else:
                            reason='improved available';a['selected']='Accelerated'
                            self.outputs[i]=self.images[i];rr['target_u_px']=a['u']
                            job['output']=rr['output_s']=avail;self.decodes[i]['active']=True
                a['selection_reason']=reason
                self.images.pop(i,None)
            return super(phase,self).steer(t,base_yaw)
        def finish(self):
            stream_cpu=time.process_time_ns()/1e9-self.before_cpu_s
            super().finish()
            stamps,rates=zip(*self.packets)
            np.savez(self.output/'camera-imu.npz',measured_s=stamps,delivered_s=stamps,imu_flu=np.array(rates),
                     physics_callback_s=np.array(self.tick_stamps)[:,0],host_callback_ns=np.array(self.tick_stamps,dtype='i8')[:,1])
            stats=dict(stream_parent_cpu_s=stream_cpu,whole_parent_cpu_s=time.process_time_ns()/1e9,
                       parent_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       child_cpu_s=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
                       child_maxrss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,allowed=[2,4,6],
                       parent_affinity=sorted(os.sched_getaffinity(0)),optional_affinity=[4,6],child_error=self.sender.error if self.sender else None)
            (self.output/'resource.json').write_text(json.dumps(stats,indent=2)+'\n')
    return Compact

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['Photon','RGB','Gyro'],required=True)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--design',type=Path,default=HERE/'design.json')
    p.add_argument('--clip',required=True);p.add_argument('--arm',default='fixed20-photon')
    p.add_argument('--assets',type=Path,default=native.ROOT/'assets/go2-rough')
    args=p.parse_args()
    try:
        with patch.object(native.live.photon_servo,'PhotonServo',build(args.mode)):
            launcher=native.live.native_servo.run(args)
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();os._exit(0)
