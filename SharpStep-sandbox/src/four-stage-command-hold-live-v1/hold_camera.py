"""Move only genuinely available motion work off the critical path; all cameras share CPU11."""
import sys
import time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parent/'four-stage-early-twist-v1'),str(H.parent/'four-stage-command-hold-v1')]
from row_camera import Camera as Rows
from live_camera import source,restore,sample_rgb,CHANNELS
from streams import DIMS
from prepared import make_maps
from hold import prediction
now=time.monotonic


def render_maps(raw,maps,ms,white):
    warped=sample_rgb(raw,*maps[0]);base=source.filter_rgb_exact(warped,white*8/ms,ms)
    minus=sample_rgb(base,*maps[1]);plus=sample_rgb(base,*maps[2])
    reblur=(minus.astype('f4')+plus)*.5
    rgb=np.rint(np.clip(base+.65*(base.astype('f4')-reblur),0,255)).astype('u1')
    return warped,rgb


class Camera(Rows):
    def __init__(self,d,route,arm,out):
        self.policy=arm
        self.proposed={};self.raw_ready={};self.pre_info={};self.log_stream={k:[] for k in DIMS}
        self.pending_index=0;self.visible_tick=-1.
        super().__init__(d,route,'B-rows',out)
        self.mode='B' if arm=='B-prefix' else 'A'
        if self.mode=='A':del self.telemetry
        self.plan_worker=source.bind_pool([11])

    def issued(self,t,cmd,target):
        super().issued(t,cmd,target)
        for k in ('body','target'):
            self.log_stream[k].append(self.buffers[k][-1])
        if self.mode=='B':self.attempt(t)

    def receive(self,t,gyro,acc,q,dq,contacts):
        super().receive(t,gyro,acc,q,dq,contacts)
        for k in CHANNELS:
            row=self.buffers[k][-1] if self.buffers[k] else None
            if row and row[0]==t:self.log_stream[k].append(row)
        self.attempt(t)

    def held(self,center):
        # Both command arrays are appended from the same native issuer under the same lock.
        with self.guard:
            b=list(self.buffers['body']);q=list(self.buffers['target'])
        ts,receipt,body=map(np.asarray,zip(*b))
        qs,qh,targets=map(np.asarray,zip(*q))
        assert np.array_equal(ts,qs) and np.array_equal(receipt,qh)
        hs=np.maximum(ts,receipt-self.epoch)
        twist,n=prediction(center,ts,hs,body,targets)
        latest={k:[float(ts[n-1]),float(hs[n-1])] for k in ('body','target')}
        return twist,latest

    def attempt(self,tick):
        if self.policy=='A-now' or self.epoch is None or self.view is None:return
        while self.pending_index<len(self.P):
            a=self.P[self.pending_index];i=a['i'];c=a['c'];h=now()
            if tick+1.e-10<c or h<self.epoch+c:return
            if i in self.raw_ready:
                self.pending_index+=1;continue
            if self.mode=='B':
                with self.guard:
                    for name in DIMS:
                        if not self.buffers[name]:return
                        ts,hs,_=self.buffers[name][-1]
                        if ts<c-1.e-10 or max(ts,hs-self.epoch)>h-self.epoch+1.e-10:return
            def calculate(a=a,stamp=h,sim_tick=tick):
                beg=now()
                if self.mode=='A':twist,last=self.held(a['c'])
                else:twist,last=self.snapshot(stamp-self.epoch,a['c'])
                after=now()
                maps=make_maps(twist,self.view.lens,a['ms'],self.readout)
                done=now()
                return (twist,last,maps,dict(request=stamp,begin=beg,predicted=after,done=done,tick=sim_tick))
            self.proposed[i]=self.plan_worker.submit(calculate)
            self.pending_index+=1

    def sample(self,t,pos,q,gyro):
        super().sample(t,pos,q,gyro)
        self.visible_tick=t
        self.attempt(t)

    def finish_raw(self,a):
        product=super().finish_raw(a)
        self.raw_ready[a['i']]=product[-1]
        return product

    def post(self,a,t,job):
        raw,linear,rendered,raw_host=job.result();start=now();c=a['c'];i=a['i'];ms=a['ms']
        future=self.proposed.get(i);early=future.result() if future and future.done() else None
        use=early is not None and early[3]['done']<=raw_host
        if use:twist,last,maps,rec=early
        else:
            if self.policy=='A-hold':twist,last=self.held(c)
            else:twist,last=self.snapshot(raw_host-self.epoch,c)
            maps=None
        estimated=now();white=self.noise.whites[i]
        if use:warp,rgb=render_maps(raw,maps,ms,white)
        else:warp,rgb=restore(raw,twist,self.view.lens,ms,white,self.readout)
        filtered=now();packet=rgb.tobytes();est,green=source.observe(raw,ms);ready=now()
        self.pre_info[i]=dict(used=bool(use),raw=raw_host,post_entry=start)
        return dict(raw=raw,packet=packet,linear=linear,warp=warp,frame=i,center_s=c,exposure_ms=ms,
              closed_native_s=t,last_row_end_s=a['end'],first_row_start_s=a['begin'],lock_s=a['lock'],pre_twist=a['pre_twist'],
              pre_packets=a['pre_packets'],pre_speed_px_s=a['speed'],post_twist=twist.tolist(),post_packets=last,
              choose_host=a['choose_host'],prepare_done=a['prepare_done'],source=a['source'],levels=[1000],rendered_host=rendered,
              raw_host=raw_host,post_started=start,post_cut_host=raw_host,estimated_host=estimated,timeout=False,
              observe_host=ready,filter_host=filtered,ready_host=ready,log_estimate=est,green=green,white=white)

    def finish(self):
        super().finish();self.plan_worker.shutdown()
        for i,job in self.proposed.items():
            twist,last,maps,meta=job.result()
            self.pre_info[i].update(meta,packets=last,twist=twist.tolist())
        source.write(self.out/'prep-events.json',self.pre_info)
        archives={}
        for name,records in self.log_stream.items():
            if records:
                ts,hs,vals=zip(*records);archives[name+'_t']=ts;archives[name+'_h']=np.maximum(ts,np.asarray(hs)-self.epoch);archives[name+'_v']=vals
        np.savez(self.out/'received.npz',**archives)
