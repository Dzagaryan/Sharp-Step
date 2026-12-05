"""PhysX replay with real four-stage rolling pixels, native control and a single delayed RGB."""
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback

import numpy as np

HERE=Path(__file__).resolve().parent
ANCHOR=HERE.parent/'four-stage-rates-live-v1'
ENGINE=HERE.parent/'north-star-wide-adc-servo-integration-dev-v1'
sys.path[:0]=[str(ENGINE),str(ANCHOR)]
import native as base
from live_camera import Camera as LiveCamera
import camera as skin
from streams import predict_received


class ForkCamera(LiveCamera):
    def __init__(self,design,route,dose,out):
        source=ANCHOR/'cases'/(route['clip_id']+'-A')
        source_log=json.loads((source/'events.json').read_text())
        self.anchor_frames={v['frame']:v for v in source_log['frames']}
        self.schedule={a['tick']:list(a['released']) for a in source_log['acts']}
        self.probe=route['probe'];self.dose=dose;self.latest_fork=-1
        scheduled=next((k for k,ids in self.schedule.items() if self.probe in ids),None)
        self.kprobe=scheduled
        if dose!='clone' and scheduled is not None:
            self.schedule[scheduled].remove(self.probe)
            if dose!='omit':
                self.schedule[scheduled+int(dose[-1])].append(self.probe)
                self.schedule[scheduled+int(dose[-1])].sort()
        self.ready_commands=threading.Condition()
        super().__init__(design,route,'A',out)

    def issued(self,t,cmd,target):
        with self.ready_commands:
            super().issued(t,cmd,target)
            self.ready_commands.notify_all()

    def snapshot(self,ready,epoch):
        # The original host scheduling gates only the last admitted command ID. New
        # values are always from this branch's own physically-issued control stream.
        stage='pre' if threading.current_thread()==threading.main_thread() else 'post'
        row=self.anchor_frames[round(30*epoch-.5)]
        gates=row[stage+'_packets'];streams={};latest={}
        for key,gate in gates.items():
            if gate is None:continue
            cutoff=gate[0]
            with self.ready_commands:
                def arrived():
                    return bool(self.buffers[key]) and self.buffers[key][-1][0]>=cutoff-1.e-9
                if stage=='pre':
                    assert arrived(),(stage,key,cutoff)
                elif not self.ready_commands.wait_for(arrived,timeout=8):
                    raise RuntimeError(('source command never issued',key,cutoff,epoch))
                vals=[(s,v) for s,h,v in self.buffers[key] if s<=cutoff+1e-10]
            ts=np.array([s for s,v in vals]);values=np.array([v for s,v in vals])
            assert abs(ts[-1]-cutoff)<1e-9
            streams[key]=ts,ts,values;latest[key]=[float(ts[-1]),float(ts[-1])]
        return predict_received('A',100.,epoch,streams,self.w),latest

    def prepare(self,i,lock):
        # Preserve the original PRE photometer delivery mask; a displaced image cannot
        # provide the branch with a photometer observation that it never acknowledged.
        old=None
        if self.anchor_frames[i]['source'] is None:
            old=self.observed.pop(i-2,None)
        try:
            super().prepare(i,lock)
        finally:
            if old is not None:self.observed[i-2]=old

    def steer(self,t,default):
        k=round(t*50);before=time.monotonic()
        ready=self.schedule.get(k,[])
        for i in ready:
            assert i in self.jobs and self.P[i]['end']<=t+1e-8,(i,k,t)
            self.jobs[i].result(timeout=12)
        i=max((n for n in ready if n>self.latest_fork),default=None)
        copied=None;point=None
        if i is not None:
            self.latest_fork=i
            copied=np.frombuffer(self.jobs[i].result()['packet'],'u1').reshape(216,384,3).copy()
            point=skin.marker(copied)
            if point is not None:
                self.yaw=float(np.clip(-2.4*((point[0]-self.d['cx_px'])/self.d['wide_fx_px']-self.d['angular_reference_tangent']),-.7,.7))
        assert self.model is None
        self.pending[k]=(dict(tick=k,sim=t,poll_host=before,ready_after=time.monotonic(),selected=i,
            released=list(ready),retired=[n for n in ready if n!=i],marker=point,ordinary=self.yaw,yaw=self.yaw,
            risk=None,trigger=False,active=False,features=None),copied)
        return self.yaw


if __name__=='__main__':
    try:
        base.ROOT=HERE;base.Camera=ForkCamera
        base.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
